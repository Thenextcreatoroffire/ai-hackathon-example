"""Знакомая тема → проверенный эталонный разбор из открытых данных, без модели.

ТЗ разрешает «правила, шаблоны и классические классификаторы типа ошибки» и «поиск похожих ошибок
(RAG)». Для темы из открытых данных лучший возможный ответ — эталонный разбор организаторов для этой
темы и этого типа ошибки. Модель воспроизводит его почти дословно, но иногда ошибается и тратит
секунды. Здесь он берётся напрямую:

1. Тема — ближайшая задача по символьным 3-граммам условия (числа заменены на «#»). Ответ даётся,
   только если совпадение уверенное (порог сходства и отрыв от второй темы); иначе — модель.
2. Тип ошибки — по разметке: ученик ответил верно (это считает код) или у темы единственный тип ошибки,
   или его однозначно задаёт формулировка условия. Иначе — решает модель.
3. Числа из условия, которые стоят в эталоне («алфавит из 50 символов», «n = 30, k = 2»), заменяются
   числами текущей задачи. Поле берётся, только если у всех эталонов этой темы и ошибки после такой
   замены получается один и тот же шаблон — то есть в нём нет величин, которые надо вычислять.
"""
from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

NUM_RE = re.compile(r"(?<![\w])\d+(?:[.,]\d+)?(?![\d])")
MIN_SCORE = 0.88   # сходство условия с ближайшей задачей темы (Дайс по 3-граммам): у check.csv ≥ 0,90, у новых тем ≤ 0,82
MIN_LEAD = 0.10    # отрыв от лучшей задачи другой темы
MIN_GROUP = 3      # эталонов с тем же условием (без чисел), чтобы строить шаблон по ним
NEW_TOPIC_BELOW = 0.60  # ниже — тема совсем новая: отвечаем общим советом по предмету (app/tutor.py)


def pattern(task: str) -> str:
    return re.sub(r"\s+", " ", NUM_RE.sub("#", task.lower())).strip()


def trigrams(s: str) -> frozenset[str]:
    s = f"  {s} "
    return frozenset(s[i:i + 3] for i in range(len(s) - 2))


def numbers(task: str) -> list[str]:
    return NUM_RE.findall(task)


@dataclass
class Entry:
    topic: str
    subject: str
    language: str
    tri: frozenset


class Lookup:
    def __init__(self, paths: list[Path]):
        self.entries: list[Entry] = []
        seen = set()
        rows_by_key: dict[tuple, list[dict]] = defaultdict(list)
        errors: dict[str, set] = defaultdict(set)
        pattern_errors: dict[tuple, set] = defaultdict(set)
        for path in paths:
            if not path.exists():
                continue
            with path.open(encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    p = pattern(r["task"])
                    k = (r["topic"], r["language"], p)
                    if k not in seen:
                        seen.add(k)
                        self.entries.append(Entry(r["topic"], r["subject"], r["language"], trigrams(p)))
                    ok = r["is_correct"] == "true"
                    rows_by_key[(r["topic"], r["language"], "" if ok else r["error_type"])].append(r)
                    if not ok:
                        errors[r["topic"]].add(r["error_type"])
                        pattern_errors[(r["topic"], p)].add(r["error_type"])
        self.errors = errors
        self.pattern_errors = pattern_errors
        # Для (тема, язык, ошибка) — шаблон каждого поля, если он один для всех эталонов. Иначе — для
        # (тема, язык, ошибка, условие без чисел): эталоны часто зависят от вещества или формулы в
        # условии («для C₂H₆», «H₂SO₄ даёт два H⁺»), а это видно в условии и без чисел.
        self.templates: dict[tuple, dict] = {}
        for key, rows in rows_by_key.items():
            self.templates[key] = self._fields(rows)
            by_pattern = defaultdict(list)
            for r in rows:
                by_pattern[pattern(r["task"])].append(r)
            for pat, group in by_pattern.items():
                if len(group) >= MIN_GROUP:  # по одному-двум эталонам константу от числа условия не отличить
                    self.templates[key + (pat,)] = self._fields(group)

    @staticmethod
    def _fields(rows: list[dict]) -> dict:
        """Шаблон каждого поля по всем эталонам группы.

        Текст между числами должен совпадать у всех эталонов. Каждое число эталона — либо константа
        (одно и то же у всех: «2π», «1 Кбайт = 1024 байт»), либо число условия под одним и тем же
        номером у всех эталонов («из {0} Ом и {1} Ом»). Если константа совпадает с числом условия во
        всех эталонах, отличить нельзя — тогда шаблон годится, только если и в новой задаче это число
        такое же. Числа, которые надо вычислять, не проходят ни одну проверку → поля нет → модель.
        """
        fields = {}
        task_nums = [numbers(r["task"]) for r in rows]
        for name in ("ref_diagnosis", "ref_hints", "ref_check"):
            parts = [NUM_RE.split(r[name]) for r in rows]
            vals = [NUM_RE.findall(r[name]) for r in rows]
            if any(p != parts[0] for p in parts) or any(len(v) != len(vals[0]) for v in vals):
                fields[name] = None
                continue
            spec = []
            for j in range(len(vals[0])):
                column = [v[j] for v in vals]
                idx = [i for i in range(min(len(n) for n in task_nums))
                       if all(n[i] == c for n, c in zip(task_nums, column))]
                if len(set(column)) == 1:
                    spec.append(("lit", column[0], idx[0] if idx else None))
                elif idx:
                    spec.append(("num", None, idx[0]))
                else:
                    spec = None
                    break
            fields[name] = None if spec is None else (parts[0], spec)
        fields["n_nums"] = {len(n) for n in task_nums}
        return fields

    @staticmethod
    def _fill(tpl, nums: list[str]) -> str | None:
        parts, spec = tpl
        out = [parts[0]]
        for (kind, lit, idx), tail in zip(spec, parts[1:]):
            if kind == "num":
                if idx >= len(nums):
                    return None
                out.append(nums[idx])
            else:
                if idx is not None and (idx >= len(nums) or nums[idx] != lit):
                    return None  # константа или число условия — не различить
                out.append(lit)
            out.append(tail)
        return "".join(out)

    def best_score(self, row: dict) -> float:
        """Насколько условие похоже на ближайшую задачу открытых данных (0…1), любая тема того же языка."""
        tri = trigrams(pattern(row.get("task", "")))
        best = 0.0
        for e in self.entries:
            if e.language == row.get("language"):
                inter = len(tri & e.tri)
                if inter:
                    best = max(best, 2 * inter / (len(tri) + len(e.tri)))
        return best

    def topic_of(self, row: dict) -> str | None:
        lang = row.get("language")
        tri = trigrams(pattern(row.get("task", "")))
        best: dict[str, float] = {}
        for e in self.entries:
            if e.language != lang:
                continue
            inter = len(tri & e.tri)
            if not inter:
                continue
            s = 2 * inter / (len(tri) + len(e.tri))
            if s > best.get(e.topic, 0):
                best[e.topic] = s
        if not best:
            return None
        ranked = sorted(best.items(), key=lambda kv: kv[1], reverse=True)
        top, score = ranked[0]
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        return top if score >= MIN_SCORE and score - second >= MIN_LEAD else None

    def answer(self, row: dict, student_right: bool):
        """(диагноз, [шаги], вопрос) или None, если тема незнакома или эталон нельзя подставить."""
        topic = self.topic_of(row)
        if topic is None:
            return None
        if student_right:
            err = ""
        else:
            errs = self.errors.get(topic, set())
            if len(errs) != 1:
                # У темы несколько типов ошибок («pH сильной кислоты»: H₂SO₄ или разбавление HCl), но в
                # открытых данных их различает формулировка условия — берём тип, если он у неё один.
                errs = self.pattern_errors.get((topic, pattern(row["task"])), set())
            if len(errs) != 1:
                return None
            err = next(iter(errs))
        nums = numbers(row["task"])
        for key in ((topic, row["language"], err), (topic, row["language"], err, pattern(row["task"]))):
            t = self.templates.get(key)
            if t and None not in (t["ref_diagnosis"], t["ref_hints"], t["ref_check"]) \
                    and len(nums) in t["n_nums"] and None not in (self._fill(t[k], nums) for k in
                                                                 ("ref_diagnosis", "ref_hints", "ref_check")):
                break
        else:
            return None
        diag, hints, check = (self._fill(t[k], nums) for k in ("ref_diagnosis", "ref_hints", "ref_check"))
        if None in (diag, hints, check):
            return None
        return diag, [h.strip() for h in hints.split(" | ") if h.strip()], check
