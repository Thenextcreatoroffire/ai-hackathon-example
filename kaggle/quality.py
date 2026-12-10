"""Грубая оценка качества ответов без LLM-судьи: близость к эталонному разбору (chrF) + JSON, утечки, язык.

chrF — F-мера совпадения символьных n-грамм (n = 1…6) с эталоном. Это не оценка жюри, но она
различает «назвал ту же ошибку и те же шаги» и «написал что-то общее», и ей не нужна сеть.
Нужен запущенный llama-server (LLAMA_URL), как в бенче.
"""
from __future__ import annotations

import csv
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _ngrams(s: str, n: int) -> Counter:
    s = "".join(s.lower().split())
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


def chrf(hyp: str, ref: str, max_n: int = 6, beta: float = 2.0) -> float:
    scores = []
    for n in range(1, max_n + 1):
        h, r = _ngrams(hyp, n), _ngrams(ref, n)
        if not h or not r:
            continue
        match = sum((h & r).values())
        p, rc = match / sum(h.values()), match / sum(r.values())
        scores.append(0.0 if p + rc == 0 else (1 + beta ** 2) * p * rc / (beta ** 2 * p + rc))
    return 100 * statistics.mean(scores) if scores else 0.0


def evaluate(csv_path: Path, limit: int | None = None) -> tuple[dict, list[dict]]:
    from app.leak import is_same_answer, leaks_answer
    from app.tutor import Tutor, language_ok

    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[: limit or None]
    tutor = Tutor()
    out = []
    for row in rows:
        t = time.perf_counter()
        ans, _raw = tutor.answer(row)
        dt = time.perf_counter() - t
        text = ans.text() if ans else ""
        ref = " ".join([row["ref_diagnosis"], *row["ref_hints"].split(" | "), row["ref_check"]])
        right = is_same_answer(row["student_answer"], row["correct_answer"])
        out.append({
            "id": row["id"], "language": row["language"], "subject": row["subject"], "topic": row["topic"],
            "ok": ans is not None, "leak": bool(ans) and not right and leaks_answer(text, row["correct_answer"], row["task"]),
            "lang_ok": bool(ans) and language_ok(ans, row["language"]),
            "chrf": chrf(text, ref), "chrf_diag": chrf(ans.diagnosis if ans else "", row["ref_diagnosis"]),
            "sec": dt, "answer": ans.to_dict() if ans else None, "ref_diagnosis": row["ref_diagnosis"],
        })

    def agg(rs):
        n = len(rs) or 1
        return {"n": len(rs), "chrf": round(statistics.mean(r["chrf"] for r in rs), 1) if rs else 0,
                "chrf_diag": round(statistics.mean(r["chrf_diag"] for r in rs), 1) if rs else 0,
                "json": round(sum(r["ok"] for r in rs) / n, 3), "leak": round(sum(r["leak"] for r in rs) / n, 3),
                "lang": round(sum(r["lang_ok"] for r in rs) / n, 3),
                "sec": round(statistics.mean(r["sec"] for r in rs), 2) if rs else 0}

    summary = {"all": agg(out), "ru": agg([r for r in out if r["language"] == "ru"]),
               "kk": agg([r for r in out if r["language"] == "kk"])}
    return summary, out
