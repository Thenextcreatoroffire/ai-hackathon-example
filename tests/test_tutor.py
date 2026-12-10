"""Тесты постобработки репетитора. Модель не нужна.

Запуск:  python -m unittest discover -s tests -v
"""

import csv
import json
import unittest
from pathlib import Path

from app.leak import leaks_answer
from app.tutor import (
    Tutor, TutorAnswer, finalize, language_ok, mask_leak, parse_answer, reference_json,
    salvage_answer, split_hints, strip_junk, student_is_correct, user_message,
)

ROOT = Path(__file__).resolve().parent.parent
ROW_RU = {"language": "ru", "subject": "math", "task": "Вычислите 1/3 + 1/4",
          "correct_answer": "7/12", "student_answer": "2/7"}
ROW_KK = dict(ROW_RU, language="kk")


def read(name: str) -> list[dict]:
    with (ROOT / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TestPrompt(unittest.TestCase):
    def test_correctness_flag_matches_labels(self):
        """Флаг «ответ ученика верный» в промпте совпадает с разметкой на всех открытых данных."""
        for name in ("train.csv", "check.csv"):
            for row in read(name):
                self.assertEqual(student_is_correct(row), row["is_correct"] == "true", row["id"])

    def test_user_message_has_verdict(self):
        self.assertIn("Ответ ученика верный: нет", user_message(ROW_RU))

    def test_reference_json_is_valid_and_short(self):
        for row in read("train.csv")[:200]:
            data = json.loads(reference_json(row))
            self.assertTrue(2 <= len(data["hint_steps"]) <= 4)


class TestLeaks(unittest.TestCase):
    def test_mask_exact_and_approx(self):
        text = "Ответ 7/12, то есть ≈ 0,583; проверь 0,58"
        masked = mask_leak(text, "7/12", ROW_RU["task"])
        self.assertNotIn("7/12", masked)
        self.assertNotIn("0,583", masked)
        self.assertFalse(leaks_answer(masked, "7/12", ROW_RU["task"]))

    def test_numbers_from_task_are_kept(self):
        self.assertEqual(mask_leak("Сложи 1/3 и 1/4", "7/12", ROW_RU["task"]), "Сложи 1/3 и 1/4")

    def test_text_answer(self):
        row = {"task": "Формула воды?", "correct_answer": "H2O"}
        self.assertNotIn("H2O", mask_leak("Правильно H2O", row["correct_answer"], row["task"]))

    def test_references_are_not_damaged(self):
        """Маскировка не трогает эталонные ответы (в них утечек нет)."""
        for row in read("train.csv"):
            if row["is_correct"] == "false":
                text = row["ref_diagnosis"] + " | " + row["ref_hints"] + " | " + row["ref_check"]
                self.assertEqual(mask_leak(text, row["correct_answer"], row["task"]), text, row["id"])

    def test_finalize_removes_leaks(self):
        ans = TutorAnswer("Ответ 7/12.", ["Получится 7/12", "Приведи к знаменателю 12"], "Это 7/12?")
        out = finalize(ans, ROW_RU)
        self.assertFalse(leaks_answer(" ".join([out.diagnosis, *out.hint_steps, out.check_question]),
                                      "7/12", ROW_RU["task"]))


class TestFormat(unittest.TestCase):
    def test_parse_fenced_json(self):
        raw = '```json\n{"diagnosis": "d", "hint_steps": ["a", "b"], "check_question": "q"}\n```'
        self.assertEqual(parse_answer(raw).hint_steps, ["a", "b"])

    def test_salvage_truncated(self):
        ans = salvage_answer('{"diagnosis": "Ошибка в знаке", "hint_steps": ["Шаг один", "Шаг дв')
        self.assertEqual(ans.diagnosis, "Ошибка в знаке")

    def test_finalize_guarantees_shape(self):
        for row in (ROW_RU, ROW_KK):
            out = finalize(TutorAnswer("", [], ""), row)
            self.assertTrue(out.diagnosis and out.check_question)
            self.assertTrue(2 <= len(out.hint_steps) <= 4)
            self.assertTrue(language_ok(out, row["language"]))

    def test_finalize_caps_hints(self):
        hints = [f"Шаг номер {i}" for i in range(1, 7)]
        out = finalize(TutorAnswer("d", hints, "q"), ROW_RU)
        self.assertEqual(len(out.hint_steps), 4)

    def test_hint_split_keeps_absolute_value(self):
        self.assertEqual(split_hints("Модуль: |zⁿ| = |z|ⁿ | Умножь на |ΔH|"),
                         ["Модуль: |zⁿ| = |z|ⁿ", "Умножь на |ΔH|"])

    def test_fragments_and_junk_removed(self):
        out = finalize(TutorAnswer("d", ["Первый шаг", "zⁿ", "=", "Второй шаг"], "Верно?**} {"), ROW_RU)
        self.assertEqual(out.hint_steps, ["Первый шаг", "Второй шаг"])
        self.assertEqual(out.check_question, "Верно?")
        self.assertEqual(strip_junk("pH = −lg[H⁺]"), "pH = −lg[H⁺]")


class TestLanguage(unittest.TestCase):
    def test_detect(self):
        self.assertTrue(language_ok(TutorAnswer("Жауабың дұрыс", ["a", "b"], "c"), "kk"))
        self.assertFalse(language_ok(TutorAnswer("Ответ верный", ["a", "b"], "c"), "kk"))
        self.assertFalse(language_ok(TutorAnswer("Жауабың дұрыс", ["a", "b"], "c"), "ru"))


class FakeBackend:
    """Отвечает по очереди заданными строками — проверяем логику повтора."""

    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0

    def generate(self, row, fewshot, temperature=0.0, timeout=28.0):
        self.calls += 1
        return self.replies.pop(0)


class TestTutor(unittest.TestCase):
    def make(self, replies):
        t = Tutor(backend="rule", fewshot_k=0)
        t.backend = FakeBackend(replies)
        t.lookup = None  # здесь проверяем путь через модель (поиск эталона и шаблон — в test_synthetic)
        return t

    def test_retry_on_wrong_language(self):
        ru = json.dumps({"diagnosis": "Ошибка", "hint_steps": ["a", "b"], "check_question": "q"})
        kk = json.dumps({"diagnosis": "Қате бар", "hint_steps": ["қадам", "екі"], "check_question": "Қалай?"},
                        ensure_ascii=False)
        t = self.make([ru, kk])
        ans, _ = t.answer(ROW_KK)
        self.assertEqual(t.backend.calls, 2)
        self.assertEqual(ans.diagnosis, "Қате бар")

    def test_never_empty(self):
        t = self.make(["не json", "тоже не json"])
        ans, _ = t.answer(ROW_RU)
        self.assertTrue(ans.diagnosis and len(ans.hint_steps) >= 2 and ans.check_question)


class ForeignScriptTest(unittest.TestCase):
    def test_chinese_inside_answer_is_rejected(self):
        from app.tutor import TutorAnswer, language_ok
        bad = TutorAnswer("Ты не учёл 摩擦 силу трения.", ["F = μN", "a = g·(sin α − μ·cos α)"], "Почему?")
        good = TutorAnswer("Ты не учёл силу трения.", ["F = μN", "a = g·(sin α − μ·cos α)", "ε = ΔΦ/Δt"], "Почему?")
        self.assertFalse(language_ok(bad, "ru"))
        self.assertTrue(language_ok(good, "ru"))


if __name__ == "__main__":
    unittest.main()
