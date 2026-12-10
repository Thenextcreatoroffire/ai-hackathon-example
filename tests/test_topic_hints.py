import csv
import unittest
from pathlib import Path

from app import topic_hints
from app.leak import is_same_answer
from app.tutor import TutorAnswer, Tutor, language_ok

DATA = Path(__file__).resolve().parents[1] / "data"


def rows(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class TopicHintsTest(unittest.TestCase):
    """Узнаваемые темы без эталона: не перехватывают знакомые темы, язык и формат в порядке."""

    def test_no_known_topic_matches(self):
        for name in ("train.csv", "check.csv", "synthetic.csv", "synthetic_holdout.csv", "synthetic_extra.csv"):
            for r in rows(name):
                self.assertIsNone(topic_hints.match(r), (name, r["id"], r["topic"]))

    def test_texts(self):
        self.assertGreaterEqual(len(topic_hints.HINTS), 25)
        for h in topic_hints.HINTS:
            for lang in ("ru", "kk"):
                bad, ok, hints, check = getattr(h, lang)
                self.assertTrue(2 <= len(hints) <= 4, h.key)
                for d in (bad, ok):
                    self.assertTrue(language_ok(TutorAnswer(d, hints, check), lang), (h.key, lang))

    def test_routes(self):
        t = Tutor(backend="rule", fewshot_k=0)
        cases = [
            ("math", "ru", "Не решая уравнение x² − 7x + 10 = 0, найдите сумму его корней по теореме Виета.", "7", "-7"),
            ("physics", "kk", "Ұзындығы 2,5 м математикалық маятниктің тербеліс периодын табыңыз.", "3,14", "0,99"),
            ("chemistry", "ru", "Для реакции ΔH = −92 кДж, ΔS = −199 Дж/К. Найдите ΔG (энергию Гиббса) при 25 °C.", "−32,7", "−87"),
            ("informatics", "ru", "Чему равно 12 XOR 10?", "6", "14"),
        ]
        for subject, lang, task, right, student in cases:
            r = dict(subject=subject, language=lang, task=task, correct_answer=right, student_answer=student)
            ans, src = t.answer(r)
            self.assertEqual(src, "topic", task)
            self.assertTrue(language_ok(ans, lang), task)
            self.assertFalse(is_same_answer(ans.diagnosis, right))


if __name__ == "__main__":
    unittest.main()
