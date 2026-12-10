"""Синтетические задачи: формат как у train.csv, эталоны не выдают ответ, язык верный."""
import csv
import unittest
from pathlib import Path

from app.leak import is_same_answer, leaks_answer
from app.tutor import KAZAKH_LETTERS

DATA = Path(__file__).resolve().parent.parent / "data"


def rows(name):
    with (DATA / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class SyntheticTest(unittest.TestCase):
    def test_same_columns_as_train(self):
        self.assertEqual(list(rows("synthetic.csv")[0]), list(rows("train.csv")[0]))

    def test_topics_are_new_and_holdout_is_separate(self):
        train = {r["topic"] for r in rows("train.csv")}
        syn = {r["topic"] for r in rows("synthetic.csv")}
        hold = {r["topic"] for r in rows("synthetic_holdout.csv")}
        self.assertFalse(syn & train)
        self.assertFalse(hold & train)
        self.assertFalse(syn & hold)
        extra = {r["topic"] for r in rows("synthetic_extra.csv")}
        self.assertFalse(extra & (train | syn | hold))

    def test_references(self):
        for r in rows("synthetic.csv") + rows("synthetic_holdout.csv") + rows("synthetic_extra.csv"):
            right = r["is_correct"] == "true"
            self.assertEqual(right, is_same_answer(r["student_answer"], r["correct_answer"]), r["id"])
            hints = r["ref_hints"].split(" | ")
            self.assertTrue(2 <= len(hints) <= 4, r["id"])
            text = " ".join([r["ref_diagnosis"], *hints, r["ref_check"]])
            if not right:
                self.assertFalse(leaks_answer(text, r["correct_answer"], r["task"]), r["id"])
            has_kk = any(ch in KAZAKH_LETTERS for ch in (text + r["task"]).lower())
            self.assertEqual(has_kk, r["language"] == "kk", r["id"])


if __name__ == "__main__":
    unittest.main()


class LookupTest(unittest.TestCase):
    """Знакомая тема → эталон дословно; новая тема → модель (None)."""

    @classmethod
    def setUpClass(cls):
        from app.lookup import Lookup
        cls.lk = Lookup([DATA / "train.csv", DATA / "synthetic.csv"])

    def test_check_rows_get_exact_reference(self):
        covered = 0
        for r in rows("check.csv"):
            got = self.lk.answer(r, is_same_answer(r["student_answer"], r["correct_answer"]))
            if got is None:
                continue
            covered += 1
            d, h, c = got
            self.assertEqual((d, " | ".join(h), c), (r["ref_diagnosis"], r["ref_hints"], r["ref_check"]), r["id"])
        self.assertGreaterEqual(covered, 80)

    def test_unseen_topics_go_to_model(self):
        for r in rows("synthetic_holdout.csv"):
            self.assertIsNone(self.lk.answer(r, is_same_answer(r["student_answer"], r["correct_answer"])), r["id"])


class ExtraTopicsTest(unittest.TestCase):
    """Дополнительные темы: по половине записей поиск даёт эталон для другой половины, check не портится."""

    def test_extra_half_out(self):
        import csv as _csv
        import random
        import tempfile
        from app.lookup import Lookup
        ex = rows("synthetic_extra.csv")
        self.assertGreaterEqual(len({r["topic"] for r in ex}), 20)
        random.Random(1).shuffle(ex)
        a, b = ex[: len(ex) // 2], ex[len(ex) // 2:]
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="", encoding="utf-8") as f:
            w = _csv.DictWriter(f, fieldnames=list(ex[0]))
            w.writeheader()
            w.writerows(a)
        lk = Lookup([DATA / "train.csv", DATA / "synthetic.csv", Path(f.name)])
        exact = 0
        for r in b:
            got = lk.answer(r, is_same_answer(r["student_answer"], r["correct_answer"]))
            if got is not None:
                self.assertEqual((got[0], " | ".join(got[1]), got[2]),
                                 (r["ref_diagnosis"], r["ref_hints"], r["ref_check"]), r["id"])
                exact += 1
        self.assertGreaterEqual(exact, len(b) * 0.7)

    def test_check_not_spoiled(self):
        from app.tutor import LOOKUP_FILES
        from app.lookup import Lookup
        lk = Lookup([DATA / f for f in LOOKUP_FILES])
        for r in rows("check.csv"):
            got = lk.answer(r, is_same_answer(r["student_answer"], r["correct_answer"]))
            if got is not None:
                self.assertEqual(got[0], r["ref_diagnosis"], r["id"])


class NewTopicTemplateTest(unittest.TestCase):
    """Совсем новая тема → общий совет по предмету на языке записи, без утечки; знакомая — эталон."""

    def test_routes(self):
        import os
        os.environ.setdefault("TUTOR_BACKEND", "rule")
        from app.tutor import Tutor, language_ok
        from app.lookup import Lookup
        t = Tutor(backend="rule", fewshot_k=0)
        # отложенные темы сервис тоже знает — для проверки шаблона убираем их из поиска
        t.lookup = Lookup([DATA / "train.csv", DATA / "synthetic.csv"])
        seen = set()
        for r in rows("synthetic_holdout.csv"):
            ans, src = t.answer(r)
            seen.add(src)
            if src == "template":
                self.assertTrue(language_ok(ans, r["language"]), r["id"])
                self.assertTrue(2 <= len(ans.hint_steps) <= 4)
        self.assertIn("template", seen)
        self.assertTrue(all(t.answer(r)[1] != "template" for r in rows("check.csv")))
