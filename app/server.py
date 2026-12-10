"""HTTP-сервис репетитора: POST /tutor (+ демо-страница /demo для показа).

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import csv
import random
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, field_validator

from app.leak import leaks_answer
from app.tutor import Tutor, has_kazakh, student_is_correct

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    # Скрипт жюри может прислать числа (CSV, прочитанный pandas: 378 вместо "378") или пропустить поле.
    # Ошибка 422 — это 0 баллов за запись, поэтому числа приводим к строке, лишние поля игнорируем,
    # пропущенные заполняем, а язык при необходимости определяем по тексту задачи.
    model_config = ConfigDict(coerce_numbers_to_str=True, extra="ignore")

    id: str | int | None = None
    subject: str = ""
    language: str = ""
    task: str = ""
    correct_answer: str = ""
    student_answer: str = ""

    @field_validator("subject", "language", "task", "correct_answer", "student_answer", mode="before")
    @classmethod
    def _to_text(cls, v):
        if v is None:
            return ""
        if isinstance(v, bool):
            return "true" if v else "false"
        if isinstance(v, float) and v.is_integer():
            return str(int(v))
        return str(v) if isinstance(v, (int, float)) else v

    def row(self) -> dict:
        r = self.model_dump()
        lang = r["language"].strip().lower()
        r["language"] = lang if lang in ("ru", "kk") else ("kk" if lang.startswith(("kk", "kz", "қаз", "каз"))
                                                          or (not lang and has_kazakh(r["task"])) else "ru")
        return r


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.row())
    if parsed is None:
        # формат сломан: возвращаем пустой ответ, проверка засчитает 0
        return {"diagnosis": "", "hint_steps": [], "check_question": ""}
    return parsed.to_dict()


# ---------------------------------------------------------------- демо для питча

@app.get("/demo")
def demo_page():
    return FileResponse(Path(__file__).parent / "static" / "demo.html")


def _examples() -> list[dict]:
    path = ROOT / "data" / "train.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [{k: r[k] for k in ("subject", "language", "task", "correct_answer", "student_answer")}
                for r in csv.DictReader(f)]


_EXAMPLES = _examples()


@app.get("/demo/example")
def demo_example(language: str = "ru", wrong: bool = True):
    pool = [r for r in _EXAMPLES if r["language"] == language and student_is_correct(r) != wrong]
    return random.choice(pool or _EXAMPLES or [{}])


@app.post("/demo/ask")
def demo_ask(req: TutorRequest):
    row = req.row()
    start = time.perf_counter()
    parsed, raw = tutor.answer(row)
    text = " ".join([parsed.diagnosis, *parsed.hint_steps, parsed.check_question])
    return {
        "answer": parsed.to_dict(),
        "source": raw if raw in ("lookup", "topic", "template") else "model",
        "seconds": round(time.perf_counter() - start, 2),
        "student_correct": student_is_correct(row),
        "leak": (not student_is_correct(row)) and leaks_answer(text, row["correct_answer"], row["task"]),
    }
