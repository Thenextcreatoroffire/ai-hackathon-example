"""HTTP-сервис репетитора: POST /tutor (+ демо-страница /demo для показа).

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000
"""

import csv
import random
import time
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.leak import leaks_answer
from app.tutor import Tutor, student_is_correct

ROOT = Path(__file__).resolve().parent.parent
app = FastAPI(title="AI Tutor")
tutor = Tutor()


class TutorRequest(BaseModel):
    id: str | int | None = None
    subject: str
    language: str
    task: str
    correct_answer: str
    student_answer: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    parsed, _ = tutor.answer(req.model_dump())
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
    row = req.model_dump()
    start = time.perf_counter()
    parsed, _ = tutor.answer(row)
    text = " ".join([parsed.diagnosis, *parsed.hint_steps, parsed.check_question])
    return {
        "answer": parsed.to_dict(),
        "seconds": round(time.perf_counter() - start, 2),
        "student_correct": student_is_correct(row),
        "leak": (not student_is_correct(row)) and leaks_answer(text, row["correct_answer"], row["task"]),
    }
