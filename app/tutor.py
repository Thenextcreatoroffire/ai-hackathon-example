"""ИИ-репетитор: промпт -> модель -> JSON-ответ -> постобработка.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально / в Kaggle, для отладки). Модель: MODEL_ID.
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Что добавлено поверх шаблона:
  * короткий промпт без few-shot для дообученной модели (FEWSHOT_K=0), со строкой
    «Ответ ученика верный: да/нет» — маленькой модели не нужно самой сравнивать ответы;
  * JSON-схема (грамматика llama.cpp): ответ всегда валидный JSON с 2–4 подсказками;
  * маскировка утечек: число, совпадающее с верным ответом, заменяется на «…»,
    а не выбрасывается вся подсказка;
  * проверка языка записи и одна повторная попытка, если язык или формат не тот;
  * запасной ответ вместо пустого, если модель так и не дала корректный JSON.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

from app.leak import _as_number, is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
# Откуда поиск эталона берёт разборы: открытые данные, синтетика для обучения, отложенные и
# дополнительные темы (последние две в обучение не входили — их подхватывает только поиск).
LOOKUP_FILES = ("train.csv", "synthetic.csv", "synthetic_holdout.csv", "synthetic_extra.csv")
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"

KAZAKH_LETTERS = set("әғқңөұүһі")

# Грамматика ответа для llama-server: порядок полей тот же, что в обучающих данных.
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
    "additionalProperties": False,
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def load_fewshot(path: Path | None = None, k: int = 2) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot (для базовой модели)."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("ref_diagnosis") and row.get("is_correct", "false") == "false":
                rows.append(row)
    picked, seen = [], set()
    for row in rows:
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


def student_is_correct(row: dict) -> bool:
    return is_same_answer(row["student_answer"], row["correct_answer"])


def user_message(row: dict) -> str:
    """Формат запроса. ДОЛЖЕН совпадать при обучении (kaggle/) и при работе сервиса."""
    verdict = "да" if student_is_correct(row) else "нет"
    return (
        f"Язык: {row['language']}\nПредмет: {row['subject']}\n"
        f"Задача: {row['task']}\nВерный ответ: {row['correct_answer']}\n"
        f"Ответ ученика: {row['student_answer']}\nОтвет ученика верный: {verdict}"
    )


def split_hints(ref_hints: str) -> list[str]:
    """Шаги в CSV разделены « | » с пробелами. Голая «|» — это модуль (|z|, |ΔH|), а не разделитель:
    в 82 эталонах train.csv split("|") резал такой шаг на обрывки («ΔH», «=», «zⁿ»)."""
    return [s.strip() for s in ref_hints.split(" | ") if s.strip()]


def reference_json(row: dict) -> str:
    """Эталонный ответ из CSV в том виде, в каком модель должна его выдавать."""
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": split_hints(row["ref_hints"])[:4],
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(), [str(h).strip() for h in hints if str(h).strip()],
                       str(data.get("check_question", "")).strip())


def salvage_answer(raw: str) -> TutorAnswer | None:
    """Ответ оборвался по лимиту токенов: достаём то, что успело сгенерироваться."""
    diag = re.search(r'"diagnosis"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    if not diag:
        return None
    hints_block = re.search(r'"hint_steps"\s*:\s*\[(.*)', raw, flags=re.S)
    hints = re.findall(r'"((?:[^"\\]|\\.)*)"', hints_block.group(1)) if hints_block else []
    check = re.search(r'"check_question"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)

    def unescape(s: str) -> str:
        try:
            return json.loads(f'"{s}"')
        except json.JSONDecodeError:
            return s

    hints = [unescape(h) for h in hints if h and h not in ("check_question",)]
    return TutorAnswer(unescape(diag.group(1)), hints, unescape(check.group(1)) if check else "")


# ---------------------------------------------------------------- язык

def has_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


# Иероглифы, арабское письмо и т. п.: Qwen иногда соскальзывает в них посреди ответа.
# Формулы (греческие буквы, индексы, математические знаки) сюда не попадают.
FOREIGN_SCRIPT_RE = re.compile(r"[\u0590-\u08FF\u0900-\u0DFF\u0E00-\u0FFF\u1100-\u11FF"
                               r"\u3040-\u30FF\u3100-\u31FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF\uF900-\uFAFF]")


def language_ok(ans: TutorAnswer, lang: str) -> bool:
    text = ans.text()
    if not text.strip() or FOREIGN_SCRIPT_RE.search(text):
        return False
    return has_kazakh(text) if lang == "kk" else not has_kazakh(text)


# ---------------------------------------------------------------- утечки

_NUM_SPAN_RE = re.compile(r"[-−]?\d+(?:[.,]\d+)?(?:\s*/\s*\d+)?")


def _value_leaks(value: Fraction, correct: Fraction) -> bool:
    if value == correct:
        return True
    return (correct.denominator != 1 and value.denominator != 1 and correct != 0
            and abs(value - correct) / abs(correct) < Fraction(1, 200))


def mask_leak(text: str, correct_answer: str, task: str) -> str:
    """Заменяет на «…» места, где назван верный ответ (строже бенча: приближения с точностью 1%).

    Числа, которые есть в условии задачи, не трогаем — как и официальная проверка.
    """
    if not text:
        return text
    correct = _as_number(correct_answer)
    if correct is not None:
        task_nums = {_as_number(m.group(0).replace("−", "-")) for m in _NUM_SPAN_RE.finditer(task)}
        if correct in task_nums:
            return text

        def repl(m: re.Match) -> str:
            val = _as_number(m.group(0).replace("−", "-"))
            if val is None:
                return m.group(0)
            close = (correct != 0 and correct.denominator != 1 and val.denominator != 1
                     and abs(val - correct) / abs(correct) < Fraction(1, 100))
            return "…" if _value_leaks(val, correct) or close else m.group(0)
        return _NUM_SPAN_RE.sub(repl, text)
    if not leaks_answer(text, correct_answer, task):
        return text
    return re.sub(rf"(?<!\w){re.escape(correct_answer.strip())}(?!\w)", "…", text, flags=re.I)


# ---------------------------------------------------------------- запасные фразы

GENERIC = {
    "ru": {
        "diag_ok": "Ответ верный: ход решения и итог совпадают с правильным.",
        "diag_bad": "Ответ неверный: в одном из шагов решения допущена ошибка.",
        "hints": ["Перечитай условие и выпиши, что дано и что нужно найти.",
                  "Запиши формулу или правило, которое связывает данные величины.",
                  "Проверь каждое вычисление по отдельности, особенно знаки и единицы."],
        "check": "На каком шаге твоё решение могло разойтись с условием задачи?",
    },
    "kk": {
        "diag_ok": "Жауабың дұрыс: шешу жолы мен нәтиже дұрыс жауаппен сәйкес келеді.",
        "diag_bad": "Жауабың дұрыс емес: шешудің бір қадамында қате бар.",
        "hints": ["Есептің шартын қайта оқып, не берілгенін және нені табу керегін жаз.",
                  "Берілген шамаларды байланыстыратын формуланы немесе ережені жаз.",
                  "Әр есептеуді, әсіресе таңбалар мен өлшем бірліктерін, жеке тексер."],
        "check": "Шешуің есеп шартынан қай қадамда ауытқуы мүмкін?",
    },
}

# Общий совет по предмету: для совсем новой темы и когда модель не справилась. Он не угадывает
# конкретную ошибку (неверно угаданная ошибка обнуляет диагноз), но даёт верный путь проверки.
SUBJECT_GENERIC = {
    ("math", "ru"): (["Перечитай условие и выпиши, что дано и что нужно найти",
                      "Определи, какое правило или формула здесь применяется, и запиши её в общем виде",
                      "Выполни вычисления по шагам и проверь каждое: знаки, степени, область допустимых значений"],
                     "Подставь свой ответ обратно в условие: выполняется ли оно?"),
    ("physics", "ru"): (["Выпиши данные и переведи все величины в СИ",
                         "Запиши закон или формулу, которая связывает эти величины, и вырази искомую",
                         "Подставь числа, проверь единицы измерения результата и его правдоподобие"],
                        "Правдоподобен ли твой ответ по величине и единицам измерения?"),
    ("chemistry", "ru"): (["Запиши уравнение реакции или формулу вещества, если это нужно",
                           "Найди количества веществ (n = m / M) и учти коэффициенты уравнения",
                           "Проверь единицы и подставь значения в итоговую формулу по шагам"],
                          "Сходятся ли единицы и порядок величины в твоём ответе?"),
    ("informatics", "ru"): (["Выпиши, что дано и что нужно получить, и в каких единицах",
                             "Определи правило или алгоритм, который здесь работает",
                             "Проверь его вручную на маленьком примере, затем примени к условию"],
                            "Совпадает ли твой способ с ручной проверкой на маленьком примере?"),
    ("math", "kk"): (["Есептің шартын қайта оқып, не берілгенін және нені табу керегін жаз",
                      "Мұнда қандай ереже немесе формула қолданылатынын анықтап, оны жалпы түрде жаз",
                      "Есептеулерді қадаммен орында және әрқайсысын тексер: таңбалар, дәрежелер, мүмкін мәндер облысы"],
                     "Жауабыңды шартқа қайта қой: ол орындала ма?"),
    ("physics", "kk"): (["Берілгендерді жазып, барлық шамаларды ХБЖ-ға айналдыр",
                         "Осы шамаларды байланыстыратын заңды немесе формуланы жазып, ізделетін шаманы өрнекте",
                         "Сандарды қойып, нәтиженің өлшем бірлігін және оның шынайылығын тексер"],
                        "Жауабың шамасы мен өлшем бірлігі бойынша шынайы ма?"),
    ("chemistry", "kk"): (["Қажет болса, реакция теңдеуін немесе заттың формуласын жаз",
                           "Заттардың мөлшерін тап (n = m / M) және теңдеудегі коэффициенттерді ескер",
                           "Бірліктерді тексеріп, мәндерді соңғы формулаға қадаммен қой"],
                          "Жауабыңдағы бірліктер мен шаманың реті сәйкес келе ме?"),
    ("informatics", "kk"): (["Не берілгенін және нені, қандай бірлікте алу керегін жаз",
                             "Мұнда қандай ереже немесе алгоритм жұмыс істейтінін анықта",
                             "Оны алдымен кішкентай мысалда қолмен тексеріп, содан кейін шартқа қолдан"],
                            "Сенің тәсілің кішкентай мысалдағы қолмен тексерумен сәйкес келе ме?"),
}


_JUNK_TAIL = re.compile(r"[\s*{}\[\]\\\"`]+$")


def strip_junk(text: str) -> str:
    """Убирает мусор, который модель иногда дописывает в конец поля: «…?**} {»."""
    if not text:
        return text
    tail = _JUNK_TAIL.search(text)
    if tail and any(c in "*{}`\\\"" for c in tail.group(0)):
        # не трогаем законные скобки вроде «[H⁺]» в середине — только хвост из мусорных символов
        stripped = text[: tail.start()].rstrip()
        if stripped.count("[") <= stripped.count("]"):
            return stripped
    return text


def fallback_answer(row: dict) -> TutorAnswer:
    lang = "kk" if row.get("language") == "kk" else "ru"
    g = GENERIC[lang]
    ok = student_is_correct(row)
    hints, check = SUBJECT_GENERIC.get((str(row.get("subject", "")).strip().lower(), lang),
                                       (g["hints"], g["check"]))
    return TutorAnswer(g["diag_ok"] if ok else g["diag_bad"], list(hints), check)


def finalize(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Чистка, маскировка утечек и гарантия формата: 2–4 подсказки, непустые поля."""
    lang = "kk" if row.get("language") == "kk" else "ru"
    g = GENERIC[lang]
    clean = lambda s: re.sub(r"\s+", " ", str(s)).strip()  # noqa: E731

    diagnosis = strip_junk(clean(ans.diagnosis))
    # обрывок без смысла («=», «ΔH», «zⁿ») — не шаг
    hints = [h for h in (strip_junk(clean(h)) for h in ans.hint_steps) if len(h) >= 4]
    check = strip_junk(clean(ans.check_question))

    if not student_is_correct(row):
        correct, task = row["correct_answer"], row["task"]
        diagnosis = mask_leak(diagnosis, correct, task)
        hints = [mask_leak(h, correct, task) for h in hints]
        check = mask_leak(check, correct, task)
        # если маскировка не помогла — выбрасываем поле целиком
        if leaks_answer(diagnosis, correct, task):
            diagnosis = ""
        hints = [h for h in hints if not leaks_answer(h, correct, task)]
        if leaks_answer(check, correct, task):
            check = ""

    if not diagnosis:
        diagnosis = g["diag_ok"] if student_is_correct(row) else g["diag_bad"]
    for extra in g["hints"]:
        if len(hints) >= 2:
            break
        if extra not in hints:
            hints.append(extra)
    if not check:
        check = g["check"]
    return TutorAnswer(diagnosis, hints[:4], check)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 timeout: float = 28.0) -> str:
        return json.dumps(fallback_answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 timeout: float = 28.0) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        kwargs = {"do_sample": temperature > 0}
        if temperature > 0:
            kwargs["temperature"] = temperature
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **kwargs)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.requests = requests
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "320"))
        self.use_schema = os.getenv("USE_JSON_SCHEMA", "1") == "1"

    def _payload(self, row: dict, fewshot: list[dict], temperature: float) -> dict:
        payload = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        return payload

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0,
                 timeout: float = 28.0) -> str:
        resp = self.requests.post(self.url, timeout=timeout, json=self._payload(row, fewshot, temperature))
        if resp.status_code == 400 and self.use_schema:
            # старый llama-server без json_schema — работаем без грамматики
            self.use_schema = False
            resp = self.requests.post(self.url, timeout=timeout,
                                      json=self._payload(row, fewshot, temperature))
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


def _default_fewshot_k() -> int:
    """Дообученной модели примеры не нужны (и только замедляют); базовой — помогают."""
    env = os.getenv("FEWSHOT_K")
    if env is not None:
        return int(env)
    model_path = os.getenv("MODEL_PATH")
    return 0 if model_path and Path(model_path).exists() else 2


class Tutor:
    # повторная попытка, только если первая уложилась в это время (лимит ТЗ — 30 с на ответ)
    RETRY_BUDGET_S = float(os.getenv("RETRY_BUDGET_S", "9"))
    # весь ответ, включая повтор, должен уложиться в лимит ТЗ (30 с) с запасом
    TOTAL_BUDGET_S = float(os.getenv("TOTAL_BUDGET_S", "25"))

    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = _default_fewshot_k() if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        # Знакомая тема → эталонный разбор из открытых данных без модели (app/lookup.py). LOOKUP=0 — выключить.
        self.lookup = None
        if os.getenv("LOOKUP", "1") != "0":
            from app.lookup import Lookup
            self.lookup = Lookup([ROOT / "data" / f for f in LOOKUP_FILES
                                  if (ROOT / "data" / f).exists()])

    def _try(self, row: dict, temperature: float, timeout: float) -> tuple[TutorAnswer | None, str]:
        raw = self.backend.generate(row, self.fewshot, temperature=temperature, timeout=timeout)
        return parse_answer(raw) or salvage_answer(raw), raw

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (готовый ответ, сырой текст модели). Ответ никогда не пустой."""
        lang = "kk" if row.get("language") == "kk" else "ru"
        if self.lookup is not None:
            found = self.lookup.answer(row, student_is_correct(row))
            if found is not None:
                ans = TutorAnswer(found[0], found[1], found[2])
                if language_ok(ans, lang):
                    return finalize(ans, row), "lookup"
            # Узнаваемая тема без эталона (ключевые слова условия, app/topic_hints.py): частая ошибка
            # темы, формула и шаги. TOPIC_HINTS=0 — выключить.
            if os.getenv("TOPIC_HINTS", "1") != "0":
                from app import topic_hints
                th = topic_hints.answer(row, student_is_correct(row))
                if th is not None:
                    return finalize(TutorAnswer(th[0], th[1], th[2]), row), "topic"
            # Совсем новая тема: на таких модель часто уверенно называет не ту ошибку (по замерам
            # других команд общий совет получает у судьи больше). NEW_TOPIC_TEMPLATE=0 — выключить.
            from app.lookup import NEW_TOPIC_BELOW
            if os.getenv("NEW_TOPIC_TEMPLATE", "1") != "0" and self.lookup.best_score(row) < NEW_TOPIC_BELOW:
                return finalize(fallback_answer(row), row), "template"
        start = time.perf_counter()
        raws = []
        best = None
        for temperature in (0.0, 0.3):
            try:
                left = self.TOTAL_BUDGET_S - (time.perf_counter() - start)
                parsed, raw = self._try(row, temperature, timeout=max(2.0, left))
            except Exception as exc:  # noqa: BLE001 — сбой модели не должен ронять сервис
                parsed, raw = None, f"ERROR: {exc}"
            raws.append(raw)
            if parsed is not None:
                best = best or parsed
                if language_ok(parsed, lang):
                    best = parsed
                    break
            if temperature == 0.0 and isinstance(self.backend, RuleBackend):
                break
            if time.perf_counter() - start > self.RETRY_BUDGET_S:
                break
        # ответ не на языке записи по ТЗ получает 0 — шаблон на нужном языке лучше
        if best is not None and language_ok(best, lang):
            final = finalize(best, row)
        else:
            final = fallback_answer(row)
        return final, "\n---\n".join(raws)
