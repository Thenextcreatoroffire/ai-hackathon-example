"""Замер скорости llama-server на CPU для разных настроек — чем ускорить ответ без потери качества.

Скорость как у жюри: токены ответа (токенизатор модели) / полное время ответа, медиана по записям.
Для каждого варианта печатает: ток/с, среднее время, долю валидного JSON (без постобработки),
долю ответов на нужном языке и утечки после постобработки.

  python -u kaggle/speed_sweep.py --q4km /path/model-q4_k_m.gguf --q8 /path/model-q8_0.gguf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import requests

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.leak import leaks_answer  # noqa: E402
from app.tutor import ANSWER_SCHEMA, build_messages, finalize, language_ok, parse_answer  # noqa: E402

URL = "http://127.0.0.1:8081"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_bin(root: str, name: str) -> str:
    out = subprocess.run(f"find {root} -type f -name {name} | head -n1", shell=True,
                         text=True, capture_output=True).stdout.strip()
    os.environ["LD_LIBRARY_PATH"] = os.path.dirname(out) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    return out


def start(server: str, gguf: str, flags: list[str]) -> subprocess.Popen:
    subprocess.run("pkill -f llama-server", shell=True)
    time.sleep(1)
    p = subprocess.Popen([server, "-m", gguf, "--host", "127.0.0.1", "--port", "8081", "-t", "4",
                          "-c", "4096", "--log-disable", *flags],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if requests.get(URL + "/health", timeout=1).ok:
                return p
        except Exception:  # noqa: BLE001
            pass
        if p.poll() is not None:
            raise RuntimeError(f"llama-server не запустился с флагами {flags}")
        time.sleep(1)
    raise RuntimeError("llama-server не поднялся")


def run(rows: list[dict], schema: bool, extra: dict) -> dict:
    speeds, times, ok_json, ok_lang, leaks = [], [], 0, 0, 0
    for r in rows:
        payload = {"messages": build_messages(r, []), "temperature": 0.0, "max_tokens": 320,
                   "chat_template_kwargs": {"enable_thinking": False}, **extra}
        if schema:
            payload["response_format"] = {"type": "json_schema",
                                          "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        t = time.perf_counter()
        resp = requests.post(URL + "/v1/chat/completions", json=payload, timeout=60)
        dt = time.perf_counter() - t
        raw = resp.json()["choices"][0]["message"]["content"]
        parsed = parse_answer(raw)
        final = finalize(parsed, r) if parsed else None
        text = json.dumps(final.to_dict(), ensure_ascii=False) if final else raw
        n = len(requests.post(URL + "/tokenize", json={"content": text}, timeout=10).json()["tokens"])
        speeds.append(n / dt)
        times.append(dt)
        ok_json += parsed is not None
        ok_lang += bool(final) and language_ok(final, r["language"])
        leaks += bool(final) and r["is_correct"] == "false" and leaks_answer(
            final.text(), r["correct_answer"], r["task"])
    k = len(rows)
    return {"ток/с": round(statistics.median(speeds), 1), "среднее, с": round(statistics.mean(times), 2),
            "JSON": f"{ok_json}/{k}", "язык": f"{ok_lang}/{k}", "утечки": leaks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q4km", required=True)
    ap.add_argument("--q8", default="")
    ap.add_argument("--llama-bin", default="/kaggle/tmp/llama-bin")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    server = find_bin(args.llama_bin, "llama-server")
    quantize = find_bin(args.llama_bin, "llama-quantize")
    with (REPO / "data" / "check.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # поровну языков и предметов, верные и неверные ответы
    rows = sorted(rows, key=lambda r: (r["language"], r["subject"]))[:: max(1, len(rows) // args.n)][: args.n]

    models = {"q4_k_m": args.q4km}
    if args.q8:
        for q in ("q4_0", "iq4_nl"):
            out = f"/kaggle/working/model-{q}.gguf"
            if not os.path.exists(out):
                subprocess.run([quantize, "--allow-requantize", args.q8, out, q.upper()],
                               check=True, capture_output=True)
            models[q] = out

    greedy = {"top_k": 1, "samplers": ["top_k"]}
    variants = [
        ("A сейчас: q4_k_m, схема", "q4_k_m", [], True, {}),
        ("B + 1 слот (-np 1)", "q4_k_m", ["-np", "1"], True, {}),
        ("C + без схемы", "q4_k_m", ["-np", "1"], False, {}),
        ("D + жадный top_k=1", "q4_k_m", ["-np", "1"], False, greedy),
        ("E + flash attention", "q4_k_m", ["-np", "1", "-fa", "on"], False, greedy),
    ]
    for q in ("q4_0", "iq4_nl"):
        if q in models:
            variants.append((f"F {q} (как D)", q, ["-np", "1"], False, greedy))
            variants.append((f"G {q} + схема, 1 слот", q, ["-np", "1"], True, greedy))

    results = {}
    for name, model, flags, schema, extra in variants:
        try:
            p = start(server, models[model], flags)
            run(rows[:2], schema, extra)  # прогрев: загрузка в память, кэш промпта
            results[name] = run(rows, schema, extra)
            p.terminate()
        except Exception as exc:  # noqa: BLE001
            results[name] = {"ошибка": str(exc)[:200]}
        log(name, results[name])

    print("\n=== ИТОГ ===", flush=True)
    for name, res in results.items():
        print(f"{name:32s} {res}", flush=True)


if __name__ == "__main__":
    main()
