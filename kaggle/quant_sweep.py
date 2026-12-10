"""Качество Q6 при скорости Q4? Сравнение квантов с матрицей важности (imatrix) по нашим данным.

1. imatrix: llama-imatrix прогоняет q8_0 по эталонным ответам train.csv (в формате чата сервиса) и
   запоминает, какие веса важны. Проверочный check.csv в калибровку не попадает.
2. Варианты квантования из q8_0 (--allow-requantize) с imatrix и без, в том числе со смешанной
   точностью: тело модели в 4 битах, эмбеддинги/выход точнее.
3. Для каждого: скорость (токены ответа / время, медиана), совпадение ответов с q8_0 на 30 записях
   check.csv (поровну языков и предметов), JSON, язык, утечки.

  python -u kaggle/quant_sweep.py --q8 /path/model-q8_0.gguf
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
from app.tutor import (ANSWER_SCHEMA, SYSTEM_PROMPT, build_messages, finalize, language_ok,  # noqa: E402
                       parse_answer, reference_json, user_message)

URL = "http://127.0.0.1:8081"
WORK = Path("/kaggle/working")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def find_bin(root: str, name: str) -> str:
    out = subprocess.run(f"find {root} -type f -name {name} | head -n1", shell=True,
                         text=True, capture_output=True).stdout.strip()
    if not out:
        raise FileNotFoundError(name)
    os.environ["LD_LIBRARY_PATH"] = os.path.dirname(out) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    return out


def read(name: str) -> list[dict]:
    with (REPO / "data" / name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def calibration_text(n: int) -> str:
    """Запросы и эталонные ответы из train.csv в чат-формате Qwen, как их видит модель в сервисе."""
    rows = sorted(read("train.csv"), key=lambda r: (r["language"], r["subject"], r["id"]))
    rows = rows[:: max(1, len(rows) // n)][:n]
    parts = []
    for r in rows:
        parts.append(f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\n{user_message(r)}<|im_end|>\n"
                     f"<|im_start|>assistant\n<think>\n\n</think>\n\n{reference_json(r)}<|im_end|>\n")
    return "".join(parts)


def start(server: str, gguf: str) -> subprocess.Popen:
    subprocess.run("pkill -f llama-server", shell=True)
    time.sleep(1)
    p = subprocess.Popen([server, "-m", gguf, "--host", "127.0.0.1", "--port", "8081", "-t", "4",
                          "-c", "4096", "--log-disable"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if requests.get(URL + "/health", timeout=1).ok:
                return p
        except Exception:  # noqa: BLE001
            pass
        if p.poll() is not None:
            raise RuntimeError("llama-server не запустился")
        time.sleep(1)
    raise RuntimeError("llama-server не поднялся")


def answers(rows: list[dict]) -> tuple[list[str], list[float]]:
    outs, speeds = [], []
    for r in rows:
        payload = {"messages": build_messages(r, []), "temperature": 0.0, "max_tokens": 320,
                   "chat_template_kwargs": {"enable_thinking": False},
                   "response_format": {"type": "json_schema", "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}}
        t = time.perf_counter()
        raw = requests.post(URL + "/v1/chat/completions", json=payload, timeout=60).json()["choices"][0]["message"]["content"]
        dt = time.perf_counter() - t
        n = len(requests.post(URL + "/tokenize", json={"content": raw}, timeout=10).json()["tokens"])
        outs.append(raw)
        speeds.append(n / dt)
    return outs, speeds


def quality(rows: list[dict], outs: list[str]) -> dict:
    ok_json = ok_lang = leaks = 0
    for r, raw in zip(rows, outs):
        parsed = parse_answer(raw)
        final = finalize(parsed, r) if parsed else None
        ok_json += parsed is not None
        ok_lang += bool(final) and language_ok(final, r["language"])
        leaks += bool(final) and r["is_correct"] == "false" and leaks_answer(final.text(), r["correct_answer"], r["task"])
    k = len(rows)
    return {"JSON": f"{ok_json}/{k}", "язык": f"{ok_lang}/{k}", "утечки": leaks}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--q8", required=True)
    ap.add_argument("--llama-bin", default="/kaggle/tmp/llama-bin")
    ap.add_argument("--calib", type=int, default=240, help="записей train.csv для imatrix")
    ap.add_argument("--n", type=int, default=30)
    args = ap.parse_args()

    server = find_bin(args.llama_bin, "llama-server")
    quantize = find_bin(args.llama_bin, "llama-quantize")
    imatrix_bin = find_bin(args.llama_bin, "llama-imatrix")

    calib = WORK / "calib.txt"
    calib.write_text(calibration_text(args.calib), encoding="utf-8")
    imat = WORK / "imatrix.dat"
    log(f"imatrix по {args.calib} записям train.csv …")
    t = time.time()
    r = subprocess.run([imatrix_bin, "-m", args.q8, "-f", str(calib), "-o", str(imat), "-t", "4", "-c", "512",
                        "--parse-special"], capture_output=True, text=True)
    if r.returncode or not imat.exists():
        # старые сборки без --parse-special
        r = subprocess.run([imatrix_bin, "-m", args.q8, "-f", str(calib), "-o", str(imat), "-t", "4", "-c", "512"],
                           capture_output=True, text=True)
    if not imat.exists():
        print(r.stdout[-2000:], r.stderr[-3000:], flush=True)
        raise SystemExit("imatrix не построилась")
    log(f"imatrix готова за {time.time() - t:.0f} с")

    variants = {
        "q4_k_m (как раньше)": ["Q4_K_M"],
        "q4_k_m + imatrix": ["--imatrix", str(imat), "Q4_K_M"],
        "q4_k_m + imatrix, выход q8_0": ["--imatrix", str(imat), "--output-tensor-type", "q8_0", "Q4_K_M"],
        "q4_k_m + imatrix, эмбеддинги и выход q6_k": ["--imatrix", str(imat), "--output-tensor-type", "q6_k",
                                                     "--token-embedding-type", "q6_k", "Q4_K_M"],
        "iq4_xs + imatrix": ["--imatrix", str(imat), "IQ4_XS"],
        "q5_k_s + imatrix": ["--imatrix", str(imat), "Q5_K_S"],
    }

    rows = sorted(read("check.csv"), key=lambda r: (r["language"], r["subject"]))[::3][: args.n]
    srv = start(server, args.q8)
    answers(rows[:2])
    ref, ref_speed = answers(rows)
    srv.terminate()
    log(f"q8_0 (эталон): {statistics.median(ref_speed):.1f} ток/с")

    results = {}
    for name, qargs in variants.items():
        out = WORK / f"model-{name.split()[0]}-{abs(hash(name)) % 10000}.gguf"
        q = subprocess.run([quantize, "--allow-requantize", *qargs[:-1], args.q8, str(out), qargs[-1]],
                           capture_output=True, text=True)
        if q.returncode:
            results[name] = {"ошибка": (q.stderr or q.stdout)[-300:]}
            log(name, results[name])
            continue
        srv = start(server, str(out))
        answers(rows[:2])
        outs, speeds = answers(rows)
        srv.terminate()
        agree = sum(a == b for a, b in zip(outs, ref)) / len(ref)
        results[name] = {"файл": out.name, "МБ": round(out.stat().st_size / 2**20), "ток/с": round(statistics.median(speeds), 1),
                         "совпадение с q8_0": f"{agree:.0%}", **quality(rows, outs)}
        log(name, results[name])
        for i in [i for i, (a, b) in enumerate(zip(outs, ref)) if a != b][:2]:
            log(f"   [{rows[i]['language']}/{rows[i]['subject']}] q8: {ref[i][:220]}\n   {' ' * 22}{name.split()[0]}: {outs[i][:220]}")

    print("\n=== ИТОГ (q8_0: %.1f ток/с) ===" % statistics.median(ref_speed), flush=True)
    for name, res in results.items():
        print(f"{name:44s} {json.dumps(res, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
