"""Сборка model.gguf из слитых весов, квантование и бенч на CPU (как в контейнере).

Запуск (из ноутбука kaggle/tutor-finetune.ipynb):
  python -u kaggle/build_gguf.py                  # q8_0 и q4_k_m, сравнение, выбор, полный бенч
  python -u kaggle/build_gguf.py --final q8_0     # выбрать квант вручную
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd: str) -> str:
    log("$", cmd)
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    if r.returncode:
        print(r.stdout[-3000:], r.stderr[-3000:], flush=True)
        r.check_returncode()
    return r.stdout


def find_bin(root: str, name: str) -> str:
    path = sh(f"find {root} -type f -name {name} | head -n1").strip()
    if not path:
        raise FileNotFoundError(f"{name} не найден в {root} — запустите kaggle/setup.sh")
    os.environ["LD_LIBRARY_PATH"] = os.path.dirname(path) + ":" + os.environ.get("LD_LIBRARY_PATH", "")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged-dir", default="/kaggle/tmp/merged-hf")
    ap.add_argument("--base-dir", default="/kaggle/tmp/base-hf", help="для токенизатора")
    ap.add_argument("--llama-src", default="/kaggle/tmp/llama-src")
    ap.add_argument("--llama-bin", default="/kaggle/tmp/llama-bin")
    ap.add_argument("--out", default="/kaggle/working")
    # Знакомые темы (≈⅘ записей) сервис отвечает эталоном без модели (app/lookup.py), медиана скорости
    # от кванта почти не зависит; модель отвечает на новые темы, поэтому берём самый точный квант.
    ap.add_argument("--quants", default="q8_0,q6_k",
                    help="«+e4»/«+e5»: матрица словаря (у Qwen3.5 она же выходной слой) в q4_k/q5_k — быстрее")
    ap.add_argument("--old-gguf", default="auto",
                    help="прошлая модель для сравнения качества (auto — model.gguf из /kaggle/input, если подключён)")
    ap.add_argument("--final", default="q8_0", help="auto (самый быстрый без потери качества) | q8_0 | q6_k …")
    ap.add_argument("--compare-limit", type=int, default=0, help="бенч на N записях для каждого кванта (0 — нет)")
    ap.add_argument("--sample", type=int, default=48, help="записей check.csv для сравнения квантов")
    ap.add_argument("--agree-min", type=float, default=0.60,
                    help="auto: ответы совпадают с q8_0 не реже этого…")
    ap.add_argument("--chrf-drop", type=float, default=1.5,
                    help="…и близость к эталону (chrF, отдельно для всех и для казахских) ниже q8_0 не больше чем на столько")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gguf", default="", help="готовый GGUF: только полный бенч (без конвертации)")
    args = ap.parse_args()

    quants = [q.strip() for q in args.quants.split(",") if q.strip()]
    quantize = find_bin(args.llama_bin, "llama-quantize")
    server = find_bin(args.llama_bin, "llama-server")

    if args.gguf:
        bench_only(args, server)
        return

    f16 = "/kaggle/tmp/model-f16.gguf"
    sh(f"python {args.llama_src}/convert_hf_to_gguf.py {args.merged_dir} --outtype f16 --outfile {f16}")
    for q in quants:
        base, _, emb = q.partition("+e")
        extra = f"--token-embedding-type q{emb}_k --output-tensor-type q{emb}_k " if emb else ""
        sh(f"{quantize} {extra}{f16} {args.out}/model-{q}.gguf {base.upper()}")
    log(sh(f"ls -lh {args.out}/*.gguf"))

    import requests
    from transformers import AutoTokenizer
    from app.tutor import LlamaCppBackend
    import csv

    tok = AutoTokenizer.from_pretrained(args.base_dir)
    with (REPO / "data" / "check.csv").open(encoding="utf-8") as f:
        check_rows = list(csv.DictReader(f))

    env = dict(os.environ, TUTOR_BACKEND="llamacpp", FEWSHOT_K="0",
               LLAMA_URL="http://127.0.0.1:8081", CUDA_VISIBLE_DEVICES="")
    os.environ.update({k: env[k] for k in ("TUTOR_BACKEND", "FEWSHOT_K", "LLAMA_URL")})

    def start(gguf: str) -> subprocess.Popen:
        subprocess.run("pkill -f llama-server", shell=True)
        p = subprocess.Popen([server, "-m", gguf, "--host", "127.0.0.1", "--port", "8081",
                              "-t", str(args.threads), "-c", "4096", "--cache-ram", "0", "--ctx-checkpoints", "0",
                              "--log-disable"],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                if requests.get("http://127.0.0.1:8081/health", timeout=1).ok:
                    return p
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)
        raise RuntimeError("llama-server не поднялся")

    def tokens_per_s(rows) -> tuple[float, list[str]]:
        """Как у жюри: токены ответа / полное время ответа, медиана. Плюс сами ответы для сравнения."""
        b, vals, outs = LlamaCppBackend(), [], []
        for r in rows:
            t = time.perf_counter()
            raw = b.generate(r, [])
            vals.append(len(tok(raw, add_special_tokens=False)["input_ids"]) / (time.perf_counter() - t))
            outs.append(raw)
        return statistics.median(vals), outs

    def bench(limit: int | None) -> str:
        cmd = f"cd {REPO} && python -m bench.run_bench --csv data/check.csv --examples 2"
        if limit:
            cmd += f" --limit {limit}"
        r = subprocess.run(cmd, shell=True, text=True, capture_output=True, env=env)
        return r.stdout[-2500:] + r.stderr[-1000:]

    # сжатие портит прежде всего казахские ответы: сравниваем каждый квант с q8_0 на одних и тех же записях,
    # поровну языков и предметов
    # Совпадение слово в слово строгое: другой синоним уже «не совпал». Поэтому смотрим и близость
    # к эталонному разбору (chrF) — это ближе к тому, что оценивает судья, — отдельно по казахскому.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quality import chrf
    from app.tutor import parse_answer, salvage_answer

    def chrf_of(raw: str, r: dict) -> float:
        a = parse_answer(raw) or salvage_answer(raw)
        ref = " ".join([r["ref_diagnosis"], *r["ref_hints"].split(" | "), r["ref_check"]])
        return chrf(a.text() if a else "", ref)

    step = max(1, len(check_rows) // args.sample)
    sample = sorted(check_rows, key=lambda r: (r["language"], r["subject"]))[::step][:args.sample]
    speed, outs, agree, cf, cf_kk = {}, {}, {}, {}, {}
    for q in quants:
        srv = start(f"{args.out}/model-{q}.gguf")
        speed[q], outs[q] = tokens_per_s(sample)
        ref = outs.get("q8_0")
        agree[q] = sum(a == b for a, b in zip(outs[q], ref)) / len(ref) if ref else 1.0
        scores = [chrf_of(raw, r) for raw, r in zip(outs[q], sample)]
        cf[q] = statistics.mean(scores)
        cf_kk[q] = statistics.mean(s for s, r in zip(scores, sample) if r["language"] == "kk")
        log(f"===== {q}: {speed[q]:.1f} ток/с, совпадает с q8_0: {agree[q]:.0%}, "
            f"chrF {cf[q]:.1f} (kk {cf_kk[q]:.1f}) =====")
        if args.compare_limit:
            log(bench(args.compare_limit))
            shutil.copy(REPO / "BENCH_REPORT.md", f"{args.out}/BENCH_REPORT_{q}_limit{args.compare_limit}.md")
        srv.terminate()
    log("скорость:", speed)
    log("совпадение с q8_0:", agree)
    log("chrF:", {q: round(v, 1) for q, v in cf.items()}, "kk:", {q: round(v, 1) for q, v in cf_kk.items()})
    for q in quants:
        if q != "q8_0":
            diff = [i for i, (a, b) in enumerate(zip(outs[q], outs.get("q8_0", []))) if a != b][:3]
            for i in diff:
                log(f"  {q} vs q8_0, [{sample[i]['language']}/{sample[i]['subject']}]\n    q8: {outs['q8_0'][i][:300]}\n    {q}: {outs[q][i][:300]}")

    final = args.final
    if final == "auto":
        base = "q8_0" if "q8_0" in cf else quants[0]
        ok = [q for q in quants if agree.get(q, 0) >= args.agree_min
              and cf[q] >= cf[base] - args.chrf_drop and cf_kk[q] >= cf_kk[base] - args.chrf_drop]
        final = max(ok, key=lambda q: speed[q]) if ok else "q8_0"
    shutil.copy(f"{args.out}/model-{final}.gguf", f"{args.out}/model.gguf")
    log("model.gguf =", final)

    srv = start(f"{args.out}/model.gguf")
    log("полный бенч на check.csv:\n" + bench(None))
    shutil.copy(REPO / "BENCH_REPORT.md", f"{args.out}/BENCH_REPORT.md")
    compare_quality(args, f"{args.out}/model.gguf", start, srv)
    log(sh(f"sha256sum {args.out}/model.gguf; ls -lh {args.out}"))
    log("ГОТОВО")


def compare_quality(args, new_gguf: str, start, srv) -> None:
    """chrF с эталонами на check.csv и на отложенных новых темах: новая модель против прошлой."""
    import glob
    import json
    sys.path.insert(0, str(Path(__file__).resolve().parent))  # не путать с pip-пакетом kaggle
    from quality import evaluate

    old = args.old_gguf
    if old == "auto":
        found = sorted(glob.glob("/kaggle/input/**/model.gguf", recursive=True))
        old = found[0] if found else ""
    sets = [("check.csv", REPO / "data" / "check.csv"), ("новые темы", REPO / "data" / "synthetic_holdout.csv")]
    table = {}
    for name, gguf in (("новая", new_gguf), ("прошлая", old)):
        if not gguf:
            log("прошлая модель не подключена — сравниваю только новую")
            continue
        if name != "новая":
            srv.terminate()
            srv = start(gguf)
        for set_name, path in sets:
            summary, rows = evaluate(path)
            table[(name, set_name)] = summary
            log(f"качество [{name} | {set_name}]: {json.dumps(summary, ensure_ascii=False)}")
            with open(f"{args.out}/quality_{'new' if name == 'новая' else 'old'}_{path.stem}.json", "w") as f:
                json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    srv.terminate()
    log("СРАВНЕНИЕ (chrF с эталоном, выше — лучше; ru / kk):")
    for (name, set_name), s in table.items():
        log(f"  {name:8} {set_name:11} chrF {s['all']['chrf']:5}  (ru {s['ru']['chrf']}, kk {s['kk']['chrf']})  "
            f"диагноз {s['all']['chrf_diag']:5}  JSON {s['all']['json']:.0%}  утечки {s['all']['leak']:.0%}  "
            f"язык {s['all']['lang']:.0%}  {s['all']['sec']} с")


def bench_only(args, server: str) -> None:
    """Полный прогон check.csv для уже собранной модели (например, из Output прошлой версии)."""
    import requests

    shutil.copy(args.gguf, f"{args.out}/model.gguf")
    env = dict(os.environ, TUTOR_BACKEND="llamacpp", FEWSHOT_K="0", LLAMA_URL="http://127.0.0.1:8081")
    p = subprocess.Popen([server, "-m", f"{args.out}/model.gguf", "--host", "127.0.0.1", "--port", "8081",
                          "-t", str(args.threads), "-c", "4096", "--cache-ram", "0", "--ctx-checkpoints", "0",
                          "--log-disable"],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(120):
        try:
            if requests.get("http://127.0.0.1:8081/health", timeout=1).ok:
                break
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1)
    r = subprocess.run(f"cd {REPO} && python -m bench.run_bench --csv data/check.csv --examples 3",
                       shell=True, text=True, capture_output=True, env=env)
    log("полный бенч на check.csv:\n" + r.stdout[-3000:] + r.stderr[-1500:])
    p.terminate()
    shutil.copy(REPO / "BENCH_REPORT.md", f"{args.out}/BENCH_REPORT.md")
    log(sh(f"sha256sum {args.out}/model.gguf; ls -lh {args.out}"))
    log("ГОТОВО")


if __name__ == "__main__":
    main()
