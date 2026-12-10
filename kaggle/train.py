"""LoRA-дообучение Qwen3.5-0.8B на data/train.csv и слияние весов в исходный формат чекпойнта.

Запуск (из ноутбука kaggle/tutor-finetune.ipynb):
  python -u kaggle/train.py --probe 6      # замер скорости: 6 микрошагов и выход
  python -u kaggle/train.py                # полное обучение + слияние -> /kaggle/tmp/merged-hf

Формат запроса и эталонного ответа берётся из app/tutor.py — тот же, что у сервиса.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

# меньше фрагментации видеопамяти (иначе OOM на длинных батчах)
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from app.leak import leaks_answer  # noqa: E402
from app.tutor import build_messages, language_ok, parse_answer, reference_json  # noqa: E402

END = "<|im_end|>"
SKIP = ("visual", "vision", "lm_head", "mm_projector", "multi_modal", "mtp")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def norm(k: str) -> str:
    """Убираем префиксы, которыми отличаются текстовая и мультимодальная обёртки модели."""
    k = k.replace("base_model.model.", "")
    for pre in ("model.language_model.", "language_model.model.", "language_model.", "model."):
        if k.startswith(pre):
            return k[len(pre):]
    return k


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3.5-0.8B")
    ap.add_argument("--base-dir", default="/kaggle/tmp/base-hf")
    ap.add_argument("--merged-dir", default="/kaggle/tmp/merged-hf")
    ap.add_argument("--adapter-dir", default="/kaggle/working/lora-adapter")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-acc", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=768)
    ap.add_argument("--val-n", type=int, default=40, help="записей check.csv для val loss")
    ap.add_argument("--gen-n", type=int, default=6, help="записей check.csv для пробной генерации")
    ap.add_argument("--probe", type=int, default=0, help="только замер: N микрошагов и выход")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--extra", nargs="*", default=["data/synthetic.csv"],
                    help="дополнительные CSV для обучения (синтетика по новым темам; --extra без значений — без них)")
    args = ap.parse_args()

    import torch
    from torch import nn
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from transformers.utils import import_utils

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda:0"
    log("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    fla = getattr(import_utils, "is_flash_linear_attention_available", lambda: False)()
    log("flash-linear-attention:", "да" if fla else "НЕТ (будет медленно)")

    if not (Path(args.base_dir) / "config.json").exists():
        log("скачиваю", args.model_id)
        snapshot_download(args.model_id, local_dir=args.base_dir)
    try:  # на всякий случай: даже если пакет kernels есть, не ходим за ядрами в сеть
        import kernels  # noqa: F401
        log("!! установлен пакет kernels — выполните: pip uninstall -y kernels")
    except ImportError:
        pass

    # ---------------------------------------------------------------- данные
    tok = AutoTokenizer.from_pretrained(args.base_dir)

    def encode(row: dict) -> dict:
        prompt = tok.apply_chat_template(build_messages(row, []), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        p = tok(prompt, add_special_tokens=False)["input_ids"]
        t = tok(reference_json(row) + END + "\n", add_special_tokens=False)["input_ids"]
        ids = (p + t)[: args.max_len]
        labels = ([-100] * len(p) + t)[: args.max_len]
        return {"input_ids": ids, "labels": labels}

    train_rows = read_csv(REPO / "data" / "train.csv")
    for extra in args.extra:
        if extra and (REPO / extra).exists():
            rows = read_csv(REPO / extra)
            log(f"+ {len(rows)} записей из {extra}")
            train_rows += rows
    check_rows = read_csv(REPO / "data" / "check.csv")
    train_rows = [r for r in train_rows if r["is_correct"] == "true" or not leaks_answer(
        f"{r['ref_diagnosis']} {r['ref_hints']} {r['ref_check']}", r["correct_answer"], r["task"])]
    train_ds = [encode(r) for r in train_rows]
    val_ds = [encode(r) for r in check_rows[: args.val_n]]
    lens = sorted(len(x["input_ids"]) for x in train_ds)
    log(f"train {len(train_ds)}, val {len(val_ds)}; токенов: медиана {lens[len(lens)//2]}, макс {lens[-1]}")

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.convert_tokens_to_ids(END)

    def batches(ds, bs, shuffle):
        idx = list(range(len(ds)))
        if shuffle:
            random.shuffle(idx)
            # группируем похожие по длине примеры — меньше паддинга, быстрее шаг
            chunks = [sorted(idx[i:i + bs * 16], key=lambda j: len(ds[j]["input_ids"]))
                      for i in range(0, len(idx), bs * 16)]
            groups = [c[i:i + bs] for c in chunks for i in range(0, len(c), bs)]
            random.shuffle(groups)
        else:
            groups = [idx[i:i + bs] for i in range(0, len(idx), bs)]
        for g in groups:
            items = [ds[j] for j in g]
            L = max(len(x["input_ids"]) for x in items)
            ids = torch.tensor([x["input_ids"] + [pad_id] * (L - len(x["input_ids"])) for x in items])
            lab = torch.tensor([x["labels"] + [-100] * (L - len(x["labels"])) for x in items])
            att = torch.tensor([[1] * len(x["input_ids"]) + [0] * (L - len(x["input_ids"])) for x in items])
            yield ids.to(dev), lab.to(dev), att.to(dev)

    # ---------------------------------------------------------------- модель
    try:
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(args.base_dir, dtype=torch.float32, use_kernels=False)
    except (ValueError, KeyError):
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(args.base_dir, dtype=torch.float32, use_kernels=False)
    log("модель:", type(model).__name__)

    from peft import LoraConfig, get_peft_model
    targets = [n for n, m in model.named_modules()
               if isinstance(m, nn.Linear) and not any(s in n for s in SKIP)]
    log(f"LoRA на {len(targets)} линейных слоёв, пример: {targets[:3]}")
    model = get_peft_model(model, LoraConfig(r=args.r, lora_alpha=args.alpha, lora_dropout=0.05,
                                             target_modules=targets, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.config.use_cache = False
    model.to(dev)

    import torch.nn.functional as F
    base = model.get_base_model()
    lean = hasattr(base, "model") and hasattr(base, "lm_head")
    log("лосс только по токенам ответа:", "да" if lean else "нет (стандартный путь)")

    def loss_of(ids, lab, att):
        """Лосс только по позициям ответа: logits на весь словарь (248k) для всего промпта не считаем —
        это ~1 ГБ на батч и причина OOM на длинных примерах."""
        with torch.autocast("cuda", dtype=torch.float16):
            if not lean:
                return model(input_ids=ids, attention_mask=att, labels=lab).loss.float()
            h = base.model(input_ids=ids, attention_mask=att, use_cache=False).last_hidden_state
            tgt = lab[:, 1:]
            keep = tgt != -100
            logits = base.lm_head(h[:, :-1][keep])
        return F.cross_entropy(logits.float(), tgt[keep])

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        for b in batches(val_ds, args.batch, False):
            tot += loss_of(*b).item()
            n += 1
        model.train()
        torch.cuda.empty_cache()
        return tot / max(n, 1)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    micro_per_epoch = math.ceil(len(train_ds) / args.batch)
    total_steps = max(1, int(args.epochs * micro_per_epoch / args.grad_acc))
    warm = max(1, int(0.05 * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
    scaler = torch.amp.GradScaler("cuda")
    model.train()

    # ---------------------------------------------------------------- замер скорости
    if args.probe:
        log(f"замер: {args.probe} микрошагов, батч {args.batch}")
        it = batches(train_ds, args.batch, True)
        for i in range(args.probe):
            t = time.time()
            b = next(it)
            loss = loss_of(*b) / args.grad_acc
            scaler.scale(loss).backward()
            torch.cuda.synchronize()
            log(f"  микрошаг {i+1}: {time.time()-t:.2f} с, длина {b[0].shape[1]}, loss {loss.item()*args.grad_acc:.3f}, "
                f"память {torch.cuda.max_memory_allocated()/2**30:.1f} ГБ")
        opt.zero_grad(set_to_none=True)
        log(f"оценка: ~{micro_per_epoch} микрошагов на эпоху")
        return

    # ---------------------------------------------------------------- обучение
    log(f"val loss до обучения: {val_loss():.4f}")
    log(f"шагов оптимизатора: {total_steps} (эпох {args.epochs}, батч {args.batch}×{args.grad_acc})")
    step, micro, t0, run, k = 0, 0, time.time(), 0.0, 0
    epoch = 0
    while step < total_steps:
        epoch += 1
        for b in batches(train_ds, args.batch, True):
            loss = loss_of(*b) / args.grad_acc
            if not torch.isfinite(loss):
                log("!! loss не число — пропускаю батч")
                opt.zero_grad(set_to_none=True)
                continue
            scaler.scale(loss).backward()
            run += loss.item() * args.grad_acc
            k += 1
            micro += 1
            if micro % args.grad_acc == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
                step += 1
                if step <= 3 or step % 10 == 0:
                    el = time.time() - t0
                    log(f"эпоха {epoch} шаг {step}/{total_steps} loss {run/k:.4f} lr {sched.get_last_lr()[0]:.2e} "
                        f"| {el/60:.1f} мин, осталось ~{el/step*(total_steps-step)/60:.0f} мин")
                    run, k = 0.0, 0
                if step >= total_steps:
                    break
        log(f"== эпоха {epoch}: val loss {val_loss():.4f}")
        model.save_pretrained(args.adapter_dir)

    # ---------------------------------------------------------------- пробная генерация
    model.eval()
    model.config.use_cache = True
    for row in check_rows[: args.gen_n]:
        prompt = tok.apply_chat_template(build_messages(row, []), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            out = model.generate(**enc, max_new_tokens=320, do_sample=False)
        raw = tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        ans = parse_answer(raw)
        leak = bool(ans) and leaks_answer(ans.text(), row["correct_answer"], row["task"])
        log(f"[{row['language']}/{row['subject']}] json={'ok' if ans else 'BAD'} leak={leak} "
            f"lang={bool(ans) and language_ok(ans, row['language'])}\n    {raw[:350]}")

    # ---------------------------------------------------------------- слияние в исходный формат
    from safetensors.torch import load_file, save_file
    merged = model.merge_and_unload()
    want = {norm(t + ".weight") for t in targets}
    merged_w = {norm(k): v.detach().cpu() for k, v in merged.state_dict().items() if norm(k) in want}
    assert len(merged_w) == len(want), (len(merged_w), len(want))
    shutil.rmtree(args.merged_dir, ignore_errors=True)
    os.makedirs(args.merged_dir)
    replaced = 0
    for f in sorted(os.listdir(args.base_dir)):
        src = os.path.join(args.base_dir, f)
        if f.endswith(".safetensors"):
            tensors = load_file(src)
            for key in list(tensors):
                nk = norm(key)
                if nk in merged_w and tensors[key].shape == merged_w[nk].shape:
                    tensors[key] = merged_w[nk].to(tensors[key].dtype).contiguous()
                    replaced += 1
            save_file(tensors, os.path.join(args.merged_dir, f), metadata={"format": "pt"})
        elif os.path.isfile(src):
            shutil.copy(src, args.merged_dir)
    log(f"слияние: заменено {replaced} из {len(want)} тензоров -> {args.merged_dir}")
    assert replaced == len(want), "не все LoRA-веса нашли место в чекпойнте"
    log("ГОТОВО")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.exit(1)
