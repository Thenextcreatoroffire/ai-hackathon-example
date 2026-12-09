#!/usr/bin/env bash
# Окружение Kaggle для дообучения и сборки GGUF. Запускается из ноутбука kaggle/tutor-finetune.ipynb.
set -euo pipefail

LLAMA_TAG="${LLAMA_TAG:-b13075}"            # та же версия llama.cpp, что в базовом образе организатора
LLAMA_SRC="${LLAMA_SRC:-/kaggle/tmp/llama-src}"
LLAMA_BIN="${LLAMA_BIN:-/kaggle/tmp/llama-bin}"
USE_FLA="${USE_FLA:-0}"   # flash-linear-attention: backward не помещается в shared memory T4 (69 КБ > 64 КБ)

echo "== python-пакеты"
pip install -q -U "transformers>=5" peft accelerate safetensors sentencepiece protobuf huggingface_hub
if [ "$USE_FLA" = "1" ]; then
  # быстрые Triton-ядра для линейного внимания Qwen3.5 (на T4 не работают, на P100/A100/H100 — да)
  pip install -q -U flash-linear-attention || echo "!! flash-linear-attention не встал — обучение будет медленнее"
else
  pip uninstall -y -q flash-linear-attention fla-core 2>/dev/null || true
fi

# пакет `kernels` заставляет transformers на каждом шаге скачивать ядра с Hugging Face Hub
# (бесконечное "Fetching 335 files", GPU простаивает) — убираем его
pip uninstall -y -q kernels 2>/dev/null || true

echo "== llama.cpp ${LLAMA_TAG}: исходники (конвертер) и CPU-сборка (quantize, server)"
if [ ! -d "$LLAMA_SRC" ]; then
  git clone -q --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
fi
pip install -q --no-deps "$LLAMA_SRC/gguf-py"
if [ ! -d "$LLAMA_BIN" ]; then
  mkdir -p "$LLAMA_BIN"
  curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz" \
    | tar xz -C "$LLAMA_BIN"
fi
chmod +x "$(dirname "$(find "$LLAMA_BIN" -type f -name llama-server | head -n1)")"/*
find "$LLAMA_BIN" -type f \( -name llama-server -o -name llama-quantize \)
echo "== готово"
