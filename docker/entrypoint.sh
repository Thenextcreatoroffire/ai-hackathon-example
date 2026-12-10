#!/usr/bin/env bash
# Запускает llama-server с моделью и HTTP-сервис репетитора на порту 8000.
set -euo pipefail

if [ ! -f "${MODEL_PATH}" ]; then
  if [ -n "${BASE_MODEL_PATH:-}" ] && [ -f "${BASE_MODEL_PATH}" ]; then
    echo "Нет ${MODEL_PATH} — запускаю базовую модель без дообучения (${BASE_MODEL_PATH})" >&2
    MODEL_PATH="${BASE_MODEL_PATH}"
  else
    echo "Нет модели ${MODEL_PATH}: положите GGUF-файл в models/model.gguf (см. README)" >&2
    exit 1
  fi
fi

LLAMA_BIN="${LLAMA_BIN:-/app/llama-server}"
command -v "${LLAMA_BIN}" >/dev/null 2>&1 || LLAMA_BIN="$(command -v llama-server)"

# Память: по умолчанию llama-server хранит состояния прошлых промптов (кэш до 8 ГБ). У нас каждый
# промпт новый, кэш не помогает, но растёт с каждым запросом — на 500 записях жюри это риск упереться
# в лимит контейнера 8 ГБ. Поэтому кэш и контрольные точки контекста выключены.
# Надёжность: если llama-server всё же завершится, цикл поднимет его снова; пока он недоступен,
# сервис отвечает безопасным шаблоном на языке записи (app/tutor.py), а не ошибкой.
(
  while true; do
    "${LLAMA_BIN}" -m "${MODEL_PATH}" --host 127.0.0.1 --port 8081 \
      -t "${LLAMA_THREADS:-4}" -c 4096 --cache-ram 0 --ctx-checkpoints 0 --log-disable || true
    echo "llama-server завершился — перезапуск" >&2
    sleep 0.5
  done
) &

# ждём, пока модель загрузится (лимит по ТЗ — 60 секунд)
for _ in $(seq 1 120); do
  curl -sf http://127.0.0.1:8081/health >/dev/null && break
  sleep 0.5
done

exec python3 -m uvicorn app.server:app --host 0.0.0.0 --port 8000
