#!/bin/zsh
# Надёжная предзагрузка моделей с авто-resume и повторами при обрыве сети.
export HF_HUB_DOWNLOAD_TIMEOUT=60
export HF_HUB_DISABLE_XET=1          # без xet — стабильнее на слабой сети
export HF_HUB_DISABLE_PROGRESS_BARS=1
models=(
  "intfloat/multilingual-e5-base"
  "BAAI/bge-reranker-v2-m3"
  "Qwen/Qwen2.5-3B-Instruct"
)
for m in $models; do
  echo "=========== downloading $m ==========="
  tries=0
  until hf download "$m" --max-workers 1 >/dev/null 2>>download.err; do
    tries=$((tries+1))
    echo "  [$m] retry #$tries после обрыва..."
    sleep 5
    if [ $tries -ge 200 ]; then echo "  [$m] GAVE UP"; break; fi
  done
  echo "=========== DONE $m ==========="
done
echo "ALL_MODELS_DONE"
