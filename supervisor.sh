#!/bin/zsh
# Самоперезапускающийся прогон: гоняет run_local.py, пока submission.csv не будет
# содержать все 6977 ответов. Все стадии возобновляемы (чекпойнты в cache/ и submission.csv),
# поэтому перезапуск после смерти процесса/ребута продолжает с места.
#
# Singleton-guard: одновременно работает только один экземпляр (защита от
# дубля при параллельном launchd + ручном запуске).
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
# Профиль генерации. По умолчанию — быстрый 0.5B (помещается в память без свопа).
# Для качественного прогона на 3B (после освобождения памяти): см. run_quality.sh.
export GEN_MODEL="${GEN_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 0.5B уже в кэше -> без сети
TOTAL=6977
LOCK=.supervisor.lock

# --- singleton ---
if mkdir "$LOCK" 2>/dev/null; then
  echo $$ > "$LOCK/pid"
  trap 'rm -rf "$LOCK"' EXIT INT TERM
else
  oldpid=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$oldpid" ] && kill -0 "$oldpid" 2>/dev/null; then
    echo "[sup] уже работает экземпляр (pid $oldpid) — выхожу."
    exit 0
  fi
  echo "[sup] устаревший лок (pid $oldpid мёртв) — забираю."
  rm -rf "$LOCK"; mkdir "$LOCK"; echo $$ > "$LOCK/pid"
  trap 'rm -rf "$LOCK"' EXIT INT TERM
fi

# Корректный счёт CSV-ЗАПИСЕЙ (ответы многострочны — wc -l переоценивает).
done_rows() {
  python3 -c "import csv;print(max(0,sum(1 for _ in csv.reader(open('submission.csv')))-1))" 2>/dev/null || echo 0
}

attempt=0
while true; do
  rows=$(done_rows)
  if [ "$rows" -ge "$TOTAL" ]; then
    echo "[sup] ГОТОВО: submission.csv = $rows/$TOTAL"
    break
  fi
  attempt=$((attempt+1))
  echo "[sup] ===== запуск #$attempt ($(date '+%Y-%m-%d %H:%M:%S')), готово $rows/$TOTAL ====="
  caffeinate -ims python3 run_local.py
  code=$?
  echo "[sup] run_local.py завершился с кодом $code ($(date '+%H:%M:%S'))"
  if [ "$code" -eq 0 ] && [ "$(done_rows)" -ge "$TOTAL" ]; then
    echo "[sup] ГОТОВО."
    break
  fi
  echo "[sup] перезапуск через 10с..."
  sleep 10
done
