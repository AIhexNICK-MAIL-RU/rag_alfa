#!/bin/zsh
# Качественный перегон генерации на Qwen2.5-3B (после освобождения памяти).
# Сохраняет текущий 0.5B-сабмит как submission_05b.csv и генерирует заново на 3B.
# Retrieval/rerank берутся из кэша — пересчитывается ТОЛЬКО генерация.
#
# Перед запуском желательно закрыть лишние процессы (uvicorn, тест-раннеры, Chrome),
# чтобы Qwen-3B (6 ГБ) поместился в память без свопа.
#
# Запуск:  zsh run_quality.sh
cd "$(dirname "$0")"

echo "[quality] останавливаю текущий прогон (0.5B), если идёт..."
launchctl list 2>/dev/null | grep -q com.user.alfarag && launchctl bootout gui/$(id -u)/com.user.alfarag 2>/dev/null
pkill -f "run_local.py" 2>/dev/null
pkill -f "caffeinate -ims python3 run_local" 2>/dev/null
pkill -f "supervisor.sh" 2>/dev/null
sleep 5
rm -rf .supervisor.lock

# сохраняем 0.5B-результат и стартуем 3B с чистого листа
if [ -f submission.csv ]; then
  cp submission.csv submission_05b.csv
  echo "[quality] 0.5B-сабмит сохранён -> submission_05b.csv ($(($(wc -l < submission_05b.csv)-1)) строк)"
  rm -f submission.csv
fi

export GEN_MODEL="$(pwd)/models/qwen2.5-3b-instruct"
export MAX_NEW_TOKENS=200
export HF_HUB_OFFLINE=1
echo "[quality] запускаю самоперезапускающийся супервизор на 3B..."
nohup zsh supervisor.sh > supervisor_quality.log 2>&1 &
echo "[quality] PID $!  — следить: zsh progress.sh ; tail -f supervisor_quality.log"
