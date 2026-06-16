#!/bin/zsh
# Наглядный индикатор прогресса прогона RAG-пайплайна.
cd "$(dirname "$0")"
TOTAL=6977
LOG=supervisor.log

bar() {  # bar <done> <total> <width>
  local d=$1 t=$2 w=${3:-40}
  (( t == 0 )) && t=1
  local f=$(( d * w / t ))
  (( f > w )) && f=w
  local pct=$(( d * 100 / t ))
  printf '['
  printf '█%.0s' {1..$f} 2>/dev/null
  printf '░%.0s' {1..$(( w - f ))} 2>/dev/null
  printf '] %3d%%  %d/%d\n' $pct $d $t
}

clear 2>/dev/null
echo "════════════════════════════════════════════════════════════"
echo "  RAG submission — прогресс"
echo "════════════════════════════════════════════════════════════"

# процесс
if pgrep -f "run_local" >/dev/null 2>&1; then
  echo "  процесс: ● RUNNING (caffeinate)"
else
  echo "  процесс: ○ ОСТАНОВЛЕН"
fi
echo

# Стадия 1: индекс
if [ -f cache/emb.npy ] && [ -f cache/bm25.pkl ]; then
  echo "  1. Индекс (чанки+e5+BM25)   ✓ готов (из кэша)"
else
  echo "  1. Индекс (чанки+e5+BM25)   … строится"
fi

# Стадия 2: retrieval + rerank
# Смотрим только ТЕКУЩИЙ прогон: всё после последней строки "кодирую запросы".
CUR=$(awk '/\[retrieval\] кодирую запросы/{n=NR} END{print n}' $LOG 2>/dev/null)
seg() { [ -n "$CUR" ] && tail -n +$CUR $LOG || cat $LOG; }
if [ -f cache/retrieval_6977.pkl ]; then
  echo "  2. Retrieval + rerank       ✓ готов"
else
  if seg | grep -q "\[retrieval\] reranking" 2>/dev/null; then
    # реранк: достоверный счётчик — длина чекпойнт-пикла
    rr=$(python3 -c "import pickle;print(len(pickle.load(open('cache/rerank_partial_$TOTAL.pkl','rb'))))" 2>/dev/null)
    printf "  2. Retrieval + rerank       реранк:  "; bar ${rr:-0} $TOTAL
  else
    hs=$(seg | grep -oE "[0-9]+/$TOTAL" | tail -1 | grep -oE "^[0-9]+")
    printf "  2. Retrieval + rerank       поиск:   "; bar ${hs:-0} $TOTAL
  fi
fi

# Стадия 3: генерация
echo
if [ -f submission.csv ]; then
  rows=$(python3 -c "import csv;print(max(0,sum(1 for _ in csv.reader(open('submission.csv')))-1))" 2>/dev/null)
  printf "  3. Генерация ответов        "; bar ${rows:-0} $TOTAL
else
  echo "  3. Генерация ответов        ○ не началась"
fi

echo "════════════════════════════════════════════════════════════"
echo "  обновлено: $(date '+%H:%M:%S')   |   повтор: zsh progress.sh"
echo "════════════════════════════════════════════════════════════"
