#!/bin/zsh
# The two tests added on 24 November and the sequence-only control, for one model, ahead of the main runner's order.
# Usage: run_w5.sh <model> <views> [workers]; the lock in each run folder keeps this from colliding with run_exp.py.
cd "${0:A:h}"
export RAWBENCH_WORK="${0:A:h:h}" RAWBENCH_DIRECT_TIMEOUT=21600
model=$1; views=$2; workers=${3:-3}
for i in {1..12}; do
  left=0
  for c in conversions/w5-neuro-bci2b conversions/w5-protein-proteinshake conversions/w5-protein-stability controls/conversions/w5-protein-proteinshake-seq; do
    v=$views
    [[ "$c" == controls/* ]] && v=record
    st=$(python3 -c "import json,sys;d=json.load(open('$c/runs/$model/run.json'));print(d.get('state') if set('$v'.split(',')) <= set(d.get('last_views') or []) else 'partial')" 2>/dev/null)
    [ "$st" = "completed" ] && continue
    out=$(python3 tool/rawbench.py run "$c" --model "$model" --views "$v" --workers "$workers" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) w5-ahead ${c:t} $model $v: $out" >> run_exp.log
    python3 tool/rawbench.py score "$c" > /dev/null 2>&1
    st=$(python3 -c "import json;print(json.load(open('$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
    [ "$st" = "completed" ] || left=1
  done
  [ $left = 0 ] && break
  sleep 1800
done
echo "$(date +%H:%M:%S) w5-ahead runs for $model ended" >> run_exp.log
