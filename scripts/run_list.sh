#!/bin/zsh
# One model over a given list of conversions, in order, under the 6 h call limit.
# Usage: run_list.sh <model> <views> <workers> <conversion> ...; the lock in each run folder prevents collisions.
cd "${0:A:h}"
export RAWBENCH_WORK="${0:A:h:h}" RAWBENCH_DIRECT_TIMEOUT=21600
model=$1; views=$2; workers=$3; shift 3
for i in {1..12}; do
  left=0
  for c in $@; do
    st=$(python3 -c "import json;d=json.load(open('$c/runs/$model/run.json'));print(d.get('state') if set('$views'.split(',')) <= set(d.get('last_views') or []) else 'partial')" 2>/dev/null)
    [ "$st" = "completed" ] && continue
    out=$(python3 tool/rawbench.py run "$c" --model "$model" --views "$views" --workers "$workers" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) list ${c:t} $model $views: $out" >> run_exp.log
    python3 tool/rawbench.py score "$c" > /dev/null 2>&1
    st=$(python3 -c "import json;print(json.load(open('$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
    [ "$st" = "completed" ] || left=1
  done
  [ $left = 0 ] && break
  sleep 1800
done
echo "$(date +%H:%M:%S) list runs for $model ended" >> run_exp.log
