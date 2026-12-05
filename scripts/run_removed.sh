#!/bin/zsh
# Record-removed view for the three image tests and methylation age, in copies of the conversions under removed/,
# because the record runs were made with client versions that a checkpoint cannot resume across.
# Usage: run_removed.sh <model> <workers>; retries every 30 min while a run pauses (rate limit), up to 12 times.
cd "${0:A:h}"
export RAWBENCH_WORK="${0:A:h:h}" RAWBENCH_DIRECT_TIMEOUT=900
model=$1; workers=$2
for i in {1..12}; do
  left=0
  for c in w3-micro-bench w3-pathmnist w3-geo-bench-bigearthnet w3-longevity-dnam; do
    st=$(python3 -c "import json;print(json.load(open('removed/conversions/$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
    [ "$st" = "completed" ] && continue
    out=$(python3 tool/rawbench.py run "removed/conversions/$c" --model "$model" --views metadata --workers "$workers" 2>&1 | tail -1)
    echo "$(date +%H:%M:%S) removed-copy $c $model: $out" >> run_exp.log
    python3 tool/rawbench.py score "removed/conversions/$c" > /dev/null 2>&1
    st=$(python3 -c "import json;print(json.load(open('removed/conversions/$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
    [ "$st" = "completed" ] || left=1
  done
  [ $left = 0 ] && break
  sleep 1800
done
echo "$(date +%H:%M:%S) removed-copy runs for $model ended" >> run_exp.log
