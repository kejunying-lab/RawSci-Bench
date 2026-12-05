#!/bin/zsh
# Control conversions under exp1/controls: the record view only, for every model in turn.
# The sequence-only control of the structure test shows whether the coordinates add to the residue identities.
# Usage: run_controls.sh [workers] [model ...]; retries every 30 min while a run pauses (rate limit), up to 12 times.
cd "${0:A:h}"
export RAWBENCH_WORK="${0:A:h:h}" RAWBENCH_DIRECT_TIMEOUT=21600
workers=${1:-4}
shift 2>/dev/null
if [ $# -gt 0 ]; then models=($@); else
  models=(claude-opus-5-5 claude-opus-4-5 claude-opus-5 gpt-6.2-sol gpt-5.6-sol gpt-6-sol gemini-4-neon)
fi
for i in {1..12}; do
  left=0
  for c in controls/conversions/*(/); do
    for model in $models; do
      st=$(python3 -c "import json;print(json.load(open('$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
      [ "$st" = "completed" ] && continue
      out=$(python3 tool/rawbench.py run "$c" --model "$model" --views record --workers "$workers" 2>&1 | tail -1)
      echo "$(date +%H:%M:%S) control ${c:t} $model: $out" >> run_exp.log
      python3 tool/rawbench.py score "$c" > /dev/null 2>&1
      st=$(python3 -c "import json;print(json.load(open('$c/runs/$model/run.json')).get('state'))" 2>/dev/null)
      [ "$st" = "completed" ] || left=1
    done
  done
  [ $left = 0 ] && break
  sleep 1800
done
echo "$(date +%H:%M:%S) control runs ended" >> run_exp.log
