#!/bin/zsh
# After lane 1 has passed the W3 conversions, rerun any W3 run that is not completed (failed calls are repeated on resume). Up to 6 passes, 30 min apart.
Q=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/workers/round_2026-12-03; L=$Q/run_logs; w3=$Q/w3
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
until grep -q "lane1 B-group missing runs start" $L/round.log; do sleep 600; done
for pass in 1 2 3 4 5 6; do
  left=0
  for task in w6-scgpt-hpancreas-allgenes g4-german-covid-nowcast-revisions w8-casmi-2016-cat1-resumed; do
    for rj in "$exp1/conversions/$task"/runs/*/run.json; do
      model=${${rj:h}:t}; st=$(python3 -c "import json;print(json.load(open('$rj')).get('state'))")
      [ "$st" = completed ] && continue
      left=1; python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" run "$exp1/conversions/$task" --model "$model" --views record,metadata --workers 2 >> $L/w3_retry.log 2>&1
      python3 -B "$w3/score_nowcast.py" "$model" > "$w3/nowcast-$model.json" 2>> $L/w3_retry.log
    done
  done
  echo "$(date '+%m-%d %H:%M:%S') w3 retry pass $pass left=$left" >> $L/round.log
  [ $left = 0 ] && break; sleep 1800
done
for task in w6-scgpt-hpancreas-allgenes w8-casmi-2016-cat1-resumed; do python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" score "$exp1/conversions/$task" >> $L/w3_retry.log 2>&1; done
echo "$(date '+%m-%d %H:%M:%S') w3 retry done" >> $L/round.log
