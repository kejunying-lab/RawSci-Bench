#!/bin/zsh
# Extended samples for the Group A replacements, Group B and Group E conversions, after lane 2 of run_round.sh.
P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03; L=$Q/run_logs
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
until grep -q "lane2 done" $L/round.log 2>/dev/null; do sleep 600; done
echo "$(date '+%m-%d %H:%M:%S') extra extended start" >> $L/round.log
cd $P
for model in gpt-6.2-sol gemini-4-neon claude-fable-5-2; do
  list=$Q/w7/extra_list.txt; [ $model = gemini-4-neon ] && list=$Q/w7/extra_text_list.txt
  for b in $(cat $list); do python3 $Q/w7/extended.py run $b --model $model --workers 4 --include-pending >> $L/extended_extra_$model.log 2>&1; done
done
for b in $(cat $Q/w7/extra_list.txt); do python3 $Q/w7/extended.py score $b --include-pending >> $L/extended_score.log 2>&1 || python3 $Q/w7/extended.py score $b >> $L/extended_score.log 2>&1; done
echo "$(date '+%m-%d %H:%M:%S') extra extended done" >> $L/round.log
