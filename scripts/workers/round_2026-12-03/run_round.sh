#!/bin/zsh
# Runs of the 3 December round, in two lanes. Every runner is resumable; rerunning this script continues where it stopped.
P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"; w3=$Q/w3
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
H="${exp1%/*}/runner-home/codex"; L=$Q/run_logs; mkdir -p $L
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L/round.log; }
lane1() {
  log "lane1 W3 conversions start"
  for model in claude-fable-5-2 claude-opus-5-5 gpt-6.2-astra gpt-6.2-sol gemini-4-neon gemini-4-hydrogen gemini-3.8-flash; do
    for task in w6-scgpt-hpancreas-allgenes g4-german-covid-nowcast-revisions w8-casmi-2016-cat1-resumed; do
      python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" run "$exp1/conversions/$task" --model "$model" --views record,metadata --workers 4 >> $L/w3.log 2>&1 || log "W3 $task $model exit $?"
    done
    for task in w6-scgpt-hpancreas-allgenes w8-casmi-2016-cat1-resumed; do
      python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" run "$w3/controls/$task-matched" --model "$model" --views record --workers 4 >> $L/w3.log 2>&1 || log "W3 control $task $model exit $?"
    done
    python3 -B "$w3/score_nowcast.py" "$model" > "$w3/nowcast-$model.json" 2>> $L/w3.log || log "nowcast score $model exit $?"
  done
  for task in w6-scgpt-hpancreas-allgenes w8-casmi-2016-cat1-resumed; do
    python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" score "$exp1/conversions/$task" >> $L/w3.log 2>&1
    python3 -B "${RAWSCI_TOOL:-${RAWSCI_CODE:-$P/scripts}/tool}/rawbench.py" score "$w3/controls/$task-matched" >> $L/w3.log 2>&1
  done
  log "lane1 B-group missing runs start"
  B=(w3-bh-hte-ood w6-trialbench chemllmbench-iupac w8-bprna-new w8-bprna-ts0-macro w6-completerxn w6-bend w8-ogbg-molhiv g3-w2-hint-phase-i ecg200)
  cd $exp1
  for model in claude-opus-5-5 gpt-6.2-sol gemini-4-neon; do zsh run_list.sh $model record,metadata 4 ${B[@]/#/conversions/} >> $L/bgroup.log 2>&1; done
  for model in claude-fable-5-2 gpt-6.2-astra gemini-4-hydrogen gemini-3.8-flash; do zsh run_list.sh $model record 4 ${B[@]/#/conversions/} >> $L/bgroup.log 2>&1; done
  log "lane1 identifier controls start"
  cd $exp1/reviewer_probes_2026-11-30 && python3 identifier/identifier_probe.py run --execute --models gpt-6.2-sol gemini-4-neon claude-opus-5-5 --codex-home "$H" --run-name full --workers 4 >> $L/identifier.log 2>&1
  python3 identifier/identifier_probe.py score >> $L/identifier.log 2>&1
  log "lane1 done"
}
lane2() {
  log "lane2 extended start"
  cd $P
  for model in gpt-6.2-sol gemini-4-neon claude-fable-5-2; do
    list=$Q/w7/retained_list.txt; [ $model = gemini-4-neon ] && list=$Q/w7/retained_text_list.txt
    for b in $(cat $list); do
      python3 $Q/w7/extended.py run $b --model $model --workers 4 >> $L/extended_$model.log 2>&1 || log "extended $b $model exit $?"
    done
    log "lane2 extended $model done"
  done
  for b in $(cat $Q/w7/retained_list.txt); do python3 $Q/w7/extended.py score $b >> $L/extended_score.log 2>&1; done
  log "lane2 done"
}
lane1 &
lane2 &
wait
log "round runs done"
