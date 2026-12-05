#!/bin/zsh
# When every run of the round has stopped, sweep up unfinished runs once more, then start the final integration (W9).
P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03; L=$Q/run_logs
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"; R=$exp1/reviewer_probes_2026-11-30
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
H="${exp1%/*}/runner-home/codex"
log() { echo "$(date '+%m-%d %H:%M:%S') $*" >> $L/round.log; }
busy() { pgrep -f "run_round.sh|run_round_extra.sh|run_probes.sh|run_completion.sh|retry_w3.sh" >/dev/null; }
until grep -q "round runs done" $L/round.log && grep -q "extra extended done" $L/round.log && ! busy; do sleep 900; done
log "finish: sweep start"
for pass in 1 2 3; do
  cd $P
  for b in $(cat $Q/w7/retained_list.txt $Q/w7/extra_list.txt); do
    for m in gpt-6.2-sol gemini-4-neon claude-fable-5-2; do
      rj="$exp1/extended_500/$b/runs/$m/run.json"
      [ $m = gemini-4-neon ] && ! grep -qx "$b" $Q/w7/retained_text_list.txt $Q/w7/extra_text_list.txt && continue
      [ -f "$rj" ] && [ "$(python3 -c "import json;print(json.load(open('$rj')).get('state'))")" = completed ] && continue
      python3 $Q/w7/extended.py run $b --model $m --workers 2 --include-pending >> $L/sweep.log 2>&1
    done
  done
  cd $exp1
  for c in w3-bh-hte-ood w6-trialbench chemllmbench-iupac w8-bprna-new w8-bprna-ts0-macro w6-completerxn w6-bend w8-ogbg-molhiv g3-w2-hint-phase-i ecg200 w6-scgpt-hpancreas-allgenes g4-german-covid-nowcast-revisions w8-casmi-2016-cat1-resumed; do
    for rj in conversions/$c/runs/*/run.json; do
      st=$(python3 -c "import json;print(json.load(open('$rj')).get('state'))"); [ "$st" = completed ] && continue
      m=${${rj:h}:t}; python3 -B tool/rawbench.py run conversions/$c --model $m --workers 2 >> $L/sweep.log 2>&1
    done
  done
  cd $R && python3 effort_runs.py --run --execute --workers 2 >> effort_full_run.log 2>&1
  python3 completion_probe.py run --execute --models gpt-6.2-sol gemini-4-neon claude-fable-5-2 claude-opus-5-5 --codex-home "$H" >> completion_full_run.log 2>&1
  log "finish: sweep pass $pass done"
done
cd $R && python3 effort_runs.py --score >> effort_full_run.log 2>&1; python3 completion_probe.py score >> completion_full_run.log 2>&1
python3 identifier/identifier_probe.py score >> $L/identifier.log 2>&1
cd $P; for b in $(cat $Q/w7/retained_list.txt $Q/w7/extra_list.txt); do python3 $Q/w7/extended.py score $b --include-pending >> $L/extended_score.log 2>&1 || python3 $Q/w7/extended.py score $b >> $L/extended_score.log 2>&1; done
log "finish: starting W9"
python3 ~/programs/ai-skills/scripts/codex_worker.py run --name w9_final --cd $P --brief $Q/briefs/w9_final_integration.md --out $Q/logs --model gpt-6.2-sol --effort high --sandbox workspace-write --writable-root $P/analysis --writable-root $P/data --writable-root $P/workers/nature-2026-11-27 --writable-root $P/checks --writable-root $Q --writable-root $P/backup_2026-12-03 --analysis --timeout 21600 --accept "test -s $Q/W9_REPORT.md" >> $L/w9.log 2>&1
log "finish: W9 exit $?"
