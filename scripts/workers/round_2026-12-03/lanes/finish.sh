#!/bin/zsh
# Starts the final integration when every required Group B run is complete. Extended samples and effort runs enter if complete by then.
source ${0:A:h}/env.sh
missing() { n=0; for b in $B w6-scgpt-hpancreas-allgenes g4-german-covid-nowcast-revisions w8-casmi-2016-cat1-resumed; do for m in claude-fable-5-2 claude-opus-5-5 gpt-6.2-astra gpt-6.2-sol gemini-4-neon gemini-4-hydrogen; do
  [[ $b = w6-bend && $m = gemini-* ]] && continue
  [ "$(state $exp1/conversions/$b/runs/$m/run.json)" = completed ] || n=$((n+1)); done; done; echo $n; }
end=$((SECONDS+172800)); last=-1
while true; do n=$(missing); [ $n = $last ] || log "finish: $n required runs incomplete"; last=$n; [ $n = 0 ] && break
  [ $SECONDS -gt $end ] && { log "finish: 48 h passed with $n runs incomplete, W9 NOT started, coordinator decides"; exit 1; }; sleep 600; done
log "finish: Group B complete, starting W9"
python3 ~/programs/ai-skills/scripts/codex_worker.py run --name w9_final --cd $P --brief $Q/briefs/w9_final_integration.md --out $Q/logs --model gpt-6.2-sol --effort high --sandbox workspace-write --writable-root $P/analysis --writable-root $P/data --writable-root $P/workers/nature-2026-11-27 --writable-root $P/checks --writable-root $Q --writable-root $P/backup_2026-12-03 --analysis --timeout 21600 --accept "test -s $Q/W9_REPORT.md" >> $L/w9.log 2>&1
log "finish: W9 exit $?"
