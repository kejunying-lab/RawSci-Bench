#!/bin/zsh
# Claude Fable 5.2: the Group B runs the final analysis needs, then the effort runs. No extended samples (Albert, 3 December: 可以不扩了). 2 calls in parallel, only while the active account's Fable allowance is under 60% used
source ${0:A:h}/env.sh
guard() { while true; do u=$(cswap status 2>/dev/null | grep -i 'Fable:' | grep -o '[0-9]*%' | head -1 | tr -d %); [ -n "$u" ] && [ "$u" -lt 60 ] && return; log "fable lane waiting, Fable allowance ${u:-unknown}% used"; sleep 1800; done; }
for pass in 1 2 3 4; do left=0; cd $exp1
  for b in $B; do [ "$(state conversions/$b/runs/claude-fable-5-2/run.json)" = completed ] && continue
    guard; python3 -B tool/rawbench.py run conversions/$b --model claude-fable-5-2 --views record --workers 2 >> $L/bgroup_fable.log 2>&1
    [ "$(state conversions/$b/runs/claude-fable-5-2/run.json)" = completed ] || left=$((left+1)); done
  log "fable group B pass $pass left=$left"; [ $left = 0 ] && break; done
echo $left > $L/done/fable_bgroup
cd $R; for d in effort/*/; do b=${${d%/}:t}; [ -f $d/prompts.jsonl ] || continue
  [ "$(state $d/claude-fable-5-2@low/run.json)" = completed ] && [ "$(state $d/claude-fable-5-2@max/run.json)" = completed ] && continue
  guard; python3 effort_runs.py --run --execute --workers 2 --benchmarks $b >> effort_full_run.log 2>&1; done
log "lane fable effort ended"; echo 0 > $L/done/fable_effort
