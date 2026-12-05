#!/bin/zsh
# Claude Fable 5.2 effort runs (low and max), resumed 5 December 2026 on accounts with Fable allowance left.
# Albert, 5 December: 「还有什么分析没有完善的再完善一下」. 4 calls in parallel; switches to another account when the active one reaches 60% of its Fable allowance.
source ${0:A:h}/env.sh
fable_used() { cswap status 2>/dev/null | grep -i 'Fable:' | grep -o '[0-9]*%' | head -1 | tr -d %; }
guard() { while true; do u=$(fable_used); [ -n "$u" ] && [ "$u" -lt 60 ] && return
  for a in $(cswap list 2>/dev/null | awk '/^  [0-9]+:/{n=$1; sub(":","",n)} /Fable:/{p=$3; sub("%","",p); if (p+0<60) print n}'); do
    cswap switch $a >/dev/null 2>&1; u=$(fable_used); [ -n "$u" ] && [ "$u" -lt 60 ] && { log "fable effort switched to account $a ($u%)"; return; }; done
  log "fable effort waiting, no account under 60% Fable"; sleep 1800; done; }
cd $R
for pass in 1 2 3; do
  for d in effort/*/; do b=${${d%/}:t}; [ -f $d/prompts.jsonl ] || continue
    [ "$(state $d/claude-fable-5-2@low/run.json)" = completed ] && [ "$(state $d/claude-fable-5-2@max/run.json)" = completed ] && continue
    guard; python3 effort_runs.py --run --execute --workers 4 --benchmarks $b >> effort_full_run.log 2>&1; done
  left=0; for d in effort/*/; do for m in low max; do [ "$(state $d/claude-fable-5-2@$m/run.json)" = completed ] || left=$((left+1)); done; done
  log "fable effort pass $pass left=$left"; [ $left = 0 ] && break; done
echo $left > $L/done/fable_effort2
