#!/bin/zsh
# ext.sh <model> <list> <workers> <forward|reverse> : extended samples, up to 4 passes, marker when every benchmark is completed
source ${0:A:h}/env.sh; m=$1; items=($(cat $2)); w=$3; o=$4; [ $o = reverse ] && items=(${(Oa)items}); cd $P
for pass in 1 2 3 4; do left=0
  for b in $items; do [ "$(state $exp1/extended_500/$b/runs/$m/run.json)" = completed ] && continue
    python3 $Q/w7/extended.py run $b --model $m --workers $w --include-pending >> $L/ext_${m}_$o.log 2>&1 || true
    [ "$(state $exp1/extended_500/$b/runs/$m/run.json)" = completed ] || left=$((left+1)); done
  log "ext $m $o pass $pass left=$left"; [ $left = 0 ] && break; sleep 1200; done
log "lane ext $m $o ended, left=$left"; echo $left > $L/done/ext_${m}_$o
