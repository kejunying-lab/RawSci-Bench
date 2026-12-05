#!/bin/zsh
# Usage: run_ext_rev.sh <model> <list> <workers> [reverse]
P=${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}; Q=$P/workers/round_2026-12-03; L=$Q/run_logs
exp1="${RAWSCI_EXPERIMENT:-${RAWSCI_ROOT:-${0:A:h:h:h:h:h:h}}/experiment/exp1}"
export RAWBENCH_WORK="${exp1%/*}" RAWBENCH_DIRECT_TIMEOUT=21600 DISABLE_AUTOUPDATER=1 PATH="$exp1/runner-bin:$PATH"
m=$1; list=$2; w=$3; order=$4; cd $P
items=($(cat $list)); [ "$order" = reverse ] && items=(${(Oa)items})
for b in $items; do python3 $Q/w7/extended.py run $b --model $m --workers $w --include-pending >> $L/extended_${m}_$order.log 2>&1; done
echo "$(date '+%m-%d %H:%M:%S') ext $m $order done" >> $L/round.log
