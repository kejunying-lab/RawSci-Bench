#!/bin/zsh
# One model over the Group B benchmarks, in its own window. The Gemini models are not run on w6-bend:
# Gemini 4 Neon needed 1.6 h a call there and 9 of 19 attempts failed (run of 25 November).
source ${0:A:h}/env.sh; cd $exp1; items=($B); [[ $1 = gemini-* ]] && items=(${B:#w6-bend})
zsh run_list.sh $1 record 4 ${items[@]/#/conversions/} >> $L/bone_$1.log 2>&1
log "lane bone $1 ended"
