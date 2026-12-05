#!/bin/zsh
# Group B runs for the models that are neither Fable (guarded lane) nor the retired Gemini 3.8 Flash
source ${0:A:h}/env.sh; cd $exp1
zsh run_list.sh gemini-4-neon record,metadata 4 ${B[@]/#/conversions/} >> $L/bgroup.log 2>&1
for m in gpt-6.2-astra gemini-4-hydrogen; do zsh run_list.sh $m record 4 ${B[@]/#/conversions/} >> $L/bgroup.log 2>&1; done
log "lane bgroup ended"; echo 0 > $L/done/bgroup
