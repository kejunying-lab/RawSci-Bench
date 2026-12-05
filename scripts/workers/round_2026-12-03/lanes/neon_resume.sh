#!/bin/zsh
# Resume the Gemini 4 Neon extended samples once the weekly Gemini allowance of agy is back (reset 8 December 2026, 06:04 UTC).
# Albert, 5 December: 「还有什么分析没有完善的再完善一下」. Same lists and workers as on 3 to 4 December.
source ${0:A:h}/env.sh
while true; do r=$(agy usage 2>/dev/null | awk -F'\t' '/Gemini Models/ && /Weekly/{print $3}' | tr -d %); [ -n "$r" ] && [ "$r" -gt 5 ] && break; log "neon resume waiting, Gemini weekly remaining ${r:-unknown}%"; sleep 1800; done
log "neon resume starting, Gemini weekly remaining $r%"
rm -f $L/done/ext_gemini-4-neon_forward $L/done/ext_gemini-4-neon_reverse
zsh ${0:A:h}/ext.sh gemini-4-neon $Q/w7/all_text_list_neon.txt 6 forward &
zsh ${0:A:h}/ext.sh gemini-4-neon $Q/w7/all_text_list_neon.txt 6 reverse
wait; log "neon resume ended"
