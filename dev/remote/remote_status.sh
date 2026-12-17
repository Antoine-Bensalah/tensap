#!/usr/bin/env bash
# État des runs sur le PC fixe.
#   dev/remote/remote_status.sh            liste des runs (état, durée, commande)
#   dev/remote/remote_status.sh ID [N]     état + N dernières lignes du log (déf. 30)
#   dev/remote/remote_status.sh -k ID      tue le run (session tmux)
set -euo pipefail
source "$(dirname "$0")/common.sh"

if [[ ${1:-} == -k ]]; then
    fixe_sh <<<"tmux kill-session -t '$2' && echo 'run $2 tué'"
    exit
fi
if [[ -n ${1:-} ]]; then
    fixe_sh <<EOF
R=$FIXE_RUNS/$1
[ -d \$R ] || { echo "run inconnu : $1"; exit 1; }
cat \$R/meta.txt
if [ -f \$R/exit_code ]; then echo "état : terminé, code \$(cat \$R/exit_code)";
elif tmux has-session -t '$1' 2>/dev/null; then echo "état : en cours";
else echo "état : interrompu (ni tmux ni code de sortie)"; fi
echo "--- log (fin) ---"; tail -n ${2:-30} \$R/log.txt 2>/dev/null
EOF
    exit
fi
fixe_sh <<EOF
cd $FIXE_RUNS 2>/dev/null || exit 0
for R in \$(ls -1 | tail -n 20); do
    if [ -f \$R/exit_code ]; then S="fini(\$(cat \$R/exit_code))";
    elif tmux has-session -t "\$R" 2>/dev/null; then S="EN COURS";
    else S="interrompu"; fi
    printf '%-40s %-11s %s\n' "\$R" "\$S" "\$(sed -n 's/^cmd=//p' \$R/meta.txt)"
done
echo "charge : \$(cut -d' ' -f1-3 /proc/loadavg)   mém. libre : \$(free -g | awk '/Mem/{print \$7}') Go"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/GPU : /'
EOF
