#!/usr/bin/env bash
# Lance une commande sur le PC fixe, dans tmux, après avoir poussé le code.
#
#   dev/remote/remote_run.sh [options] -- CMD [ARGS...]
#
#   -n NOM      nom court du run (défaut : nom du script)
#   -C DOSSIER  dossier de travail, relatif à la racine tensap
#               (défaut : dossier courant s'il est dans tensap, sinon la racine)
#   -t N        threads OpenMP/MKL/torch (défaut : 6 = cœurs physiques)
#   -a          mode attaché : la commande tourne dans la session ssh (sortie
#               en direct, meurt si la connexion coupe). Automatique si le
#               keepalive WSL est absent.
#
# Exemple :
#   cd dev/general_domain/poisson
#   ../../remote/remote_run.sh -n bpx15 -- python bpx_solve.py --m 15
#
# Affiche l'identifiant du run (AAAAMMJJ-HHMMSS-NOM), à passer à
# remote_status.sh / remote_pull.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"

NAME="" SUB="" THREADS=6 ATTACH=0
while getopts "n:C:t:a" o; do
    case $o in
        n) NAME=$OPTARG ;; C) SUB=$OPTARG ;; t) THREADS=$OPTARG ;; a) ATTACH=1 ;;
        *) sed -n '2,20p' "$0"; exit 2 ;;
    esac
done
shift $((OPTIND - 1))
[[ ${1:-} == -- ]] && shift
[[ $# -gt 0 ]] || { sed -n '2,20p' "$0"; exit 2; }

if [[ -z $SUB ]]; then
    case $PWD/ in "$LOCAL_ROOT"/*) SUB=${PWD#"$LOCAL_ROOT"}; SUB=${SUB#/} ;; *) SUB=. ;; esac
fi
if [[ -z $NAME ]]; then
    for a in "$@"; do [[ $a == *.py || $a == *.sh ]] && { NAME=$(basename "${a%.*}"); break; }; done
    NAME=${NAME:-$(basename "$1")}
fi
ID="$(date +%Y%m%d-%H%M%S)-${NAME//[^A-Za-z0-9_-]/_}"
RUN="$FIXE_RUNS/$ID"
CMD=$(printf '%q ' "$@")

INBOX="$LOCAL_ROOT/dev/remote/inbox/$ID"
mkdir -p "$INBOX"
date +%s > "$INBOX/.push_epoch"
fixe_push

if [[ $ATTACH == 0 ]] && ! fixe_keepalive; then
    echo "-> passage en mode attaché (-a)." >&2
    ATTACH=1
fi

fixe_sh <<EOF
set -e
mkdir -p $RUN
touch $RUN/start
cat > $RUN/job.sh <<'JOB'
source ~/miniforge3/etc/profile.d/conda.sh
conda activate $FIXE_ENV
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=$FIXE_ROOT\${PYTHONPATH:+:\$PYTHONPATH}
cd $FIXE_ROOT/$SUB
echo "## \$(date -Is) \$(hostname) :: $SUB :: $CMD"
$CMD
JOB
cat > $RUN/meta.txt <<META
id=$ID
dir=$SUB
cmd=$CMD
threads=$THREADS
mac_push_epoch=$(cat "$INBOX/.push_epoch")
META
EOF

WRAP="bash $RUN/job.sh 2>&1 | tee $RUN/log.txt; echo \${PIPESTATUS[0]} > $RUN/exit_code"
if [[ $ATTACH == 1 ]]; then
    echo "run $ID (attaché)"
    fixe_sh <<<"$WRAP"
    fixe_sh <<<"exit \$(cat $RUN/exit_code)"
else
    fixe_sh <<<"tmux new-session -d -s '$ID' bash -c $(printf '%q' "$WRAP")"
    echo "$ID"
fi
