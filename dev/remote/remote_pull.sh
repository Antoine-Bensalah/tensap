#!/usr/bin/env bash
# Rapatrie ce qu'un run a produit sur le PC fixe (fichiers créés ou modifiés
# depuis son lancement, partout sous tensap/ : results/, figures, .npz...).
#
#   dev/remote/remote_pull.sh [-w] ID
#   -w   attendre la fin du run avant de rapatrier
#
# Les fichiers arrivent d'abord dans dev/remote/inbox/ID/ puis sont copiés à
# leur place dans l'arborescence locale. Si le fichier local a été modifié
# sur le Mac depuis le lancement du run (ex. un .jsonl complété localement),
# il n'est PAS écrasé : la version du fixe est posée à côté, en NOM.fixe.EXT.
set -euo pipefail
source "$(dirname "$0")/common.sh"

WAIT=0
[[ ${1:-} == -w ]] && { WAIT=1; shift; }
ID=${1:?usage: remote_pull.sh [-w] ID}
RUN="$FIXE_RUNS/$ID"
INBOX="$LOCAL_ROOT/dev/remote/inbox/$ID"
mkdir -p "$INBOX"

if [[ $WAIT == 1 ]]; then
    until fixe_sh <<<"test -f $RUN/exit_code || ! tmux has-session -t '$ID' 2>/dev/null"; do
        sleep 60
    done
fi

LIST="$INBOX/.files"
fixe_sh <<EOF > "$LIST"
cd $FIXE_ROOT && find . -type f -newer $RUN/start \
    ! -path '*/__pycache__/*' ! -name '*.pyc' ! -path './dev/remote/*' | sed 's|^\./||'
EOF
fixe_rsync --files-from="$LIST" "$FIXE_HOST:$FIXE_ROOT/" "$INBOX/"
fixe_rsync "$FIXE_HOST:$RUN/" "$INBOX/_run/"

PUSH_EPOCH=$(cat "$INBOX/.push_epoch" 2>/dev/null || echo 0)
mtime() { stat -f %m "$1" 2>/dev/null || stat -c %Y "$1"; }
n=0 c=0
while IFS= read -r f; do
    [[ -n $f ]] || continue
    dst="$LOCAL_ROOT/$f"
    mkdir -p "$(dirname "$dst")"
    if [[ -e $dst && $(mtime "$dst") -gt $PUSH_EPOCH ]]; then
        base=${f%.*} ext=${f##*.}
        [[ $base == "$f" ]] && alt="$f.fixe" || alt="$base.fixe.$ext"
        cp -p "$INBOX/$f" "$LOCAL_ROOT/$alt"
        echo "CONFLIT : $f modifié sur le Mac pendant le run -> version du fixe dans $alt"
        c=$((c + 1))
    else
        cp -p "$INBOX/$f" "$dst"
        n=$((n + 1))
    fi
done < "$LIST"

echo "run $ID : $n fichier(s) mis en place, $c conflit(s). Log : dev/remote/inbox/$ID/_run/log.txt"
[[ -f $INBOX/_run/exit_code ]] && echo "code de sortie : $(cat "$INBOX/_run/exit_code")"
