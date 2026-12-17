# Fonctions communes aux scripts remote_*.sh (à sourcer, pas à exécuter).
#
# Le PC fixe est un Windows 11 dont l'OpenSSH ouvre cmd.exe ; le calcul se
# fait dans WSL2 (Ubuntu). L'alias ssh "fixe" de ~/.ssh/config lance déjà
# `wsl.exe -d Ubuntu` avec un TTY : pour un usage scripté on neutralise ces
# deux options et on passe par wsl.exe explicitement.

FIXE_HOST="${FIXE_HOST:-fixe}"
FIXE_DISTRO="${FIXE_DISTRO:-Ubuntu}"
FIXE_HOME="${FIXE_HOME:-/home/antoine}"
FIXE_ROOT="${FIXE_ROOT:-$FIXE_HOME/work/tensap}"
FIXE_RUNS="${FIXE_RUNS:-$FIXE_HOME/work/runs}"
FIXE_ENV="${FIXE_ENV:-tensap-fixe}"

# Racine locale du dépôt tensap (dev/remote/.. /..)
LOCAL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

SSH_OPTS=(-o BatchMode=yes -o RemoteCommand=none -o RequestTTY=no
          -o ConnectTimeout=10 -o ServerAliveInterval=30)

# Exécute un script bash (lu sur stdin) dans WSL, shell de login.
fixe_sh() {
    ssh "${SSH_OPTS[@]}" "$FIXE_HOST" wsl.exe -d "$FIXE_DISTRO" -- bash -ls
}

# Commande Windows brute (cmd.exe).
fixe_win() {
    ssh "${SSH_OPTS[@]}" "$FIXE_HOST" "$@"
}

# rsync à travers le sshd Windows : le rsync distant est celui de WSL.
fixe_rsync() {
    rsync -a -e "ssh ${SSH_OPTS[*]}" \
          --rsync-path="wsl.exe -d $FIXE_DISTRO -- rsync" "$@"
}

# WSL2 arrête la distribution quelques secondes après la fermeture du dernier
# wsl.exe client, ce qui tue tmux à la déconnexion ssh. Un processus lancé
# depuis la session ssh meurt avec elle (job object de l'OpenSSH Windows) :
# le maintien en vie doit venir d'une tâche planifiée Windows "WSL-keepalive"
# (voir README.md). On vérifie qu'elle tourne et on la relance si besoin.
fixe_keepalive() {
    fixe_win 'schtasks /run /tn WSL-keepalive' >/dev/null 2>&1
    if ! fixe_sh <<<'pgrep -f "^sleep 2147483647$" >/dev/null'; then
        sleep 3
        if ! fixe_sh <<<'pgrep -f "^sleep 2147483647$" >/dev/null'; then
            echo "ATTENTION : pas de keepalive WSL sur $FIXE_HOST (tâche WSL-keepalive absente ?)." >&2
            echo "            Le job risque de mourir à la déconnexion. Voir dev/remote/README.md." >&2
            return 1
        fi
    fi
}

PUSH_EXCLUDES=(--exclude '__pycache__/' --exclude '*.pyc' --exclude '.DS_Store'
               --exclude '.idea/' --exclude '.pytest_cache/' --exclude '*.egg-info/'
               --exclude 'dev/remote/inbox/')

# Pousse le code (package tensap + dev/) vers le PC fixe.
# --update : ne jamais écraser un fichier plus récent côté fixe (résultats
# produits là-bas et pas encore rapatriés).
fixe_push() {
    fixe_sh <<<"mkdir -p $FIXE_ROOT $FIXE_RUNS"
    fixe_rsync --update "${PUSH_EXCLUDES[@]}" \
        "$LOCAL_ROOT/tensap" "$LOCAL_ROOT/dev" "$LOCAL_ROOT/pyproject.toml" \
        "$FIXE_HOST:$FIXE_ROOT/"
}
