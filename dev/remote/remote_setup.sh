#!/usr/bin/env bash
# Crée (ou met à jour) l'environnement de calcul sur le PC fixe, puis écrit
# environment-fixe.lock.txt (versions exactes) à côté de ce script.
#   dev/remote/remote_setup.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"

fixe_push
fixe_sh <<EOF
set -e
source ~/miniforge3/etc/profile.d/conda.sh
cd $FIXE_ROOT/dev/remote
if conda env list | grep -q "^$FIXE_ENV "; then
    mamba env update -y -n $FIXE_ENV -f environment-fixe.yml
else
    mamba env create -y -f environment-fixe.yml
fi
conda activate $FIXE_ENV
# torchtt après torch, sans isolation : son extension C++ se compile contre
# le torch installé (sinon repli silencieux sur l'implémentation Python).
pip install --no-build-isolation --no-cache-dir "torchTT>=0.4"
python - <<'PY'
import torch, torchtt, numpy, scipy
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("torchtt C++:", getattr(torchtt, "_flag_use_cpp", "?"))
PY
pip freeze > environment-fixe.lock.txt
EOF
fixe_rsync "$FIXE_HOST:$FIXE_ROOT/dev/remote/environment-fixe.lock.txt" "$LOCAL_ROOT/dev/remote/"
echo "Env $FIXE_ENV prêt ; versions dans dev/remote/environment-fixe.lock.txt"
