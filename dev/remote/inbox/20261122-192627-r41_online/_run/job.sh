source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/helmholtz/cabine
echo "## $(date -Is) $(hostname) :: dev/general_domain/helmholtz/cabine :: bash -c python\ -W\ ignore\ -u\ r41_online.py\ --mode\ local\ --rows\ 1\ 2\ 4\ 7\ --m\ 4\ 8\ 12\;\ python\ -W\ ignore\ -u\ r41_online.py\ --mode\ global\ --rows\ 1\ 2\ 4\ 7\ --m\ 4\ 8\ 12 "
bash -c python\ -W\ ignore\ -u\ r41_online.py\ --mode\ local\ --rows\ 1\ 2\ 4\ 7\ --m\ 4\ 8\ 12\;\ python\ -W\ ignore\ -u\ r41_online.py\ --mode\ global\ --rows\ 1\ 2\ 4\ 7\ --m\ 4\ 8\ 12 
