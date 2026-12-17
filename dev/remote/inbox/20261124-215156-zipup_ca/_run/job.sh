source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/helmholtz/cabine
echo "## $(date -Is) $(hostname) :: dev/general_domain/helmholtz/cabine :: bash -c ZIPUP=1\ NODISK=1\ python\ -W\ ignore\ -u\ bpx_hier_solve.py\ 3\;\ ZIPUP=1\ NODISK=1\ python\ -W\ ignore\ -u\ bpx_hier_solve.py\ 4 "
bash -c ZIPUP=1\ NODISK=1\ python\ -W\ ignore\ -u\ bpx_hier_solve.py\ 3\;\ ZIPUP=1\ NODISK=1\ python\ -W\ ignore\ -u\ bpx_hier_solve.py\ 4 
