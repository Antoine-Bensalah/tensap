source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/poisson
echo "## $(date -Is) $(hostname) :: dev/general_domain/poisson :: python bpx_solve.py bpx2 10 12 14 "
python bpx_solve.py bpx2 10 12 14 
