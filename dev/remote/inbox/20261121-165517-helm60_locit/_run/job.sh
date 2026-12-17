source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/poisson
echo "## $(date -Is) $(hostname) :: dev/general_domain/poisson :: bash -c LOCAL_IT=300\ python\ -W\ ignore\ -u\ helm_tt.py\ 60\ 8\ 9\;\ LOCAL_IT=300\ python\ -W\ ignore\ -u\ helm_tt.py\ 120\ 9\ 10 "
bash -c LOCAL_IT=300\ python\ -W\ ignore\ -u\ helm_tt.py\ 60\ 8\ 9\;\ LOCAL_IT=300\ python\ -W\ ignore\ -u\ helm_tt.py\ 120\ 9\ 10 
