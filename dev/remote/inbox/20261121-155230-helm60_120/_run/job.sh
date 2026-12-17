source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/poisson
echo "## $(date -Is) $(hostname) :: dev/general_domain/poisson :: bash -c for\ k\ in\ 60\ 120\;\ do\ python\ -W\ ignore\ -u\ helm_tt.py\ \$k\ 7\ 8\ 9\ 10\ 11\;\ done "
bash -c for\ k\ in\ 60\ 120\;\ do\ python\ -W\ ignore\ -u\ helm_tt.py\ \$k\ 7\ 8\ 9\ 10\ 11\;\ done 
