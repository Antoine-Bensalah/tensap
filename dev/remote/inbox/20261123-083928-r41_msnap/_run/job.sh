source ~/miniforge3/etc/profile.d/conda.sh
conda activate tensap-fixe
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg PYTHONPATH=/home/antoine/work/tensap${PYTHONPATH:+:$PYTHONPATH}
cd /home/antoine/work/tensap/dev/general_domain/helmholtz/cabine
echo "## $(date -Is) $(hostname) :: dev/general_domain/helmholtz/cabine :: bash -c for\ r\ in\ 1\ 7\;\ do\ for\ mo\ in\ local\ global\;\ do\ python\ -W\ ignore\ -u\ r41_online.py\ --mode\ \$mo\ --rows\ \$r\ --m\ 8\ --snap\ 0.2\ --nodesnap\ 0.3\ \|\|\ echo\ FAIL\ \$mo\ \$r\;\ done\;\ done "
bash -c for\ r\ in\ 1\ 7\;\ do\ for\ mo\ in\ local\ global\;\ do\ python\ -W\ ignore\ -u\ r41_online.py\ --mode\ \$mo\ --rows\ \$r\ --m\ 8\ --snap\ 0.2\ --nodesnap\ 0.3\ \|\|\ echo\ FAIL\ \$mo\ \$r\;\ done\;\ done 
