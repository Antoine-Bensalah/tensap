# rank vs l0 for several tolerances (saturation test)
export PYTHONPATH=/mnt/project-files/qtt_domaines/poisson TOLS=1e-2,1e-4,1e-6,1e-8 OUTTAG=satur
for l0 in 3 4 5 6 7; do
  for s in disk1024 bigdisk2048 cstar2048; do
    timeout 2400 python test_stuffing.py $s $l0 2 2>&1 | grep '^{' | cut -c1-500
  done
done
