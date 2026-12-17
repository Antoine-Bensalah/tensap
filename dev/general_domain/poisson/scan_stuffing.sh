#!/bin/bash
# rank vs number of facets N and coarse level l0 (stuffing triangulation)
export PYTHONPATH=/mnt/project-files/qtt_domaines/poisson
for l0 in 4 5 6; do
  for s in cstar64 cstar256 cstar1024 cstar4096 disk64 disk256 disk1024 disk4096; do
    timeout 900 python test_stuffing.py $s $l0 2 2>&1 | grep '^{' | cut -c1-400
  done
done
