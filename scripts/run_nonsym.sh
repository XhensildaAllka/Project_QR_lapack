#!/bin/bash
# Non-symmetric experiment: old solver (sym) vs new solver (gen)
# 100x100 grid, 4 processes, l = 4, TSQR. One output line per run in nonsym.txt
export OPENBLAS_NUM_THREADS=1

echo "gamma q solver seed exact ritz imag relerr resid" > nonsym.txt   # header

for g in 0.1 0.5; do                  # convection strength (gx = gy = g)
  for q in 10 20 40; do               # Krylov depth
    for s in sym gen; do              # eigensolver for H
      for seed in 1 2 3 4 5; do       # random start block
        out=$(mpirun -np 4 ./Apps/stencil2d_main 100 100 4 $q 4 $g $g tsqr $seed $s)
        # take the number after ": " on the lines we need, print one row
        echo "$out" | LC_ALL=C awk -F': ' -v g=$g -v q=$q -v s=$s -v sd=$seed '
          /exact/       {ex=$2}
          /Ritz value/  {r=$2}
          /imaginary/   {im=$2}
          /relative/    {e=$2}
          /residual/    {res=$2}
          END {print g, q, s, sd, ex, r, im, e, res}' >> nonsym.txt
      done
    done
  done
done
cat nonsym.txt