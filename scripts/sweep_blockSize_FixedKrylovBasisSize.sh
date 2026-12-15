#!/bin/bash
# Impact of the block size l at a FIXED basis size N = (q+1)*l.
# For every l we choose q = N/l - 1, so every run has a basis with exactly N columns:
# same memory and (roughly) the same arithmetic; only the split into blocks changes.
# P = 1: no communication, so we see how the method itself behaves.
#
# Run from the project root (the folder that contains build/):
#   bash scripts/sweep_fixed_basis.sh
# Output: fixed_basis_sweep.csv  (same timing columns as sweep_block_size.sh, plus N and q)

set -e
export OPENBLAS_NUM_THREADS=1   # one BLAS thread: with P = 1 OpenBLAS would otherwise use all cores

BINARY="./build/Apps/stencil_main"
NUM_PAIRS=4
METHOD="tsqr"
P=1

N_VALUES=(10000 100000)
SEEDS=(12345 23456 34567 45678 56789)

# basis size N  ->  the block sizes l that divide it (q = N/l - 1 must be >= 1)
BASIS_SIZES=(48 44)
L_FOR_48=(1 2 3 4 6 8 12 16 24)       # q = 47 23 15 11 7 5 3 2 1
L_FOR_44=(1 2 4 11 22)                # q = 43 21 10 3 1   (l = 4, q = 10 is the setting of the slides)

OUTFILE="fixed_basis_sweep.csv"
echo "n,basisSize,blockSize,depth,seed,processes,matvec,gramSchmidt,orthogonalize,rayleighRitz,total,relError,orthogonalityError" > "$OUTFILE"

for N in "${N_VALUES[@]}"; do
    for NB in "${BASIS_SIZES[@]}"; do
        if [ "$NB" -eq 48 ]; then L_VALUES=("${L_FOR_48[@]}"); else L_VALUES=("${L_FOR_44[@]}"); fi
        for L in "${L_VALUES[@]}"; do
            Q=$(( NB / L - 1 ))
            for SEED in "${SEEDS[@]}"; do
                echo "Running n=$N, N=$NB, l=$L, q=$Q, seed=$SEED..."
                OUTPUT=$(mpirun -np "$P" "$BINARY" "$N" "$L" "$Q" "$NUM_PAIRS" "$METHOD" "$SEED")

                MATVEC=$(echo "$OUTPUT" | grep -F "A * block" | awk -F':' '{print $2}' | tr -d ' ')
                GRAMSCHMIDT=$(echo "$OUTPUT" | grep -F "Gram-Schmidt" | awk -F':' '{print $2}' | tr -d ' ')
                ORTHOGONALIZE=$(echo "$OUTPUT" | grep -F "orthogonalization  :" | awk -F':' '{print $2}' | tr -d ' ')
                RAYLEIGHRITZ=$(echo "$OUTPUT" | grep -F "Rayleigh-Ritz" | awk -F':' '{print $2}' | tr -d ' ')
                TOTAL=$(echo "$OUTPUT" | grep -F "TOTAL" | awk -F':' '{print $2}' | tr -d ' ')
                RELERROR=$(echo "$OUTPUT" | grep -F "relative eigenvalue error" | awk -F':' '{print $2}' | tr -d ' ')
                ORTHERR=$(echo "$OUTPUT" | grep -F "basis orthogonality" | awk -F':' '{print $2}' | tr -d ' ')

                echo "$N,$NB,$L,$Q,$SEED,$P,$MATVEC,$GRAMSCHMIDT,$ORTHOGONALIZE,$RAYLEIGHRITZ,$TOTAL,$RELERROR,$ORTHERR" >> "$OUTFILE"
            done
        done
    done
done

echo "Done. Results written to $OUTFILE"