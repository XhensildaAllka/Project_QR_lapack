#!/bin/bash
set -e
export OPENBLAS_NUM_THREADS=1

BINARY="./build/Apps/stencil_main"
NUM_PAIRS=1
METHOD="tsqr"
P=8

N_VALUES=(10000 100000)
L_VALUES=(1 6)
Q_VALUES=(1 2 3 4 5 6 8 10 12 15 20)
SEEDS=(12345 23456 34567 45678 56789)

OUTFILE="depth_sweep_blas.csv"
echo "n,blockSize,depth,seed,processes,matvec,gramSchmidt,orthogonalize,rayleighRitz,total,relError,orthogonalityError" > "$OUTFILE"

for N in "${N_VALUES[@]}"; do
    for L in "${L_VALUES[@]}"; do
        for Q in "${Q_VALUES[@]}"; do
            for SEED in "${SEEDS[@]}"; do
                echo "Running n=$N, l=$L, q=$Q, seed=$SEED..."
                OUTPUT=$(mpirun -np "$P" "$BINARY" "$N" "$L" "$Q" "$NUM_PAIRS" "$METHOD" "$SEED")

                MATVEC=$(echo "$OUTPUT" | grep -F "A * block" | awk -F':' '{print $2}' | tr -d ' ')
                GRAMSCHMIDT=$(echo "$OUTPUT" | grep -F "Gram-Schmidt" | awk -F':' '{print $2}' | tr -d ' ')
                ORTHOGONALIZE=$(echo "$OUTPUT" | grep -F "orthogonalization  :" | awk -F':' '{print $2}' | tr -d ' ')
                RAYLEIGHRITZ=$(echo "$OUTPUT" | grep -F "Rayleigh-Ritz" | awk -F':' '{print $2}' | tr -d ' ')
                TOTAL=$(echo "$OUTPUT" | grep -F "TOTAL" | awk -F':' '{print $2}' | tr -d ' ')
                RELERROR=$(echo "$OUTPUT" | grep -F "relative eigenvalue error" | awk -F':' '{print $2}' | tr -d ' ')
                ORTHERR=$(echo "$OUTPUT" | grep -F "basis orthogonality" | awk -F':' '{print $2}' | tr -d ' ')

                echo "$N,$L,$Q,$SEED,$P,$MATVEC,$GRAMSCHMIDT,$ORTHOGONALIZE,$RAYLEIGHRITZ,$TOTAL,$RELERROR,$ORTHERR" >> "$OUTFILE"
            done
        done
    done
done

echo "Done. Results written to $OUTFILE"