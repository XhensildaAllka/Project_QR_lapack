#!/bin/bash
# Strong scaling sweep for RBK+TSQR on StencilOperator.
# Fixed matrix size (n), varying number of MPI processes.
# Writes one row per run into a CSV file.

set -e   # stop the script immediately if any command fails
export OPENBLAS_NUM_THREADS=1

BINARY="./build/Apps/stencil_main"
N=100000
BLOCK_SIZE=4
DEPTH=10
NUM_PAIRS=4
METHOD="tsqr"
SEED=12345

PROCESSES=(1 2 4 8)

OUTFILE="strong_scaling_n${N}_Blas.csv"
echo "processes,n,blockSize,depth,matvec,gramSchmidt,orthogonalize,rayleighRitz,total,relError,orthogonalityError" > "$OUTFILE"

for P in "${PROCESSES[@]}"; do
    echo "Running with $P processes..."

    OUTPUT=$(mpirun -np "$P" "$BINARY" "$N" "$BLOCK_SIZE" "$DEPTH" "$NUM_PAIRS" "$METHOD" "$SEED")

    MATVEC=$(echo "$OUTPUT" | grep -F "A * block" | awk -F':' '{print $2}' | tr -d ' ')
    GRAMSCHMIDT=$(echo "$OUTPUT" | grep -F "Gram-Schmidt" | awk -F':' '{print $2}' | tr -d ' ')
    ORTHOGONALIZE=$(echo "$OUTPUT" | grep -F "orthogonalization  :" | awk -F':' '{print $2}' | tr -d ' ')
    RAYLEIGHRITZ=$(echo "$OUTPUT" | grep -F "Rayleigh-Ritz" | awk -F':' '{print $2}' | tr -d ' ')
    TOTAL=$(echo "$OUTPUT" | grep -F "TOTAL" | awk -F':' '{print $2}' | tr -d ' ')
    RELERROR=$(echo "$OUTPUT" | grep -F "relative eigenvalue error" | awk -F':' '{print $2}' | tr -d ' ')
    ORTHERR=$(echo "$OUTPUT" | grep -F "basis orthogonality" | awk -F':' '{print $2}' | tr -d ' ')

    echo "$P,$N,$BLOCK_SIZE,$DEPTH,$MATVEC,$GRAMSCHMIDT,$ORTHOGONALIZE,$RAYLEIGHRITZ,$TOTAL,$RELERROR,$ORTHERR" >> "$OUTFILE"
done