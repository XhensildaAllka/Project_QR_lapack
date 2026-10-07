#!/bin/bash
# TSQR (Q + R) strong scaling: original C++ vs BLAS/LAPACK C++ vs pyLOM.
#
# All three factor the SAME kind of matrix: random entries in [0,1), n x 21,
# rows split evenly over P processes. Each point = average of 100 timed runs
# after 1 warm-up, slowest process, with a barrier before and after each run.
#
# Run from the BLAS project root:   bash scripts/sweep_tsqr_compare.sh
# Edit the two paths below first.

set -e

# ---- paths: EDIT THESE -------------------------------------------------
ORIG_BIN="../Project_QR_original/build/Tests/test_tsqr_q"   # original (loops) build
BLAS_BIN="./build/Tests/test_tsqr_q"                         # this (BLAS/LAPACK) build
PYLOM_SCRIPT="./Python Code/BenchmarkPylom.py"
# -------------------------------------------------------------------------

N_VALUES=(10000 100000)
PROCESSES=(1 2 4 8)

# one BLAS thread per MPI process, for C++ (OpenBLAS) AND for NumPy inside pyLOM
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

OUTDIR="results_tsqr"
OUTFILE="$OUTDIR/tsqr_compare.csv"
mkdir -p "$OUTDIR"
echo "version,n,processes,avg,min,max,check" > "$OUTFILE"

# the original test_tsqr_q has the size hard-coded, so we pass it as an argument;
# make sure the original build has the same small change (see the note in the chat)
for N in "${N_VALUES[@]}"; do
    for P in "${PROCESSES[@]}"; do
        for VERSION in original blas pylom; do
            echo "Running $VERSION, n=$N, P=$P ..."
            case $VERSION in
                original) OUT=$(mpirun -np "$P" "$ORIG_BIN" "$N") ;;
                blas)     OUT=$(mpirun -np "$P" "$BLAS_BIN" "$N") ;;
                pylom)    OUT=$(mpirun -np "$P" python3 "$PYLOM_SCRIPT" "$N") ;;
            esac
            AVG=$(echo "$OUT" | grep -F "Average time" | awk -F':' '{print $2}' | awk '{print $1}')
            MIN=$(echo "$OUT" | grep -F "Minimum time" | awk -F':' '{print $2}' | awk '{print $1}')
            MAX=$(echo "$OUT" | grep -F "Maximum time" | awk -F':' '{print $2}' | awk '{print $1}')
            if echo "$OUT" | grep -q "SUCCESS"; then CHECK=pass; else CHECK=FAIL; fi
            echo "$VERSION,$N,$P,$AVG,$MIN,$MAX,$CHECK" >> "$OUTFILE"
        done
    done
done

echo "Done. Results in $OUTFILE"
echo "Plot with:  cd \"Python Code\" && python3 plot_tsqr_compare.py"