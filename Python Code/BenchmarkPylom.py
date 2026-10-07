import time
import numpy as np
from mpi4py import MPI
import sys
try:
    import pylom.math as math          # older package name
except ImportError:
    import pyLOM                        # pip package pyLowOrder
    math = pyLOM.math

def is_close(a, b, tol=1e-4):
    return abs(a - b) < tol

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # global number of rows: first command-line argument (default 10000)
    m_global_fixed = int(sys.argv[1]) if len(sys.argv) > 1 else 10000
    m_local = m_global_fixed // size
    b = 21

    # ============================================================
    # 1. Generate local matrix A_local (Matches std::srand(42 + rank))
    # ============================================================
    np.random.seed(42 + rank)
    A_local = np.random.rand(m_local, b).astype(np.float64)

    WARMUP_RUNS = 1
    TIMED_RUNS = 100

    # ============================================================
    # 2. Warm-up
    # ============================================================
    comm.Barrier()
    warmup_start = time.perf_counter()

    # PyLOM TSQR returns (Q_local, R)
    Q_local, R_result = math.tsqr(A_local)

    for _ in range(1, WARMUP_RUNS):
        Q_local, R_result = math.tsqr(A_local)

    comm.Barrier()
    warmup_elapsed = time.perf_counter() - warmup_start

    # ============================================================
    # 3. Timed runs
    # ============================================================
    timings = []

    for _ in range(TIMED_RUNS):
        comm.Barrier()
        start_time = time.perf_counter()

        Q_local, R_result = math.tsqr(A_local)

        comm.Barrier()
        end_time = time.perf_counter()

        timings.append(end_time - start_time)

    # ============================================================
    # 4. Calculate timing statistics
    # ============================================================
    local_total = sum(timings)
    local_average = local_total / TIMED_RUNS
    local_min = min(timings)
    local_max = max(timings)

    # Global reductions across ranks matching C++ logic
    global_average = comm.reduce(local_average, op=MPI.MAX, root=0)
    global_min = comm.reduce(local_min, op=MPI.MIN, root=0)
    global_max = comm.reduce(local_max, op=MPI.MAX, root=0)

    # ============================================================
    # 5. Print performance results
    # ============================================================
    if rank == 0:
        print("\n========================================")
        print("        PyLOM TSQR PERFORMANCE RESULTS  ")
        print("========================================")
        print(f"Processes       : {size}")
        print(f"Global rows     : {m_global_fixed}")
        print(f"Local rows      : {m_local}")
        print(f"Columns         : {b}")
        print(f"Warm-up runs    : {WARMUP_RUNS}")
        print(f"Timed runs      : {TIMED_RUNS}")

        print(f"\nWarm-up time    : {warmup_elapsed:.6f} seconds")

        print(f"\nTiming statistics over {TIMED_RUNS} runs:")
        print(f"Average time    : {global_average:.6f} seconds")
        print(f"Minimum time    : {global_min:.6f} seconds")
        print(f"Maximum time    : {global_max:.6f} seconds")
        print(f"Total time      : {local_total:.6f} seconds (rank 0)")
        print("========================================")

    # ============================================================
    # 6. Gather full A to rank 0 for verification
    # ============================================================
    global_A_data = None
    if rank == 0:
        global_A_data = np.empty((size, m_local, b), dtype=np.float64)

    comm.Gather(A_local, global_A_data, root=0)

    # ============================================================
    # 7. Mathematical verification
    # ============================================================
    if rank == 0:
        # Reshape stacked gathered array into (m_global_fixed, b)
        A_global = global_A_data.reshape(m_global_fixed, b)

        # Sequential reference QR using NumPy (calls LAPACK dgeqrf)
        _, R_sequential = np.linalg.qr(A_global)

        # Compare R matrices
        r_matches = True
        for i in range(b):
            for j in range(i, b):
                if not is_close(abs(R_result[i, j]), abs(R_sequential[i, j])):
                    r_matches = False
                    break

        print("\n========================================")
        print("        R MATRIX VALIDATION            ")
        print("========================================")

        if r_matches:
            print("SUCCESS: PyLOM TSQR R matches the sequential R matrix.")
        else:
            print("FAILURE: PyLOM TSQR R does not match the sequential R matrix.")

        print("\n===============================")
        print(" PARALLEL PyLOM TSQR R MATRIX")
        print("===============================")
        print(np.round(R_result, 4))

        print("\n===============================")
        print(" SEQUENTIAL REFERENCE R MATRIX")
        print("===============================")
        print(np.round(R_sequential, 4))
        print("===============================")

if __name__ == "__main__":
    main()