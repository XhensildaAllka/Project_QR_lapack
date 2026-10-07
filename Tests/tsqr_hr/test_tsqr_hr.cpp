#include "TSQR_HR.hpp"
#include "TSQR.hpp"
#include "Matrix.hpp"
#include "MPI_Utils.hpp"
#include "HouseholderQR.hpp"

#include <iostream>
#include <chrono>
#include <numeric>
#include <algorithm>
#include <mpi.h>
#include <vector>
#include <cmath>
#include <cstdlib>

template <typename RTYPE>
bool isClose(RTYPE a, RTYPE b, RTYPE tol = 1e-4) {
    return std::abs(a - b) < tol;
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    MPI_Utils<double, uint32_t> mpi;

    uint32_t m_global_fixed = 100000;
    uint32_t m_local = m_global_fixed / size;
    uint32_t b = 21;

    // ============================================================
    // 1. Generate local matrix A_local
    // ============================================================

    std::srand(42 + rank);

    Matrix<double, uint32_t> A_local(m_local, b);

    for (uint32_t i = 0; i < m_local; ++i) {
        for (uint32_t j = 0; j < b; ++j) {
            A_local.set(
                i,
                j,
                static_cast<double>(std::rand()) / RAND_MAX
            );
        }
    }

    // ============================================================
    // Benchmark parameters
    // ============================================================

    constexpr int WARMUP_RUNS = 1;
    constexpr int TIMED_RUNS  = 100;

    std::vector<double> timings;
    timings.reserve(TIMED_RUNS);

    // ============================================================
    // 2. Warm-up
    // ============================================================

    MPI_Barrier(MPI_COMM_WORLD);

    auto warmup_start = std::chrono::high_resolution_clock::now();

    // First call initializes 'result' and executes the warm-up iteration
    QRResult<double, uint32_t> result = tsqr_hr(A_local, mpi);

    for (int w = 1; w < WARMUP_RUNS; ++w) {
        result = tsqr_hr(A_local, mpi);
    }

    MPI_Barrier(MPI_COMM_WORLD);

    auto warmup_end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> warmup_elapsed =
        warmup_end - warmup_start;

    // ============================================================
    // 3. Timed runs
    // ============================================================

    for (int run = 0; run < TIMED_RUNS; ++run) {

        MPI_Barrier(MPI_COMM_WORLD);

        auto start_time =
            std::chrono::high_resolution_clock::now();

        result = tsqr_hr(A_local, mpi);

        MPI_Barrier(MPI_COMM_WORLD);

        auto end_time =
            std::chrono::high_resolution_clock::now();

        std::chrono::duration<double> elapsed =
            end_time - start_time;

        timings.push_back(elapsed.count());
    }

    // ============================================================
    // 4. Calculate timing statistics
    // ============================================================

    double local_total =
        std::accumulate(timings.begin(), timings.end(), 0.0);

    double local_average =
        local_total / TIMED_RUNS;

    double local_min =
        *std::min_element(timings.begin(), timings.end());

    double local_max =
        *std::max_element(timings.begin(), timings.end());

    double global_average;
    double global_min;
    double global_max;

    // Average time is capped by the slowest process
    MPI_Reduce(
        &local_average,
        &global_average,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // Minimum time across ranks must use MPI_MIN
    MPI_Reduce(
        &local_min,
        &global_min,
        1,
        MPI_DOUBLE,
        MPI_MIN,
        0,
        MPI_COMM_WORLD
    );

    // Maximum time across ranks uses MPI_MAX
    MPI_Reduce(
        &local_max,
        &global_max,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        0,
        MPI_COMM_WORLD
    );

    // ============================================================
    // 5. Print performance results
    // ============================================================

    if (rank == 0) {

        std::cout << "\n========================================"
                  << std::endl;
        std::cout << "        TSQR-HR PERFORMANCE RESULTS"
                  << std::endl;
        std::cout << "========================================"
                  << std::endl;

        std::cout << "Processes       : " << size << std::endl;
        std::cout << "Global rows     : " << m_global_fixed << std::endl;
        std::cout << "Local rows      : " << m_local << std::endl;
        std::cout << "Columns         : " << b << std::endl;
        std::cout << "Warm-up runs    : " << WARMUP_RUNS << std::endl;
        std::cout << "Timed runs      : " << TIMED_RUNS << std::endl;

        std::cout << "\nWarm-up time    : "
                  << warmup_elapsed.count()
                  << " seconds" << std::endl;

        std::cout << "\nTiming statistics over "
                  << TIMED_RUNS << " runs:" << std::endl;

        std::cout << "Average time    : "
                  << global_average
                  << " seconds" << std::endl;

        std::cout << "Minimum time    : "
                  << global_min
                  << " seconds" << std::endl;

        std::cout << "Maximum time    : "
                  << global_max
                  << " seconds" << std::endl;

        std::cout << "Total time      : "
                  << local_total
                  << " seconds (rank 0)"
                  << std::endl;

        std::cout << "========================================"
                  << std::endl;
    }

    // ============================================================
    // 6. Gather full A and full Y to rank 0 for verification
    // ============================================================

    uint32_t m_global = m_local * size;

    std::vector<double> global_A_data;
    std::vector<double> global_Y_data;

    if (rank == 0) {
        global_A_data.resize(m_global * b);
        global_Y_data.resize(m_global * b);
    }

    MPI_Gather(
        A_local.getData(),
        m_local * b,
        MPI_DOUBLE,
        global_A_data.data(),
        m_local * b,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    MPI_Gather(
        result.Y.getData(),
        m_local * b,
        MPI_DOUBLE,
        global_Y_data.data(),
        m_local * b,
        MPI_DOUBLE,
        0,
        MPI_COMM_WORLD
    );

    // ============================================================
    // 7. Mathematical verification
    // ============================================================

    if (rank == 0) {

        Matrix<double, uint32_t> A_global(m_global, b);
        Matrix<double, uint32_t> Y_global(m_global, b);

        size_t idx = 0;

        for (int p = 0; p < size; ++p) {
            for (uint32_t i = 0; i < m_local; ++i) {
                for (uint32_t j = 0; j < b; ++j) {

                    A_global.set(
                        p * m_local + i,
                        j,
                        global_A_data[idx]
                    );
                    Y_global.set(
                        p * m_local + i,
                        j,
                        global_Y_data[idx]
                    );
                    ++idx;
                }
            }
        }

        // Sequential reference QR
        QRResult<double, uint32_t> sequential_qr =
            householder_qr(A_global);

        // Compare R matrices
        bool r_matches = true;

        for (uint32_t i = 0; i < b; ++i) {
            for (uint32_t j = i; j < b; ++j) {

                if (!isClose(
                        std::abs(result.R.get(i, j)),
                        std::abs(sequential_qr.R.get(i, j))
                    )) {

                    r_matches = false;
                }
            }
        }

        // Reconstruct Q_global = [I;0] - Y_global * (T * (Y_top^T * [I;0]))
        Matrix<double, uint32_t> Y_top = Y_global.getSubmatrix(0, b - 1, 0, b - 1);
        Matrix<double, uint32_t> seed = Matrix<double, uint32_t>::stackVertical(
            Matrix<double, uint32_t>::identity(b),
            Matrix<double, uint32_t>::zeros(m_global - b, b));

        Matrix<double, uint32_t> YtSeed   = Matrix<double, uint32_t>::multiply(Y_top.transpose(), Matrix<double, uint32_t>::identity(b));
        Matrix<double, uint32_t> TYtSeed  = Matrix<double, uint32_t>::multiply(result.T, YtSeed);
        Matrix<double, uint32_t> YTYtSeed = Matrix<double, uint32_t>::multiply(Y_global, TYtSeed);
        Matrix<double, uint32_t> Q_global = Matrix<double, uint32_t>::subtract(seed, YTYtSeed);

        // Check: Q * R ~= A
        Matrix<double, uint32_t> recon = Matrix<double, uint32_t>::multiply(Q_global, result.R);
        double max_recon_err = 0.0;
        for (uint32_t i = 0; i < m_global; ++i) {
            for (uint32_t j = 0; j < b; ++j) {
                max_recon_err = std::max(max_recon_err, std::abs(recon.get(i, j) - A_global.get(i, j)));
            }
        }

        // Check: I - Q^T Q ~= 0
        Matrix<double, uint32_t> QtQ = Matrix<double, uint32_t>::multiply(Q_global.transpose(), Q_global);
        double max_ortho_err = 0.0;
        for (uint32_t i = 0; i < b; ++i) {
            for (uint32_t j = 0; j < b; ++j) {
                double expected = (i == j) ? 1.0 : 0.0;
                max_ortho_err = std::max(max_ortho_err, std::abs(QtQ.get(i, j) - expected));
            }
        }

        std::cout << "\n========================================"
                  << std::endl;
        std::cout << "        TSQR-HR CORRECTNESS CHECKS"
                  << std::endl;
        std::cout << "========================================"
                  << std::endl;

        std::cout << "max |Q*R - A|        : " << max_recon_err << std::endl;
        std::cout << "max |I - Q^T Q|      : " << max_ortho_err << std::endl;

        if (r_matches) {
            std::cout
                << "SUCCESS: Parallel TSQR-HR R matches "
                << "the sequential R matrix."
                << std::endl;
        }
        else {
            std::cout
                << "FAILURE: Parallel R does not match "
                << "the sequential R matrix."
                << std::endl;
        }

        bool pass = (max_recon_err < 1e-6) && (max_ortho_err < 1e-6) && r_matches;
        std::cout << (pass ? "RESULT: PASS" : "RESULT: FAIL") << std::endl;

        // ========================================================
        // Print matrices
        // ========================================================

        std::cout << "\n==============================="
                  << std::endl;
        std::cout << " PARALLEL TSQR-HR R MATRIX"
                  << std::endl;
        std::cout << "==============================="
                  << std::endl;

        result.R.print();

        std::cout << "\n==============================="
                  << std::endl;
        std::cout << " SEQUENTIAL REFERENCE R MATRIX"
                  << std::endl;
        std::cout << "==============================="
                  << std::endl;

        sequential_qr.R.print();

        std::cout << "==============================="
                  << std::endl;
    }

    MPI_Finalize();

    return 0;
}