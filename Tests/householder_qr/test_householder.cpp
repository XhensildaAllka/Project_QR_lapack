#include "HouseholderQR.hpp"
#include "Matrix.hpp"
#include <iostream>
#include <cmath>
#include <chrono>
#include <vector>

template <typename RTYPE>
bool isClose(RTYPE a, RTYPE b, RTYPE tol = 1e-6) {
    return std::abs(a - b) < tol;
}

int main() {
    // Define a test matrix A
    Matrix<double, uint32_t> A(3, 2);
    A.set(0, 0, 1.0);
    A.set(0, 1, 2.0);
    A.set(1, 0, 3.0);
    A.set(1, 1, 4.0);
    A.set(2, 0, 5.0);
    A.set(2, 1, 6.0);

    // Perform Householder QR decomposition
    QRResult<double, uint32_t> R_result = householder_qr(A);

    // Print the results
    std::cout << "Matrix Y:" << std::endl;
    R_result.Y.print();
    std::cout << "Matrix T:" << std::endl;
    R_result.T.print();
    std::cout << "Matrix R:" << std::endl;
    R_result.R.print();



    std::cout << "\n=== Verification ===" << std::endl;

    // Test 1 — check Y
    {
        std::cout << "Test 1: Y entries... ";
        bool pass = true;
        pass = pass && isClose(R_result.Y.get(0, 0), 1.0);
        pass = pass && isClose(R_result.Y.get(0, 1), 0.0);
        pass = pass && isClose(R_result.Y.get(1, 0), 0.433772, 1e-5);
        pass = pass && isClose(R_result.Y.get(1, 1), 1.0);
        pass = pass && isClose(R_result.Y.get(2, 0), 0.722953, 1e-5);
        pass = pass && isClose(R_result.Y.get(2, 1), 0.892624, 1e-5);
        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // Test 2 — check R
    {
        std::cout << "Test 2: R entries... ";
        bool pass = true;
        pass = pass && isClose(R_result.R.get(0, 0), -5.91608, 1e-4);
        pass = pass && isClose(R_result.R.get(0, 1), -7.43736, 1e-4);
        pass = pass && isClose(R_result.R.get(1, 0), 0.0);
        pass = pass && isClose(R_result.R.get(1, 1),  0.828079, 1e-4);
        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

        // Test 3 — R is upper triangular
    {
        std::cout << "Test 3: R is upper triangular... ";
        bool pass = true;
        for (uint32_t i = 0; i < R_result.R.getRows(); ++i)
            for (uint32_t j = 0; j < i; ++j)
                pass = pass && isClose(R_result.R.get(i, j), 0.0);
        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // Test 4 — Y is unit lower triangular
    {
        std::cout << "Test 4: Y is unit lower triangular... ";
        bool pass = true;
        // diagonal must be 1
        for (uint32_t i = 0; i < R_result.R.getCols(); ++i)
            pass = pass && isClose(R_result.Y.get(i, i), 1.0);
        // upper triangle must be 0
        for (uint32_t i = 0; i < R_result.R.getCols(); ++i)
            for (uint32_t j = i + 1; j < R_result.R.getCols(); ++j)
                pass = pass && isClose(R_result.Y.get(i, j), 0.0);
        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // --- PART 2: FAIR PERFORMANCE BENCHMARKS ---
    std::cout << "\n=========================================" << std::endl;
    std::cout << "    SEQUENTIAL PERFORMANCE BENCHMARKS    " << std::endl;
    std::cout << "=========================================" << std::endl;

    uint32_t b = 21;
    std::vector<uint32_t> test_sizes = {10000, 100000};
    std::vector<std::string> labels = {"Global 10k", "Global 100k"};

    for (size_t s = 0; s < test_sizes.size(); ++s) {
        uint32_t m_global = test_sizes[s];
        
        // Allocate matrix matching TSQR sizes
        Matrix<double, uint32_t> A_perf(m_global, b);
        
        // Exact matrix generation formula as TSQR with rank = 0
        for (uint32_t i = 0; i < m_global; ++i) {
            for (uint32_t j = 0; j < b; ++j) {
                A_perf.set(i, j, static_cast<double>((0 + 1) * 3 + i * b + j + 1));
            }
        }

        // Measure execution time
        auto start = std::chrono::high_resolution_clock::now();
        QRResult<double, uint32_t> perf_result = householder_qr(A_perf);
        auto end = std::chrono::high_resolution_clock::now();
        
        std::chrono::duration<double> elapsed = end - start;
        std::cout << labels[s] << " Sequential Execution Time: " << elapsed.count() << " seconds" << std::endl;
    }

        // Test 5 — check T entries
    {
        std::cout << "Test 5: T entries... ";
        bool pass = true;
        pass = pass && isClose(R_result.T.get(0, 0), 1.16903085, 1e-5);
        pass = pass && isClose(R_result.T.get(0, 1), -1.40417779, 1e-5);
        pass = pass && isClose(R_result.T.get(1, 0), 0.0);
        pass = pass && isClose(R_result.T.get(1, 1), 1.113104, 1e-5);
        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    return 0;

}