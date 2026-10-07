#include "Matrix.hpp"
#include <iostream>
#include <cmath>

// helper function — checks if two numbers are close enough
template <typename RTYPE>
bool isClose(RTYPE a, RTYPE b, RTYPE tolerance = 1e-10) {
    return std::abs(a - b) < tolerance;
}

int main() {

    std::cout << "=== Matrix Tests ===" << std::endl;

    // ─────────────────────────────────────────
    // TEST 1: create matrix and get/set values
    // ─────────────────────────────────────────
    {
        std::cout << "\nTest 1: get/set entries... ";

        Matrix<double, uint32_t> A(2, 2);
        A.set(0, 0, 1.0);
        A.set(0, 1, 2.0);
        A.set(1, 0, 3.0);
        A.set(1, 1, 4.0);

        bool pass = true;
        pass = pass && isClose(A.get(0, 0), 1.0);
        pass = pass && isClose(A.get(0, 1), 2.0);
        pass = pass && isClose(A.get(1, 0), 3.0);
        pass = pass && isClose(A.get(1, 1), 4.0);

        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // ─────────────────────────────────────────
    // TEST 2: columnNorm
    // ─────────────────────────────────────────
    // column 0 of our matrix is (3, 4)
    // norm = sqrt(3^2 + 4^2) = sqrt(9+16) = sqrt(25) = 5
    {
        std::cout << "Test 2: columnNorm... ";

        Matrix<double, uint32_t> A(2, 2);
        A.set(0, 0, 3.0);   // column 0 = (3, 4)
        A.set(1, 0, 4.0);
        A.set(0, 1, 0.0);
        A.set(1, 1, 0.0);

        double norm = A.columnNorm(0, 0);   // full column, start from row 0
        bool pass = isClose(norm, 5.0);

        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // ─────────────────────────────────────────
    // TEST 3: the transpose
    // ─────────────────────────────────────────
    {
        std::cout << "Test 3: transpose... ";

        Matrix<double, uint32_t> A(2, 3);
        A.set(0, 0, 1.0);
        A.set(0, 1, 2.0);
        A.set(0, 2, 3.0);
        A.set(1, 0, 4.0);
        A.set(1, 1, 5.0);
        A.set(1, 2, 6.0);

        Matrix<double, uint32_t> At = A.transpose();

        bool pass = true;
        pass = pass && (At.getRows() == 3);
        pass = pass && (At.getCols() == 2);
        pass = pass && isClose(At.get(0, 0), 1.0);
        pass = pass && isClose(At.get(1, 0), 2.0);
        pass = pass && isClose(At.get(2, 0), 3.0);
        pass = pass && isClose(At.get(0, 1), 4.0);
        pass = pass && isClose(At.get(1, 1), 5.0);
        pass = pass && isClose(At.get(2, 1), 6.0);

        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }

    // ─────────────────────────────────────────
    // TEST 4: multiply
    // ─────────────────────────────────────────
    {
        std::cout << "Test 4: multiply... ";

        Matrix<double, uint32_t> A(2, 3);
        A.set(0, 0, 1.0);
        A.set(0, 1, 2.0);
        A.set(0, 2, 3.0);
        A.set(1, 0, 4.0);
        A.set(1, 1, 5.0);
        A.set(1, 2, 6.0);

        Matrix<double, uint32_t> B(3, 2);
        B.set(0, 0, 7.0);
        B.set(0, 1, 8.0);
        B.set(1, 0, 9.0);
        B.set(1, 1, 10.0);
        B.set(2, 0, 11.0);
        B.set(2, 1, 12.0);

        Matrix<double, uint32_t> C = Matrix<double, uint32_t>::multiply(A, B);

        bool pass = true;
        pass = pass && (C.getRows() == 2);
        pass = pass && (C.getCols() == 2);
        pass = pass && isClose(C.get(0, 0), 58.0);   // row1*col1
        pass = pass && isClose(C.get(0, 1), 64.0);   // row1*col2
        pass = pass && isClose(C.get(1, 0), 139.0);   // row2*col1
        pass = pass && isClose(C.get(1, 1), 154.0);   // row2*col2

        std::cout << (pass ? "PASS" : "FAIL") << std::endl;
    }
    return 0;
}