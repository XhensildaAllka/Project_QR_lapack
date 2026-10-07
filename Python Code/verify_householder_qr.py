"""
Verify a C++ Householder QR (Y, T, R compact-WY output) against
Python built-ins (numpy / scipy).

HOW TO USE:
  1. Run your C++ test, copy the printed Y, T, R matrices.
  2. Paste them into the Y / T / R arrays below (and the matching A).
  3. Run: python3 verify_householder_qr.py
"""

import numpy as np
from scipy.linalg import lapack


def reconstruct_Q(Y, T):
    """Q = I - Y @ T @ Y^T  (compact WY representation)."""
    m = Y.shape[0]
    return np.eye(m) - Y @ T @ Y.T


def check_high_level(A, Y, T, R, tol=1e-4):
    m, n = A.shape
    b = min(m, n)

    Q_mine = reconstruct_Q(Y, T)

    # Pad R out to m x n so Q @ R_full is comparable to A
    R_full = np.zeros((m, n))
    R_full[:b, :] = R

    err_reconstruct = np.linalg.norm(Q_mine @ R_full - A) / max(np.linalg.norm(A), 1e-30)
    err_orthogonal = np.linalg.norm(Q_mine.T @ Q_mine - np.eye(m))

    print("=== High-level check (Y, T, R reconstruction) ===")
    print(f"||Q R - A|| / ||A||  = {err_reconstruct:.3e}  {'OK' if err_reconstruct < tol else 'FAIL'}")
    print(f"||Q^T Q - I||        = {err_orthogonal:.3e}  {'OK' if err_orthogonal < tol else 'FAIL'}")
    print()


def check_low_level(A, Y, R, tol=1e-4):
    """Compare Y and R directly against LAPACK's dgeqrf (same compact representation)."""
    qr_lapack, tau_lapack, work, info = lapack.dgeqrf(A)
    b = min(A.shape)

    Y_lapack = np.tril(qr_lapack[:, :b], -1)
    np.fill_diagonal(Y_lapack, 1.0)
    R_lapack = np.triu(qr_lapack[:b, :])

    err_Y = np.linalg.norm(Y[:, :b] - Y_lapack)
    err_R = np.linalg.norm(R - R_lapack[:b, :R.shape[1]])

    print("=== Low-level check vs LAPACK dgeqrf (Y, R, tau) ===")
    print(f"||Y_mine - Y_lapack|| = {err_Y:.3e}  {'OK' if err_Y < tol else 'FAIL'}")
    print(f"||R_mine - R_lapack|| = {err_R:.3e}  {'OK' if err_R < tol else 'FAIL'}")
    print(f"LAPACK tau (reference): {tau_lapack}")
    print()


if __name__ == "__main__":
    # ---- EDIT: same matrix you gave the C++ program ----
    A = np.array([
        [1.0, 2.0],
        [3.0, 4.0],
        [5.0, 6.0],
    ])

    # ---- EDIT: paste your C++ program's printed Y, T, R here ----
    Y = np.array([
        [1.0,      0.0     ],
        [0.433772, 1.0     ],
        [0.722953, 0.892624],
    ])
    T = np.array([
        [1.16903085, -1.40417779],
        [0.0,          1.113104 ],
    ])
    R = np.array([
        [-5.91608, -7.43736],
        [ 0.0,       0.828079],
    ])

    check_high_level(A, Y, T, R)
    check_low_level(A, Y, R)