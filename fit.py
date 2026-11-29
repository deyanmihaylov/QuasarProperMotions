import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError

import Utils as U

CHUNK = 200_000


def _basis_chunk(data, s: slice) -> np.ndarray:
    """
    Basis values of the sources in s, shape (K, n, 2), in lmQ_ordered order.
    """
    return np.stack([data.basis[lmQ][s] for lmQ in data.lmQ_ordered])


def normal_equations(data) -> tuple:
    """
    F = sum_i Y_i^T W_i Y_i and b = sum_i Y_i^T W_i mu_i.
    """
    K = len(data.lmQ_ordered)
    F = np.zeros((K, K))
    b = np.zeros(K)

    for start in range(0, data.N_obj, CHUNK):
        s = slice(start, start + CHUNK)
        Y = _basis_chunk(data, s)
        WY = np.einsum(
            "nij,knj->kni",
            data.inv_proper_motion_error_matrix[s],
            Y,
        )
        F += Y.reshape(K, -1) @ WY.reshape(K, -1).T
        b += WY.reshape(K, -1) @ data.proper_motions[s].reshape(-1)

    return F, b


def chi2(data, a: np.ndarray) -> float:
    """
    sum_i R_i^2, with R_i^2 = r_i^T W_i r_i and r_i = mu_i - Y_i a.
    """
    total = 0.
    for start in range(0, data.N_obj, CHUNK):
        s = slice(start, start + CHUNK)
        r = data.proper_motions[s] - np.einsum("k,kni->ni", a, _basis_chunk(data, s))
        total += np.einsum("ni,nij,nj->", r, data.inv_proper_motion_error_matrix[s], r)
    return total


def fit_quadratic(data) -> tuple:
    """
    Exact posterior of the a_lmQ for the quadratic likelihood and a flat prior.
    Returns its mean and covariance, in the data's current basis.
    """
    U.logger("Direct fit: quadratic likelihood, flat prior")

    F, b = normal_equations(data)
    try:
        factor = cho_factor(F)
    except LinAlgError:
        sys.exit(
            "The normal matrix F is not positive definite: the sources "
            "do not constrain every coefficient."
        )
    mean = cho_solve(factor, b)
    cov = cho_solve(factor, np.eye(len(b)))

    dof = 2 * data.N_obj - len(b)
    U.logger(f"{data.N_obj} sources, chi^2 / dof = {chi2(data, mean) / dof:.4f}")

    return mean, cov
