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


def normal_equations(data, weights: np.ndarray = None) -> tuple:
    """
    F = sum_i s_i Y_i^T W_i Y_i and b = sum_i s_i Y_i^T W_i mu_i,
    with per-source weights s_i (default 1).
    """
    K = len(data.lmQ_ordered)
    F = np.zeros((K, K))
    b = np.zeros(K)

    for start in range(0, data.N_obj, CHUNK):
        s = slice(start, start + CHUNK)
        Y = _basis_chunk(data, s)
        W = data.inv_proper_motion_error_matrix[s]
        if weights is not None:
            W = W * weights[s, None, None]
        WY = np.einsum("nij,knj->kni", W, Y)
        F += Y.reshape(K, -1) @ WY.reshape(K, -1).T
        b += WY.reshape(K, -1) @ data.proper_motions[s].reshape(-1)

    return F, b


def residual_R2(data, a: np.ndarray) -> np.ndarray:
    """
    R_i^2 = r_i^T W_i r_i for every source, with r_i = mu_i - Y_i a.
    """
    R2 = np.empty(data.N_obj)
    for start in range(0, data.N_obj, CHUNK):
        s = slice(start, start + CHUNK)
        r = (
            data.proper_motions[s] 
            - np.einsum("k,kni->ni", a, _basis_chunk(data, s))
        )
        R2[s] = np.einsum(
            "ni,nij,nj->n",
            r,
            data.inv_proper_motion_error_matrix[s],
            r,
        )
    return R2


def chi2(data, a: np.ndarray) -> float:
    """
    sum_i R_i^2.
    """
    return residual_R2(data, a).sum()


def _solve(F: np.ndarray, b: np.ndarray) -> tuple:
    """
    F^-1 b and F^-1, by Cholesky.
    """
    try:
        factor = cho_factor(F)
    except LinAlgError:
        sys.exit(
            "The normal matrix F is not positive definite: the sources "
            "do not constrain every coefficient"
        )
    return cho_solve(factor, b), cho_solve(factor, np.eye(len(b)))


def fit_quadratic(data) -> tuple:
    """
    Exact posterior of the a_lmQ for the quadratic likelihood and a flat prior.
    Returns its mean and covariance, in the data's current basis.
    """
    U.logger("Direct fit: quadratic likelihood, flat prior")

    mean, cov = _solve(*normal_equations(data))

    dof = 2 * data.N_obj - len(mean)
    U.logger(
        f"{data.N_obj} sources, chi^2 / dof = {chi2(data, mean) / dof:.4f}"
    )

    return mean, cov


# Ranges of beta and gamma, as in the priors of the nested-sampling run
BETA_RANGE = (1e-6, 0.5)
GAMMA_RANGE = (1., 1000.)


def _goodandbad_weights(R2, beta, gamma) -> tuple:
    """
    log L of each source, and w_i = P(source i is good | R_i).
    """
    log_good = np.log1p(-beta) - 0.5 * R2
    log_bad = np.log(beta) - 2. * np.log(gamma) - 0.5 * R2 / gamma**2
    log_L = np.logaddexp(log_good, log_bad)
    return log_L, np.exp(log_good - log_L)


def fit_goodandbad(data, max_iter: int = 1000, tol: float = 1e-5) -> tuple:
    """
    Maximum of the good-and-bad likelihood, by expectation-maximisation (EM).

    A fraction beta of the sources has errors larger by a factor gamma.
    Each iteration:
        E: w_i = P(source i is good | R_i), for the current a, beta, gamma
        M: a     = least squares with weights s_i = w_i + (1 - w_i) / gamma^2
           beta  = mean of (1 - w_i)
           gamma^2 = sum (1 - w_i) R_i^2 / (2 sum (1 - w_i))   (2D residuals)
    log L never decreases. beta and gamma stay in BETA_RANGE and GAMMA_RANGE.
    It stops when a changes by less than tol times its error in one iteration.
    (With no bad data gamma goes towards 1, where beta and gamma are not
    defined and drift slowly, so they are not used to decide.)

    The covariance of a is the inverse of -d^2 log L / da^2 at the maximum,
    with beta and gamma held there:
        H = sum_i s_i Y_i^T W_i Y_i - sum_i v_i g_i g_i^T,
        g_i = Y_i^T W_i r_i,   v_i = w_i (1 - w_i) (1 - 1/gamma^2)^2.

    Returns mean, covariance, beta, gamma, and w for every source.
    """
    U.logger("Direct fit: good-and-bad likelihood, expectation-maximisation")

    a, cov = _solve(*normal_equations(data))
    sigma = np.sqrt(np.diag(cov))
    beta, gamma = 0.05, 3.

    _, w = _goodandbad_weights(residual_R2(data, a), beta, gamma)

    for iteration in range(1, max_iter + 1):
        a_new, _ = _solve(*normal_equations(data, w + (1. - w) / gamma**2))
        R2 = residual_R2(data, a_new)
        n_bad = (1. - w).sum()
        beta = np.clip(n_bad / data.N_obj, *BETA_RANGE)
        if n_bad > 0:
            gamma = np.clip(np.sqrt((1. - w) @ R2 / (2. * n_bad)), *GAMMA_RANGE)

        log_L, w = _goodandbad_weights(R2, beta, gamma)
        change = np.abs(a_new - a).max() / sigma.min()
        a = a_new
        if change < tol:
            break
    else:
        U.logger(f"EM did not converge in {max_iter} iterations")

    # Curvature at the maximum (R2, log_L and w are already at a, beta, gamma)
    s = w + (1. - w) / gamma**2
    v = w * (1. - w) * (1. - 1. / gamma**2)**2

    H, _ = normal_equations(data, s)
    for start in range(0, data.N_obj, CHUNK):
        sl = slice(start, start + CHUNK)
        Y = _basis_chunk(data, sl)
        r = data.proper_motions[sl] - np.einsum("k,kni->ni", a, Y)
        g = np.einsum(
            "kni,nij,nj->nk",
            Y, data.inv_proper_motion_error_matrix[sl], r,
        )
        H -= (g * v[sl, None]).T @ g
    _, cov = _solve(H, np.zeros(len(a)))

    U.logger(
        f"{data.N_obj} sources, {iteration} EM iterations, log L = {log_L.sum():.6f}"
    )
    U.logger(
        f"beta = {beta:.4g} (about {round(beta * data.N_obj)} bad sources), gamma = {gamma:.4g}"
    )
    if gamma < 1.5:
        U.logger(
            "gamma is close to 1:" \
            "little evidence of bad data; beta and gamma are poorly defined"
        )

    return a, cov, beta, gamma, w
