import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.optimize import minimize

import Utils as U

# Sources per chunk: set CHUNK to fix it; by default each chunk of basis
# values takes about CHUNK_BYTES, whatever Lmax is.
CHUNK = None
CHUNK_BYTES = 64e6


def _chunk(data) -> int:
    return CHUNK or max(1000, int(CHUNK_BYTES // (16 * len(data.lmQ_ordered))))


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

    step = _chunk(data)
    for start in range(0, data.N_obj, step):
        s = slice(start, start + step)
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
    step = _chunk(data)
    for start in range(0, data.N_obj, step):
        s = slice(start, start + step)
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


def _fit_beta_gamma(R2: np.ndarray, beta: float, gamma: float) -> tuple:
    """
    beta and gamma that maximise log L for fixed residuals R2, by a bounded
    quasi-Newton search in (log beta, log gamma) from the given values.
    Each step costs one pass over R2, with no basis functions involved.
    """
    def minus_log_L(x):
        b, g = np.exp(x)
        log_L, w = _goodandbad_weights(R2, b, g)
        grad = [((1. - w) - w * b / (1. - b)).sum(),       # d log L / d log beta
                ((1. - w) * (R2 / g**2 - 2.)).sum()]       # d log L / d log gamma
        return -log_L.sum(), -np.array(grad)

    result = minimize(
        minus_log_L, np.log([beta, gamma]), jac=True, method="L-BFGS-B",
        bounds=[np.log(BETA_RANGE), np.log(GAMMA_RANGE)],
        options=dict(ftol=1e-15, gtol=1e-9 * len(R2)),
    )
    return tuple(np.exp(result.x))


def fit_goodandbad(data, max_iter: int = 200, tol: float = 1e-5) -> tuple:
    """
    Maximum of the good-and-bad likelihood.

    A fraction beta of the sources has errors larger by a factor gamma.
    Each iteration:
        1. beta, gamma: the maximum of log L for the current a
           (cheap: only the residuals R_i^2 enter)
        2. a: least squares with weights s_i = w_i + (1 - w_i) / gamma^2,
           w_i = P(source i is good | R_i)   (an expectation-maximisation step)
    log L never decreases. beta and gamma stay in BETA_RANGE and GAMMA_RANGE.
    It stops when a changes by less than tol times its error in one iteration.

    The covariance of a is the inverse of -d^2 log L / da^2 at the maximum,
    with beta and gamma held there:
        H = sum_i s_i Y_i^T W_i Y_i - sum_i v_i g_i g_i^T,
        g_i = Y_i^T W_i r_i,   v_i = w_i (1 - w_i) (1 - 1/gamma^2)^2.

    Returns mean, covariance, beta, gamma, and w for every source.
    """
    U.logger("Direct fit: good-and-bad likelihood")

    a, cov = _solve(*normal_equations(data))     # start from the quadratic fit
    sigma = np.sqrt(np.diag(cov))
    beta, gamma = 0.05, 3.

    for iteration in range(1, max_iter + 1):
        R2 = residual_R2(data, a)
        beta, gamma = _fit_beta_gamma(R2, beta, gamma)
        _, w = _goodandbad_weights(R2, beta, gamma)

        a_new, _ = _solve(*normal_equations(data, w + (1. - w) / gamma**2))
        change = np.abs(a_new - a).max() / sigma.min()
        a = a_new
        if change < tol:
            break
    else:
        U.logger(f"Did not converge in {max_iter} iterations")

    R2 = residual_R2(data, a)
    beta, gamma = _fit_beta_gamma(R2, beta, gamma)
    log_L, w = _goodandbad_weights(R2, beta, gamma)

    # Curvature at the maximum (R2, log_L and w are already at a, beta, gamma)
    s = w + (1. - w) / gamma**2
    v = w * (1. - w) * (1. - 1. / gamma**2)**2

    H, _ = normal_equations(data, s)
    step = _chunk(data)
    for start in range(0, data.N_obj, step):
        sl = slice(start, start + step)
        Y = _basis_chunk(data, sl)
        r = data.proper_motions[sl] - np.einsum("k,kni->ni", a, Y)
        g = np.einsum(
            "kni,nij,nj->nk",
            Y, data.inv_proper_motion_error_matrix[sl], r,
        )
        H -= (g * v[sl, None]).T @ g
    _, cov = _solve(H, np.zeros(len(a)))

    U.logger(
        f"{data.N_obj} sources, {iteration} iterations, log L = {log_L.sum():.6f}"
    )
    U.logger(
        f"beta = {beta:.4g} (about {round(beta * data.N_obj)} bad sources), gamma = {gamma:.4g}"
    )
    if gamma < 1.5:
        U.logger("gamma < 1.5: the two error classes are close, so beta and gamma "
                 "describe a broad excess of scatter rather than distinct outliers")

    return a, cov, beta, gamma, w
