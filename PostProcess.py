import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

from scipy.special import binom
from scipy.integrate import trapezoid, cumulative_trapezoid
from mpmath import hyp3f2

import Utils as U

def flatten(t: list) -> list:
    return [item for sublist in t for item in sublist]

def C_l_GR_series(l: int) -> float:
    """
    GR power per VSH mode (E and B equal): 4*pi times eq. (C2) of
    arXiv:1911.10356 (https://arxiv.org/abs/1911.10356), in closed form,
        C_l = 64 pi^2 / [(l-1) l^2 (l+1)^2 (l+2)].
    GR has no dipole: C_1 = 0.
    
    Inputs:
        l: the mode number \ell
        
    Returns:
        C_l, the correlation coefficient
    """
    assert l >= 1
    
    C_l = (4 * np.pi**2 * 2**(l+1) / (3*l*(l+1)) *
           np.sum(
               [
                   binom(l, k) * binom((l+k-1)/2, l) *
                   (
                       (-1)**l * (2*k-1) +
                       13 + 4*k -
                       12 * (k+2) * hyp3f2(1,1,-k-1,2,2,2)
                   ) /
                   ((k+2)*(k+1))
                   for k in range(0, l+1)
               ]
           )
          )
    
    return np.float64(C_l)

def C_l_GR(l: int) -> float:
    """
    GR power per VSH mode (E and B equal): 4*pi times eq. (C2) of
    arXiv:1911.10356 (https://arxiv.org/abs/1911.10356), in closed form,
        C_l = 64 pi^2 / [(l-1) l^2 (l+1)^2 (l+2)].
    GR has no dipole: C_1 = 0.
    
    Inputs:
        l: the mode number \ell
        
    Returns:
        C_l, the correlation coefficient
    """
    assert l >= 1

    if l == 1:
        return 0.
    else:
        return 64 * np.pi**2 / ((l - 1) * l**2 * (l + 1)**2 * (l + 2))
    

def C_l_S_E(l: int) -> float:
    """
    """
    assert l >= 1
    
    if l == 1:
        return 8 * np.pi**2 / 9
    else:
        return 0

def C_l(
    l: int,
    P: str,
    Q: str,
) -> float:
    assert l >= 1, sys.exit("The spectral index l must be >= 1.")
    assert P in ["GR", "S"], sys.exit(f"Polarization {P} is not implemented.")
    assert Q in ['E', 'B'], sys.exit(f"{Q} must be one of ['E', 'B'].")
    
    if P == "GR":
        if Q == 'E':
            return C_l_GR(l)
        elif Q == 'B':
            return C_l_GR(l)
    elif P == "S":
        if Q == 'E':
            return C_l_S_E(l)
        elif Q == 'B':
            return 0

def compute_A_posterior(
    pol: str,
    Lmax: int,
    almQ: np.array,
) -> np.array:
    N = 2 * Lmax * (Lmax + 2)

    C_E = flatten([[C_l(l, pol, "E")] * (2*l+1) for l in range(1, Lmax+1)])
    C_B = flatten([[C_l(l, pol, "B")] * (2*l+1) for l in range(1, Lmax+1)])

    C = flatten([[C_E[i], C_B[i]] for i in range(0, Lmax*(Lmax+2))])

    diag_of_M = [0 if C[i] == 0 else 1/C[i] for i in range(0, len(C))]
    M = np.diag(diag_of_M)

    Q = np.einsum('...i,ij,...j->...', almQ, M, almQ)

    A_prior = np.linspace(0., np.sqrt(Q.max()), num=1000)
    A_prior = np.delete(A_prior, 0)

    P_A_given_D = np.array([np.sum(np.exp(- N*np.log(A) - Q/(2.*(A**2.)))) for A in A_prior])
    P_A_given_D = P_A_given_D / np.trapz(P_A_given_D, A_prior)

    return A_prior, P_A_given_D

def C_vector(
    pol: str,
    Lmax: int,
):
    """
    C_l for every coefficient, order (l, m, Q), Q = {E, B} (= lmQ_ordered).
    """
    return np.array([
        C_l(l, pol, Q) 
        for l in range(1, Lmax + 1)
        for m in range(-l, l+1) for Q in ['E', 'B']
    ])

def analytic_A_posterior(
    pol,
    Lmax,
    mean,
    cov,
    num=4000,
):
    """
    P(A|D) for a Gaussian posterior a ~ N(mean, cov) (with uniform prior on a).
    P(A|D) ~ N(mean; 0, A^2 C + cov), over the modes with C != 0.
    Modes with C = 0 (GR dipole, scalar B, scalar l >= 2) are marginalised out.
    """
    C = C_vector(pol, Lmax)

    use = C != 0
    m, S, Cu = mean[use], cov[np.ix_(use, use)], C[use]

    A_scale = np.sqrt(np.mean((m**2 + np.diag(S)) / Cu))
    A_grid = np.linspace(0., 20. * A_scale, num=num)

    log_P = np.empty(num)

    for i, A in enumerate(A_grid):
        L = np.linalg.cholesky(A**2 * np.diag(Cu) + S)
        z = np.linalg.solve(L, m)
        log_P[i] = -0.5 * z @ z - np.log(np.diag(L)).sum()

    P = np.exp(log_P - log_P.max())

    return A_grid, P / trapezoid(P, A_grid)

def upper_limit(
    A,
    P,
    limit=95,
):
    """
    Upper limit on A from the gridded posterior.
    """
    cdf = cumulative_trapezoid(P, A, initial=0.)

    return float(np.interp(limit / 100., cdf / cdf[-1], A))

def post_process_results(
    posterior_file: str,
    Lmax: int,
    outdir: str = None,
    limit: float = 95,
) -> None:
    """
    Compute upper limits on the GR and scalar amplitudes from a_lmQ samples.

    INPUTS
    ------
    posterior_file: str
        text file with one sample per row, columns in lmQ order
        (almQ_samples.dat from main.py); extra columns at the end are ignored
    Lmax: int
        maximum l to use; a smaller Lmax than the run uses the first columns only
    outdir: str
        folder for the figures; default: the folder of posterior_file
    limit: float
        credible level, in percent
    """
    if outdir is None:
        outdir = os.path.dirname(os.path.abspath(posterior_file))

    N_cols = 2 * Lmax * (Lmax + 2)

    samples = np.loadtxt(posterior_file, ndmin=2)
    if samples.shape[1] < N_cols:
        sys.exit(f"{posterior_file} has {samples.shape[1]} columns; Lmax = {Lmax} needs {N_cols}.")
    samples = samples[:, :N_cols]

    mean = samples.mean(axis=0)
    cov = np.cov(samples, rowvar=False)

    for pol in (["GR"] if Lmax >= 2 else []) + ["S"]:
        A, P = analytic_A_posterior(pol, Lmax, mean, cov)
        A_lim = upper_limit(A, P, limit)
        print(f"{pol}: A < {A_lim:.4g} ({limit:g}%)")

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(A, P)
        ax.axvline(A_lim, ls="--")
        ax.set_xlabel("A")
        ax.set_ylabel("P(A|D)")
        ax.set_title(f"{pol} amplitude of the SGWB")
        fig.savefig(os.path.join(outdir, f"{pol}_result.png"), dpi=400)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upper limits on the SGWB amplitude from a_lmQ samples.")
    parser.add_argument("posterior_file", type=str,
                        help="path to the samples file (almQ_samples.dat)")
    parser.add_argument("Lmax", type=int, help="maximum value of L")
    parser.add_argument("outdir", type=str, nargs="?", default=None,
                        help="folder for the figures (default: the folder of posterior_file)")
    parser.add_argument("--limit", type=float, default=95,
                        help="credible level in percent (default: 95)")
    args = parser.parse_args()

    post_process_results(args.posterior_file, args.Lmax, args.outdir, args.limit)
