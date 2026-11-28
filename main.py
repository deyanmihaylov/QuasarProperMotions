#!/usr/bin/env python
import argparse
# import cpnest
import bilby

import Config as C
import Utils as U
import AstrometricData as AD
import sampler
import PostProcess as PP
import Plotting as P

# will be made obsolete
import os
import numpy as np

def main():
    parser = argparse.ArgumentParser(
        description = "Quasar proper motions code",
    )

    parser.add_argument(
        "parameter_file",
        metavar = "Parameter file",
        type = str,
        help = ".par file",
    )
    args = parser.parse_args()
    params = C.set_params(args.parameter_file)
    C.prepare_output_dir(params["General"]["output_dir"])
    C.record_config_params(params)
    
    data = AD.AstrometricDataframe()
    
    AD.load_astrometric_data(
        data,
        params = params["Data"],
    )

    bilby.core.utils.setup_logger(
        outdir=params['General']['output_dir'],
        label="bilby_output",
    )

    # names_ordered = [
    #     data.almQ_names[lmQ] for lmQ in data.lmQ_ordered
    # ]
    coeff_names = [
        data.almQ_names[lmQ] for lmQ in data.lmQ_ordered
    ]
    names_ordered = list(coeff_names)

    if params['MCMC']["logL_method"] == "goodandbad":
        names_ordered.extend(["log10_beta", "log10_gamma"])

    bound = params['MCMC']['prior_bounds']

    priors = {
        par: bilby.core.prior.Uniform(-bound, bound, par) 
        for par in names_ordered
    }

    # if params['MCMC']["logL_method"] == "goodandbad":
    #     priors["log10_beta"] = bilby.core.prior.Uniform(
    #         -1.78, -1.20, "log10_beta",
    #     )
    #     priors["log10_gamma"] = bilby.core.prior.Uniform(
    #         -0.08, 0.52, "log10_gamma",
    #     )

    if params['MCMC']["logL_method"] == "goodandbad":
        # beta: fraction of bad data, from a handful in a million to half.
        # gamma: error inflation of the bad data; >= 1 by definition (below 1
        # logL_goodandbad clips it, which would make the prior a flat plateau).
        priors["log10_beta"] = bilby.core.prior.Uniform(
            -6., np.log10(0.5), "log10_beta",
        )
        priors["log10_gamma"] = bilby.core.prior.Uniform(
            0., 3., "log10_gamma",
        )

    likelihood = sampler.QuasarProperMotionLikelihood(
        data,
        params = params['MCMC'],
    )

    # result = bilby.run_sampler(
    #     outdir=params['General']['output_dir'],
    #     label="bilby_output",
    #     resume=False,
    #     plot=True,
    #     likelihood=likelihood,
    #     priors=priors,
    #     sampler="nessai",
    #     # injection_parameters={'x': 0.0, 'y': 0.0},
    #     analytic_priors=False,
    #     seed=1234,
    #     nlive=1024,
    # )

    result = bilby.run_sampler(
        outdir=params['General']['output_dir'],
        label="bilby_output",
        resume=False,
        plot=True,
        likelihood=likelihood,
        priors=priors,
        sampler="nessai",
        analytic_priors=False,
        seed=1234,
        nlive=params['MCMC']['nlive'],
        npool=params['MCMC']['nthreads'],
    )

    outdir = params['General']['output_dir']
    samples = result.posterior[coeff_names].values

    if params['MCMC']["logL_method"] == "goodandbad":
        np.savetxt(
            os.path.join(outdir, "goodandbad_samples.dat"),
            result.posterior[["log10_beta", "log10_gamma"]].values,
            header="log10_beta log10_gamma",
        )

    # In orthogonal basis, change_basis used Y' = Y U^-1 (U upper Cholesky
    # factor of the overlap matrix), so the VSH coefficients are a = U^-1 c
    if data.which_basis == "orthogonal":
        Uinv = np.linalg.inv(data.overlap_matrix_Cholesky)
        samples = samples @ Uinv.T

    np.savetxt(
        os.path.join(outdir, "almQ_samples.dat"),
        samples,
        header=" ".join(coeff_names),
    )

    pp = params['Post_processing']
    if pp['pol'] == "GR" and data.Lmax < 2:
        U.logger("Lmax < 2: no GR amplitude limit")
    else:
        mean = samples.mean(axis=0)
        cov = np.cov(samples, rowvar=False)
        A, P = PP.analytic_A_posterior(pp['pol'], data.Lmax, mean, cov)
        A_lim = PP.upper_limit(A, P, pp['limit'])
        U.logger(f"{pp['pol']}: A < {A_lim:.4g} ({pp['limit']}%)")
        with open(os.path.join(outdir, "A_limit.txt"), "w") as f:
            f.write(f"pol = {pp['pol']}\nlimit = {pp['limit']}\nA_limit = {A_lim}\n")

    # nested_samples = nest.get_nested_samples(filename=None)
    # np.savetxt(
    #     os.path.join(params['General']['output_dir'], 'nested_samples.dat'),
    #     nested_samples.ravel(),
    #     header=' '.join(nested_samples.dtype.names),
    #     newline='\n',
    #     delimiter=' ',
    # )

    # posterior_samples = nest.get_posterior_samples(filename=None)
    # np.savetxt(
    #     os.path.join(params['General']['output_dir'], 'posterior_samples.dat'),
    #     posterior_samples.ravel(),
    #     header=' '.join(posterior_samples.dtype.names),
    #     newline='\n',
    #     delimiter=' ',
    # )

    # nest.plot()

    # PP.post_process_results(
    #     posterior_file = os.path.join(params['General']['output_dir'], 'posterior_samples.dat'),
    #     Lmax = params['Data']['Lmax'],
    #     outdir = params['General']['output_dir'],
    # )

    # U.export_data(
    #     data,
    #     A_limit,
    #     output = params['General']['output_dir']
    # )

    # if params['General']['plotting'] == True:
    #     P.plot(
    #         data,
    #         output = params['General']['output_dir']
    #     )


if __name__ == '__main__':
    main()
