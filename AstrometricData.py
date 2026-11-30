import numpy as np
import sys
import itertools
from scipy.stats import truncnorm
from scipy.linalg import cholesky
import pandas as pd
import os

import CoordinateTransformations as CT
import vsh
import Utils as U
import model


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# Columns of a Gaia catalogue
GAIA_COLUMNS = [
    'ra', 'dec',
    'pmra', 'pmdec',
    'pmra_error', 'pmdec_error', 'pmra_pmdec_corr',
]

# Byte layout from the header of data/Truebenbach_Darling_table6.dat
# (VizieR J/ApJS/233/3), as 0-based [start, end) ranges
TD_COLSPECS = [
    (0, 8), (9, 11), (12, 14), (15, 24), (25, 31),
    (32, 33), (33, 35), (36, 38), (39, 48), (49, 55),
    (56, 64), (65, 72), (73, 77), (78, 83),
    (84, 91), (92, 99), (100, 104), (105, 110),
    (111, 115), (116, 123), (124, 125), (126, 130), (131, 132), (133, 138),
]

TD_COLUMNS = [
    'Name', 'RAh', 'RAm', 'RAs', 'e_RAs',
    'DE-', 'DEd', 'DEm', 'DEs', 'e_DEs',
    'pmRA', 'e_pmRA', 'o_pmRA', 'chi2a',
    'pmDE', 'e_pmDE', 'o_pmDE', 'chi2d',
    'Length', 'MJD', 'Flag', 'z', 'f_z', 'r_z',
]

# The Truebenbach & Darling table is in µas/yr; the pipeline works in mas/yr
UAS_TO_MAS = 1e-3


class AstrometricDataframe:
    def __init__(self):
        """
	    Initialise Class
        """
        self.N_obj = 0
        self.Lmax = None

        self.positions = np.array([])
        self.positions_Cartesian = np.array([])

        self.proper_motions = np.array([])

        self.inv_proper_motion_error_matrix = np.array([])

        self.almQ_names = dict()
        self.YlmQ_names = dict()

        self.basis = dict()
        self.which_basis = None

        self.overlap_matrix = np.array([])
        self.overlap_matrix_Cholesky = np.array([])

    def generate_names(self) -> None:
        U.logger("Generating names")
        self.almQ_names = {
            (l, m, Q): f"a^{Q}_{l},{m}"
            for l in range(1, self.Lmax+1)
            for m in range(-l, l+1) for Q in ['E', 'B']
        }

        self.YlmQ_names = {
            (l, m, Q): f"Y^{Q}_{l},{m}"
            for l in range(1, self.Lmax+1)
            for m in range(-l, l+1) for Q in ['E', 'B']
        }

        self.lmQ_ordered = [
            (l, m, Q)
            for l in range(1, self.Lmax+1)
            for m in range(-l, l+1) for Q in ['E', 'B']
        ]

    def generate_positions(
        self,
        random_seed: int,
        method_polar: str,
        method_azimuthal: str,
        bunch_size_polar: float,
        bunch_size_azimuthal: float,
    ) -> None:
        """
        Generate random positions

        INPUTS
        ------
        method: string
            switches between a uniform distribution
            and a bunched (biased) distribution

        bunch_size_polar: float
            controls the distribution in the polar direction;
            0. activates the uniform regime,
            while a small number (e.g. 0.1) is severely non-uniform

        bunch_size_azimuthal: float
            controls the distribution in the azimuthal direction;
            0. activates the uniform regime,
            while a small number (e.g. 0.1) is severely non-uniform

        seed: int
            random seed
        """
        U.logger("Generating QSO positions")

        if random_seed is not None and random_seed > 0:
            U.logger(f"Using random seed {random_seed}")
            np.random.seed(random_seed)

        if (
            method_polar == "uniform"
            or (method_polar == "bunched" and bunch_size_polar == 0)
        ):
            U.logger("Using method \"uniform\" for the declination")
            dec = (
                0.5 * np.pi
                - np.arccos(np.random.uniform(-1, 1, size=self.N_obj))
            )
        elif method_polar == "bunched" and bunch_size_polar > 0:
            U.logger("Using method \"bunched\" for the declination")
            dec = (
                0.5 * np.pi
                - np.arccos(truncnorm.rvs(
                    -1/bunch_size_polar,
                    1/bunch_size_polar,
                    scale=bunch_size_polar,
                    size=self.N_obj)
                )
            )

        if (
            method_azimuthal == "uniform"
            or (method_azimuthal == "bunched" and bunch_size_azimuthal == 0)
        ):
            U.logger("Using method \"uniform\" for the right ascension")
            ra = 2 * np.pi * np.random.uniform(0, 1, size=self.N_obj)
        elif method_azimuthal == "bunched" and bunch_size_azimuthal > 0:
            U.logger("Using method \"bunched\" for the right ascension")
            ra = (
                2 * np.pi * (truncnorm.rvs(
                    -0.5/bunch_size_azimuthal,
                    0.5/bunch_size_azimuthal,
                    scale=bunch_size_azimuthal,
                    size=self.N_obj
                )
                + 0.5)
            )

        self.positions = np.array(list(zip(ra, dec)))

    def load_Gaia_positions(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the positions from Gaia file
        """

        U.logger("Loading Gaia QSO positions")

        self.positions = dataset[['ra', 'dec']].values
        self.positions = U.deg_to_rad(self.positions)

    def load_TD_positions(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the positions from Truebenbach-Darling file
        """

        U.logger("Loading Truebenbach & Darling QSO positions")

        hours = 360. / 24.
        mins = hours / 60.
        secs = mins / 60.

        deg = 1.
        arcmin = deg / 60.
        arcsec = arcmin / 60.

        RAh = dataset['RAh'].values
        RAm = dataset['RAm'].values
        RAs = dataset['RAs'].values

        DEd = dataset['DEd'].values
        DEm = dataset['DEm'].values
        DEs = dataset['DEs'].values

        sign = np.where(dataset['DE-'] == '-', -1., 1.)

        ra = RAh*hours + RAm*mins + RAs*secs
        dec = sign * (DEd*deg + DEm*arcmin + DEs*arcsec)

        self.positions = np.transpose([ra, dec])
        self.positions = U.deg_to_rad(self.positions)

    def generate_proper_motions(
        self,
        injection: dict,
        random_seed: int,
    ) -> None:
        U.logger("Generating QSO proper motions")

        if random_seed is not None and random_seed > 0:
            U.logger(f"Using random seed {random_seed}")
            np.random.seed(random_seed)

        if len(injection) == 0:
            U.logger("Injecting no proper motions")
            self.proper_motions = np.zeros((self.N_obj, 2))
        else:
            U.logger("Injecting multipoles with amplitudes:")

            almQ = {}

            for l in range(1, self.Lmax+1):
                for m in range(-l, l+1):
                    for Q in ['E', 'B']:
                        key = f"{l},{m},{Q}"

                        if key in injection.keys():
                            almQ[(l, m, Q)] = injection[key]
                            U.logger(f"{key}: {injection[key]}")
                        else:
                            almQ[(l, m, Q)] = 0

            self.proper_motions = model.generate_model(almQ, self.basis)
    
    def load_Gaia_proper_motions(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the proper motions from Gaia file
        """

        U.logger("Loading Gaia QSO proper motions")
        
        self.proper_motions = dataset[['pmra', 'pmdec']].to_numpy(
            dtype=float, copy=True,
        )
        self.proper_motions[:, 0] = np.true_divide(
            self.proper_motions[:, 0], np.cos(self.positions[:, 1])
        )

    def load_TD_proper_motions(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the proper motions from Truebenbach-Darling file
        """

        U.logger("Loading Truebenbach & Darling QSO proper motions")

        self.proper_motions = UAS_TO_MAS * dataset[['pmRA', 'pmDE']].to_numpy(
            dtype=float, copy=True,
        )

        self.proper_motions[:, 0] = np.true_divide(
            self.proper_motions[:, 0], np.cos(self.positions[:, 1]),
        )

    def generate_proper_motion_errors(
        self,
        method: str,
        std: float,
        corr: float,
    ) -> None:
        U.logger("Generating QSO proper motion errors")

        if method == "flat":
            U.logger("Using method \"flat\"")
            # std is the on-sky error on mu_alpha* and mu_delta; the RA
            # coordinate rate needs 1/cos(dec)
            proper_motion_errors = std * np.ones(self.proper_motions.shape)
            proper_motion_errors[:, 0] = (
                proper_motion_errors[:, 0] / np.cos(self.positions[:, 1])
            )
        elif method == "adaptive":
            U.logger("Using method \"adaptive\"")
            # a fraction std of each motion; the motions are already
            # coordinate rates, so no further 1/cos(dec)
            proper_motion_errors = std * np.abs(self.proper_motions)

        proper_motion_errors_corr = corr * np.ones(self.N_obj)

        covariance = U.covariant_matrix(
            proper_motion_errors,
            proper_motion_errors_corr
        )

        self.inv_proper_motion_error_matrix = np.linalg.inv(covariance)

    def load_Gaia_proper_motion_errors(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the proper motion errors from Gaia file
        """

        U.logger("Loading Gaia QSO proper motion errors")

        proper_motions_errors = dataset[['pmra_error', 'pmdec_error']].to_numpy(
            dtype=float, copy=True,
        )
        proper_motions_errors[:,0] = np.true_divide(
            proper_motions_errors[:,0],
            np.cos(self.positions[:,1])
        )

        proper_motions_err_corr = dataset[['pmra_pmdec_corr']].values

        covariance = U.covariant_matrix(
            proper_motions_errors,
            proper_motions_err_corr
        )

        self.inv_proper_motion_error_matrix = np.linalg.inv(covariance)

    def load_TD_proper_motion_errors(
        self,
        dataset: pd.DataFrame,
    ) -> None:
        """
        Load the proper motion errors from Truebenbach-Darling file
        TO DO: Use chi2 statistics for correlation
        """
        
        U.logger("Loading Truebenbach & Darling QSO proper motion errors")

        proper_motions_errors = UAS_TO_MAS * dataset[['e_pmRA', 'e_pmDE']].to_numpy(
            dtype=float, copy=True,
        )

        proper_motions_errors[:,0] = np.true_divide(
            proper_motions_errors[:,0],
            np.cos(self.positions[:,1])
        )

        proper_motions_err_corr = np.zeros(self.N_obj)

        covariance = U.covariant_matrix(
            proper_motions_errors,
            proper_motions_err_corr
        )

        self.inv_proper_motion_error_matrix = np.linalg.inv(covariance)

    def add_proper_motion_noise(
        self,
        scale: float,
        random_seed: int,
    ) -> None:
        """
        Add Gaussian noise drawn from each source's error covariance (the one
        the likelihood uses), times scale: 1 = the quoted errors are right,
        > 1 = they are too small. The covariance is in coordinate rates, so
        the RA noise already carries 1/cos(dec).
        """
        U.logger("Adding proper motion noise")

        rng = np.random.default_rng(random_seed)
        covariance = np.linalg.inv(self.inv_proper_motion_error_matrix)
        L = np.linalg.cholesky(covariance)
        z = rng.standard_normal(self.proper_motions.shape)

        self.proper_motions += scale * np.einsum("nij,nj->ni", L, z)

    # def add_proper_motion_noise(
    #     self,
    #     std: float,
    #     random_seed: int,
    # ) -> None:
    #     U.logger("Adding proper motion noise")

    #     if random_seed is not None and random_seed > 0:
    #         U.logger(f"Using random seed {random_seed}")
    #         np.random.seed(random_seed)

    #     proper_motion_noise = np.random.normal(
    #         loc = 0.,
    #         scale = std,
    #         size = self.proper_motions.shape,
    #     )
    #     proper_motion_noise[:, 0] = np.true_divide(
    #         proper_motion_noise[:, 0], np.cos(self.positions[:, 1])
    #     )
        
    #     self.proper_motions += proper_motion_noise

    # def _compute_VSHs(self, l: int, m: int, Q: str) -> np.ndarray:
    #     if Q == "E":
    #         return CT.Cartesian_to_geographic_vector(
    #             self.positions_Cartesian,
    #             vsh.real_vector_spherical_harmonic_E(
    #                 l,
    #                 m,
    #                 self.positions_Cartesian,
    #             )
    #         )
    #     elif Q == "B":
    #         return CT.Cartesian_to_geographic_vector(
    #             self.positions_Cartesian,
    #             vsh.real_vector_spherical_harmonic_B(
    #                 l,
    #                 m,
    #                 self.positions_Cartesian,
    #             )
    #         )

    def _compute_VSHs(self, l: int, m: int, Q: str) -> np.ndarray:
        if Q == 'E':
            return CT.Cartesian_to_geographic_vector(
                self.positions_Cartesian,
                vsh.real_vector_spherical_harmonic_E(
                    l,
                    m,
                    self.positions_Cartesian,
                )
            )
        elif Q == 'B':
            return CT.Cartesian_to_geographic_vector(
                self.positions_Cartesian,
                vsh.real_vector_spherical_harmonic_B(
                    l,
                    m,
                    self.positions_Cartesian,
                )
            )

    def generate_VSHs(self) -> None:
        """
        Precompute VSH functions at QSO locations
        """
        U.logger("Generating Vector Spherical Harmonics basis")

        self.basis = {
            (l, m, Q): self._compute_VSHs(l, m, Q)
            for l in range(1, self.Lmax+1)
            for m in range(-l, l+1) for Q in ['E', 'B']
        }
        
        self.which_basis = "vsh"

    def _delete_rows(self, remove_indices):
        """
        Delete the given sources from every per-source array.
        """
        self.positions = np.delete(
            self.positions,
            remove_indices,
            axis=0,
        )

        self.positions_Cartesian = np.delete(
            self.positions_Cartesian,
            remove_indices,
            axis=0,
        )

        self.proper_motions = np.delete(
            self.proper_motions,
            remove_indices,
            axis=0,
        )

        self.inv_proper_motion_error_matrix = np.delete(
            self.inv_proper_motion_error_matrix,
            remove_indices,
            axis=0,
        )

        for key in self.basis:
            self.basis[key] = np.delete(
                self.basis[key],
                remove_indices,
                axis=0,
            )

        self.N_obj -= remove_indices.shape[0]
    
    def remove_outliers(
        self,
        R_threshold: float,
    ) -> None:
        """
        Remove outliers from dataset

        Define the dimensionless proper motion for each object as
        R = proper_motions^T . inverse_error_matrix . proper_motions

        We will remove outliers with R greater than a given threshold

        INPUTS
        ------
        R_threshold: float
            remove outliers with R>R_threshold
        """

        if R_threshold is not None:
            R = np.sqrt(np.einsum(
                '...i, ...ij, ...j -> ...',
                self.proper_motions,
                self.inv_proper_motion_error_matrix,
                self.proper_motions)
            )

            remove_mask = np.asarray(R > R_threshold)
            remove_indices = remove_mask.nonzero()[0]

            self._delete_rows(remove_indices)

            # self.positions = np.delete(
            #     self.positions,
            #     remove_indices,
            #     axis=0,
            # )

            # self.positions_Cartesian = np.delete(
            #     self.positions_Cartesian,
            #     remove_indices,
            #     axis=0,
            # )

            # self.proper_motions = np.delete(
            #     self.proper_motions,
            #     remove_indices,
            #     axis=0,
            # )

            # self.inv_proper_motion_error_matrix = np.delete(
            #     self.inv_proper_motion_error_matrix,
            #     remove_indices,
            #     axis=0,
            # )

            N_removed_outliers = remove_indices.shape[0]

            if N_removed_outliers == 1:
                U.logger("Removing 1 outlier.")
            else:
                U.logger(f"Removing {N_removed_outliers} outliers.")

            assert all(len(a) == self.N_obj for a in [
                self.positions,
                self.proper_motions,
                self.inv_proper_motion_error_matrix,
                *self.basis.values(),
            ])

    def compute_overlap_matrix(
        self,
        weighted_overlaps: bool = True,
    ) -> None:
        """
        Calculate the overlap matrix (and its Cholesky decomposition) 
        between VSH basis functions

        weighted_overlaps: bool
            whether or not to use the error weighted overlap sums
        """

        U.logger("Computing the overlap matrix")

        prefactor = 4 * np.pi / self.N_obj

        overlap_matrix_size = 2 * self.Lmax * (self.Lmax+2)

        self.overlap_matrix = np.zeros(
            (overlap_matrix_size, overlap_matrix_size)
        )

        if weighted_overlaps == False:
            metric = np.zeros((self.N_obj, 2, 2))
            metric[:, 0, 0] = np.cos(self.positions[:, 1].copy())**2
            metric[:, 1, 1] = 1

        # basis_values = np.array(list(self.basis.values()))

        # for ((i, vsh_i), (j, vsh_j)) in itertools.product(
        #     enumerate(basis_values),
        #     repeat=2,
        # ):
        #     if weighted_overlaps == True:
        #         self.overlap_matrix[i,j] = prefactor * np.einsum(
        #             "...i,...ij,...j->...",
        #             vsh_i,
        #             self.inv_proper_motion_error_matrix,
        #             vsh_j
        #         ).sum()
        #     else:
        #         self.overlap_matrix[i,j] = prefactor * np.einsum(
        #             "...i,...ij,...j->...",
        #             vsh_i,
        #             metric,
        #             vsh_j
        #         ).sum()

        keys = list(self.basis.keys())

        K = len(keys)

        M = self.inv_proper_motion_error_matrix if weighted_overlaps else metric

        step = max(1000, int(64e6 // (16 * K)))

        for start in range(0, self.N_obj, step):
            s = slice(start, start + step)
            Y = np.stack([self.basis[key][s] for key in keys])
            MY = np.einsum("nij,knj->kni", M[s], Y)
            self.overlap_matrix += Y.reshape(K, -1) @ MY.reshape(K, -1).T

        self.overlap_matrix *= prefactor

        self.overlap_matrix = U.normalize_matrix(
            self.overlap_matrix,
            L=self.Lmax,
        )

    def change_basis(self) -> None:
        """
        Method to change from VSH basis to orthogonal basis
        """

        U.logger("Changing Vector Spherical Harmonics basis to \
            orthogonal basis")

        self.overlap_matrix_Cholesky = cholesky(self.overlap_matrix)

        invL = np.linalg.inv(self.overlap_matrix_Cholesky)

        vsh_basis_values = np.array(list(self.basis.values()))

        orthogonal_basis_values = np.einsum(
            "i...j,ik->k...j",
            vsh_basis_values,
            invL
        )

        for i, key in enumerate(self.basis):
            self.basis[key] = orthogonal_basis_values[i]

        self.which_basis = "orthogonal"

def load_astrometric_data(
    ADf: AstrometricDataframe,
    params: dict,
) -> None:
    ADf.Lmax = params["Lmax"]

    ADf.generate_names()

    positions = params["positions"]
    proper_motions = params["proper_motions"]
    proper_motion_errors = params["proper_motion_errors"]

    dataset_dict = {
        2: {"cat": "Gaia", "file_name": os.path.join(DATA_DIR, "type2.csv")},
        3: {"cat": "Gaia", "file_name": os.path.join(DATA_DIR, "type3.csv")},
        4: {"cat": "Gaia", "file_name": os.path.join(DATA_DIR, "type2and3.csv")},
        5: {"cat": "TD", "file_name": os.path.join(DATA_DIR, "Truebenbach_Darling_table6.dat")}
    }

    which_dataset = set([
        positions,
        proper_motions,
        proper_motion_errors,
    ]).intersection(set(dataset_dict.keys()))

    if len(which_dataset) > 1:
        sys.exit("Conflicting datasets cannot be combined.")
    elif len(which_dataset) == 1:
        chosen_dataset = next(iter(which_dataset))

        file_name = params.get('data_file') or dataset_dict[chosen_dataset]['file_name']

        if dataset_dict[chosen_dataset]['cat'] == "Gaia":
            dataset = import_Gaia_dataset(file_name)
        elif dataset_dict[chosen_dataset]['cat'] == "TD":
            dataset = import_TD_dataset(file_name)
    else:
        dataset = None

    if dataset is None:
        ADf.N_obj = params['N_obj']
    else:
        ADf.N_obj = dataset.shape[0]
    
    if positions == 1:
        ADf.generate_positions(
            random_seed = params['positions_seed'],
            method_polar = params['positions_method_polar'],
            method_azimuthal = params['positions_method_azimuthal'],
            bunch_size_polar = params['bunch_size_polar'],
            bunch_size_azimuthal = params['bunch_size_azimuthal'],
        )
    elif positions in [2, 3, 4]:
        ADf.load_Gaia_positions(dataset)
    elif positions == 5:
        ADf.load_TD_positions(dataset)

    ADf.positions_Cartesian = CT.geographic_to_Cartesian_point(
        ADf.positions
    )
    
    ADf.generate_VSHs()

    if proper_motions == 1:
        ADf.generate_proper_motions(
            injection = params['injection'],
            random_seed = params['proper_motions_seed']
        )
    elif proper_motions in [2, 3, 4]:
        ADf.load_Gaia_proper_motions(dataset)
    elif proper_motions == 5:
        ADf.load_TD_proper_motions(dataset)

    if proper_motion_errors == 1:
        ADf.generate_proper_motion_errors(
            method = params['proper_motion_errors_method'],
            std = params['proper_motion_errors_std'],
            corr = params['proper_motion_errors_corr'],
        )
    elif proper_motion_errors in [2, 3, 4]:
        ADf.load_Gaia_proper_motion_errors(dataset)
    elif proper_motion_errors == 5:
        ADf.load_TD_proper_motion_errors(dataset)

    if 'proper_motion_noise_scale' in params:
        ADf.add_proper_motion_noise(
            scale = params['proper_motion_noise_scale'],
            random_seed = params['proper_motion_noise_seed'],
        )

    ADf.remove_outliers(
        params['dimensionless_proper_motion_threshold']
    )

    ADf.compute_overlap_matrix()

    if params['basis'] == "orthogonal":
        ADf.change_basis()
        ADf.compute_overlap_matrix()

def import_Gaia_dataset(path: str) -> pd.DataFrame:
    """
    Import a Gaia catalogue (CSV, or Parquet if the name ends in .parquet).
    Reads only the columns in GAIA_COLUMNS, and drops sources where any of
    them is missing.
    """
    try:
        if str(path).endswith(".parquet"):
            dataset = pd.read_parquet(path, columns=GAIA_COLUMNS)
        else:
            dataset = pd.read_csv(path, usecols=GAIA_COLUMNS, low_memory=False)
    except (KeyError, ValueError) as e:
        sys.exit(f"'{path}' should have the columns {', '.join(GAIA_COLUMNS)} ({e})")

    dataset.dropna(
        axis=0,
        how='any',
        subset=GAIA_COLUMNS,
        inplace=True,
    )

    return dataset

def import_TD_dataset(path: str) -> pd.DataFrame:
    """
    Import the Truebenbach & Darling (2017) table with the byte layout given in 
    its header (inferred widths truncate wide values).
    """

    dataset = pd.read_fwf(
        path,
        colspecs=TD_COLSPECS,
        names=TD_COLUMNS,
        comment='#',
    )

    dropna_columns = [
        'RAh', 'RAm', 'RAs', 'e_RAs', 'DEd', 'DEm', 'DEs', 'e_DEs',
        'pmRA', 'e_pmRA', 'o_pmRA', 'pmDE', 'e_pmDE', 'o_pmDE',
        'chi2a', 'chi2d',
    ]

    return dataset.dropna(subset=dropna_columns)
