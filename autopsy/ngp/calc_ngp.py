import numpy as np
from autopsy.ngp.ngp_fft import ngp_moments


def calc_ngp(atom_positions):
    '''
    Calculate the (self) non-Gaussian parameter for a given set of atomic
    positions: alpha2(m) = 3 * <|dr(m)|^4> / (5 * <|dr(m)|^2>^2) - 1, with
    the second and fourth displacement moments each averaged over every
    atom and time origin before the ratio is taken.

    :param atom_positions: numpy array, atomic positions with shape (n_frames, n_atoms, 3)
    :return: numpy array, NGP values over time
    '''
    n_frames, n_atoms, _ = atom_positions.shape

    msd_sum = np.zeros(n_frames)
    m4d_sum = np.zeros(n_frames)
    for i in range(n_atoms):
        msd_i, m4d_i = ngp_moments(atom_positions[:, i, :])
        msd_sum += msd_i
        m4d_sum += m4d_i

    msd_avg = msd_sum / n_atoms
    m4d_avg = m4d_sum / n_atoms

    with np.errstate(divide="ignore", invalid="ignore"):
        ngp = (3 * m4d_avg) / (5 * msd_avg * msd_avg) - 1
    ngp[0] = 0.0

    return ngp
