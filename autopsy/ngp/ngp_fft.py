import numpy as np
from autopsy.msd.fft import fft


def ngp_moments(r):
    """
    Computes <|dr(m)|^2> and <|dr(m)|^4>, averaged over all time origins, for
    a single particle's trajectory, where dr(m) = r(t+m) - r(t). Both moments
    depend only on displacements, so they (and the NGP built from them) are
    invariant to shifting the whole trajectory by a constant offset.

    The second moment reuses the exact FFT-based MSD trick (already correct
    elsewhere in this package). The fourth moment has cross terms between
    r(t+m) and r(t) that a similar FFT shortcut would have to account for
    (unlike the quadratic case), so it is computed directly per lag.

    :param r: array[float], single-atom positions over time, shape (n_frames, 3)
    :return: (msd_t, m4d_t): each array[float] of length n_frames, indexed by lag m
    """
    n_frames = len(r)
    msd_t = fft(r)

    m4d_t = np.zeros(n_frames)
    for m in range(1, n_frames):
        dr2 = np.square(r[m:] - r[:-m]).sum(axis=1)
        m4d_t[m] = np.mean(dr2 * dr2)

    return msd_t, m4d_t


def ngp_fft(r):
    """
    Computes the non-Gaussian parameter (NGP) for a single particle's
    trajectory: alpha2(m) = 3 * <|dr(m)|^4> / (5 * <|dr(m)|^2>^2) - 1.

    :param r: array[float], single-atom positions over time, shape (n_frames, 3)
    :return: ngp_t: array[float], NGP at each lag m (ngp_t[0] is undefined, set to 0)
    """
    msd_t, m4d_t = ngp_moments(r)

    with np.errstate(divide="ignore", invalid="ignore"):
        ngp_t = (3 * m4d_t) / (5 * msd_t * msd_t) - 1
    ngp_t[0] = 0.0

    return ngp_t
