import helperFunctions as helperFunctions

"""
k-wavelet local mode analysis of full-wave (e.g. AORSA) field solutions.

Implements the "k-wavelet" transform of
    D. A. D'Ippolito, J. R. Myra, E. F. Jaeger, L. A. Berry, D. B. Batchelor,
    "Local Mode Analysis of 2D ICRF Wave Solutions",
    AIP Conf. Proc. 694, 463 (2003),
and its 2D generalisation (suggested in that paper's conclusion).

Definition (paper Eqs. 1-2)
---------------------------
    W(x0, k) = (1/A) * integral f(x) Psi*(k, x - x0) dx
    Psi(k, u) = exp(i k u) * exp(-u^2 / (2 xw^2))
    xw(k)     = c0 / sqrt(k^2 + k0^2)

This is a windowed Fourier transform whose Gaussian window shrinks like 1/|k|
(Morlet scaling, good for the short-wavelength IBW/ICW) but saturates at
c0/k0 near k = 0, so both signs of k and the long-wavelength fast wave are
resolved. The paper's choices for DIII-D: c0 = 5, k0 = 40 m^-1.
k-resolution at a given k is sigma_k = 1/xw = sqrt(k^2 + k0^2)/c0.

Implementation
--------------
Eq. (1) is a convolution, evaluated with the FFT as in the paper. The Fourier
transform of the Gaussian window is taken analytically, so for each k:

    W(x0, k) = IFFT_q[ F(q) * exp(-(q - k)^2 xw(k)^2 / 2) ](x0),   F = FFT[f]

AORSA expands E in a finite Fourier series on its (x = R - R0, y = Z) box
(Jaeger et al., Phys. Plasmas 9, 1873 (2002), Eq. 3), so the field on the
AORSA grid is periodic and this circular convolution is exact. For data that
are NOT periodic (a cropped sub-region, another code's output) set `pad` to
zero-pad and avoid wrap-around from the opposite edge.

Conventions
-----------
* Sign: a field f = a*exp(+i k' x) (AORSA's convention, exp(-i w t) implied)
  peaks at k = +k'.
* Normalisation: A = sqrt(2 pi) * xw(k) (per dimension), so a plane wave of
  amplitude a gives |W(x0, k')| = |a| everywhere. Power P = |W|^2 is then the
  local |E|^2 per mode, independent of window width. (The paper's 1/N
  normalisation instead weights the wide windows at small k more heavily.)
* Grids must be uniform. Units of k are 1/(units of dx), e.g. m^-1.
"""

import numpy as np
from scipy.signal import find_peaks


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def window_width(k, c0=5.0, k0=40.0):
    """Gaussian window half-width xw(k) = c0 / sqrt(k^2 + k0^2)."""
    return c0 / np.sqrt(np.asarray(k, dtype=float) ** 2 + k0 ** 2)


def grid_spacing(x, rtol=1e-6):
    """Return dx for a uniform 1D grid, raising if it is not uniform."""
    x = np.asarray(x, dtype=float)
    d = np.diff(x)
    if not np.allclose(d, d[0], rtol=rtol, atol=0):
        raise ValueError("k-wavelet transform needs a uniform grid; interpolate first.")
    return d[0]


def default_k(n, dx, nk=256):
    """Symmetric k grid spanning +/- the Nyquist wavenumber pi/dx."""
    kmax = np.pi / dx
    return np.linspace(-kmax, kmax, nk)


def _wrapped_dq(q, k, dx):
    """q - k folded into [-pi/dx, pi/dx) so the filter respects aliasing."""
    kn = np.pi / dx
    return (q - k + kn) % (2 * kn) - kn


def _pad(f, axes, pad):
    """Zero-pad `f` along `axes` by fraction `pad` of the length (each side)."""
    if not pad:
        return f, [slice(None)] * f.ndim
    widths = [(0, 0)] * f.ndim
    crop = [slice(None)] * f.ndim
    for ax in axes:
        p = int(np.ceil(pad * f.shape[ax]))
        widths[ax] = (p, p)
        crop[ax] = slice(p, p + f.shape[ax])
    return np.pad(f, widths), crop


# ----------------------------------------------------------------------------
# 1D transform (along one axis of an N-D array)
# ----------------------------------------------------------------------------
def kwavelet_1d(f, dx, k=None, c0=5.0, k0=40.0, axis=-1, pad=0.0):
    """
    k-wavelet transform along one axis.

    Parameters
    ----------
    f : complex array, any shape. E.g. E_alpha(R) or a 2D E(R, Z) array, in
        which case every row/column is transformed at once.
    dx : grid spacing along `axis`.
    k : 1D array of wavenumbers to evaluate (default: 256 points to Nyquist).
    c0, k0 : window parameters, xw = c0/sqrt(k^2 + k0^2).
    axis : axis of f to transform along (e.g. the R axis).
    pad : zero-padding fraction per side for non-periodic data (0 for AORSA).

    Returns
    -------
    k : the k grid used.
    W : complex array of shape (len(k),) + f.shape. P = |W|**2 is the
        spectral power density P(x0, k) of the paper.
    """
    f = np.asarray(f)
    axis = axis % f.ndim
    if k is None:
        k = default_k(f.shape[axis], dx)
    k = np.atleast_1d(np.asarray(k, dtype=float))

    fp, crop = _pad(f, [axis], pad)
    n = fp.shape[axis]
    F = np.fft.fft(fp, axis=axis)
    q = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    bshape = [1] * fp.ndim
    bshape[axis] = n

    W = np.empty((k.size,) + f.shape, dtype=complex)
    xw = window_width(k, c0, k0)
    for i, (ki, wi) in enumerate(zip(k, xw)):
        G = np.exp(-0.5 * (_wrapped_dq(q, ki, dx) * wi) ** 2).reshape(bshape)
        W[i] = np.fft.ifft(F * G, axis=axis)[tuple(crop)]
    return k, W


# ----------------------------------------------------------------------------
# 2D transform: local wavevector (kx, ky) at every (x, y)
# ----------------------------------------------------------------------------
def kwavelet_2d(f, x, y, kx=None, ky=None, c0=5.0, k0=40.0, pad=0.0,
                window="isotropic", points=None, full=False, max_full_bytes=2e9):
    """
    2D k-wavelet transform. Two window choices:

    window='isotropic' : one Gaussian width set by |k|,
                         xw = yw = c0 / sqrt(kx^2 + ky^2 + k0^2).
    window='separable' : each direction scales with its own component,
                         xw = c0x / sqrt(kx^2 + k0x^2), yw = c0y / sqrt(ky^2 + k0y^2).
                         Use this when the two directions have very different
                         scales, e.g. k_R >> k_Z ~ k_par in a mirror.

    The full result is 4D (kx, ky, x, y), which is large, so by default only
    reduced quantities are kept. Choose what to return:

    Parameters
    ----------
    f : complex 2D array f[ix, iy] on a uniform grid (axis 0 = x, axis 1 = y),
        or a 3D array f[component, ix, iy]; powers are then summed over
        components (e.g. E+ and E- for P_perp) before taking peaks.
    x, y : grids
    kx, ky : 1D k grids (default: 128 points to Nyquist in each direction).
    c0, k0 : scalars, or (x, y) pairs for window='separable'.
    pad : zero-padding fraction per side, as in kwavelet_1d.
    points : optional (ix, iy) index arrays; local spectra are stored at these
             points only.
    full : if True also return the whole W[kx, ky, x, y] (checks memory).

    Returns
    -------
    dict with
      'kx', 'ky'         : k grids
      'k_peak'           : (2, nx, ny) wavevector of max |W|^2 at each point
      'P_peak'           : (nx, ny) max |W|^2 at each point
      'P_points'         : (npts, nkx, nky) |W|^2 at `points` (if given)
      'W'                : (nkx, nky, nx, ny) complex (if full=True), or
                           (nkx, nky, ncomp, nx, ny) for multi-component f
    """

    dx = grid_spacing(x)
    dy = grid_spacing(y)

    f = np.asarray(f)
    single = f.ndim == 2
    if single:
        f = f[None]
    if f.ndim != 3:
        raise ValueError("kwavelet_2d expects f[ix, iy] or f[component, ix, iy].")
    ncomp, nx, ny = f.shape
    if kx is None:
        kx = default_k(nx, dx, 128)
    if ky is None:
        ky = default_k(ny, dy, 128)
    kx = np.atleast_1d(np.asarray(kx, dtype=float))
    ky = np.atleast_1d(np.asarray(ky, dtype=float))

    if full:
        nbytes = 16 * kx.size * ky.size * ncomp * nx * ny
        if nbytes > max_full_bytes:
            raise MemoryError(
                f"full 4D output would be {nbytes/1e9:.1f} GB; use `points`, "
                "a coarser k grid, a sub-region, or raise max_full_bytes.")
        W_full = np.empty((kx.size, ky.size, ncomp, nx, ny), dtype=complex)

    fp, crop = _pad(f, [1, 2], pad)
    F = np.fft.fft2(fp, axes=(1, 2))
    qx = 2 * np.pi * np.fft.fftfreq(fp.shape[1], d=dx)[:, None]
    qy = 2 * np.pi * np.fft.fftfreq(fp.shape[2], d=dy)[None, :]

    P_peak = np.full((nx, ny), -1.0)
    k_peak = np.zeros((2, nx, ny))
    if points is not None:
        pix, piy = (np.asarray(p) for p in points)
        P_points = np.empty((pix.size, kx.size, ky.size))

    c0x, c0y = np.broadcast_to(np.asarray(c0, dtype=float), (2,))
    k0x, k0y = np.broadcast_to(np.asarray(k0, dtype=float), (2,))
    if window not in ("isotropic", "separable"):
        raise ValueError("window must be 'isotropic' or 'separable'")

    for i, kxi in enumerate(kx):
        gx2 = _wrapped_dq(qx, kxi, dx) ** 2
        for j, kyj in enumerate(ky):
            gy2 = _wrapped_dq(qy, kyj, dy) ** 2
            if window == "isotropic":
                w = window_width(np.hypot(kxi, kyj), c0x, k0x)
                G = np.exp(-0.5 * w ** 2 * (gx2 + gy2))
            else:
                wx = window_width(kxi, c0x, k0x)
                wy = window_width(kyj, c0y, k0y)
                G = np.exp(-0.5 * (wx ** 2 * gx2 + wy ** 2 * gy2))
            Wij = np.fft.ifft2(F * G, axes=(1, 2))[tuple(crop)]
            Pij = (np.abs(Wij) ** 2).sum(axis=0)
            better = Pij > P_peak
            P_peak[better] = Pij[better]
            k_peak[0][better] = kxi
            k_peak[1][better] = kyj
            if points is not None:
                P_points[:, i, j] = Pij[pix, piy]
            if full:
                W_full[i, j] = Wij

    out = {"kx": kx, "ky": ky, "k_peak": k_peak, "P_peak": P_peak}
    if points is not None:
        out["P_points"] = P_points
    if full:
        out["W"] = W_full[:, :, 0] if single else W_full
    return out


def field_aligned_k(kx, ky, bx, by):
    """
    Split an in-plane wavevector (kx, ky) into components along and across a
    unit in-plane field direction (bx, by). Valid when the out-of-plane k is
    zero (e.g. azimuthal mode m = 0 in a mirror) and B has no out-of-plane part.
    Returns (k_par, k_perp) with k_par signed, k_perp >= 0.
    """
    return kx * bx + ky * by, np.abs(kx * by - ky * bx)


def b_from_flux_label(rho, dx, dy):
    """
    In-plane unit field direction from a flux-surface label rho[ix, iy]:
    b is tangent to rho contours, b = (-d rho/dy, d rho/dx)/|grad rho|.
    The overall sign is arbitrary, which is fine for |k_par| and k_perp.
    """
    gx, gy = np.gradient(rho, dx, dy)
    g = np.hypot(gx, gy)
    g = np.where(g > 0, g, np.nan)
    return -gy / g, gx / g


# ----------------------------------------------------------------------------
# post-processing
# ----------------------------------------------------------------------------
def local_k_branches(P, k, max_branches=4, rel_height=0.05, prominence=0.1):
    """
    Extract local dispersion branches k(x0) from P(x0, k) by peak finding.

    Parameters
    ----------
    P : (nk, nx) power from kwavelet_1d (|W|^2 for a 1D field).
    k : (nk,) k grid.
    max_branches : keep at most this many peaks per x0 (strongest first).
    rel_height : ignore peaks below this fraction of max(P) over all x0.
    prominence : minimum peak prominence as a fraction of the local max.

    Returns
    -------
    kb : (nx, max_branches) peak wavenumbers, NaN-filled, strongest first.
    Pb : (nx, max_branches) power at those peaks.
    """
    P = np.asarray(P)
    nk, nx = P.shape
    kb = np.full((nx, max_branches), np.nan)
    Pb = np.full((nx, max_branches), np.nan)
    floor = rel_height * P.max()
    for ix in range(nx):
        col = P[:, ix]
        if col.max() < floor:
            continue
        idx, _ = find_peaks(col, height=floor, prominence=prominence * col.max())
        if idx.size == 0:
            continue
        idx = idx[np.argsort(col[idx])[::-1]][:max_branches]
        # parabolic refinement of each peak on the k grid
        kref = []
        for m in idx:
            if 0 < m < nk - 1:
                y0, y1, y2 = col[m - 1], col[m], col[m + 1]
                den = y0 - 2 * y1 + y2
                d = 0.5 * (y0 - y2) / den if den != 0 else 0.0
                kref.append(k[m] + d * (k[m + 1] - k[m]))
            else:
                kref.append(k[m])
        kb[ix, :idx.size] = kref
        Pb[ix, :idx.size] = col[idx]
    return kb, Pb


def plot_xk(x, k, P, ax=None, log=True, decades=3, levels=12, cmap="viridis",
            branches=None, xlabel="x (m)", ylabel=r"k (m$^{-1}$)"):
    """Contour plot of P(x0, k) as in D'Ippolito Fig. 1. P has shape (nk, nx)."""
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots()
    Z = np.asarray(P, dtype=float)
    if log:
        Z = np.log10(np.maximum(Z, Z.max() * 10.0 ** (-decades)))
        lab = r"log$_{10}$ P"
    else:
        lab = "P"
    cs = ax.contourf(x, k, Z, levels=levels, cmap=cmap)
    ax.figure.colorbar(cs, ax=ax, label=lab)
    if branches is not None:
        ax.plot(x, branches, "w.", ms=2)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return ax