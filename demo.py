"""
Validation / demo of kwavelet.py on synthetic fields with known local k.

1. Plane wave: amplitude normalisation |W| = |a| at k = k'.
2. 1D mock mode conversion (incident + reflected FW, short-wavelength IBW
   whose k grows away from the conversion layer): branch k(x) recovery.
3. 2D: two wave packets with different (kx, ky): local wavevector recovery.

Run:  python kwavelet_demo.py
"""
import os

import matplotlib.pyplot as plt
import numpy as np

from waveletProcessing import kwavelet_1d, kwavelet_2d, local_k_branches, plot_xk


def smooth_step(x, x0, w):
    return 0.5 * (1 + np.tanh((x - x0) / w))


def test_plane_wave():
    L, n = 1.0, 512
    x = np.arange(n) * L / n
    kp = 2 * np.pi * 6 / L          # on the FFT grid -> exactly periodic
    a = 2.0 - 0.5j
    k, W = kwavelet_1d(a * np.exp(1j * kp * x), x[1] - x[0], k=np.linspace(-200, 200, 801))
    i = np.argmin(abs(k - kp))
    amp = np.abs(W[i]).mean()
    kpk = k[np.abs(W).mean(axis=1).argmax()]
    print(f"[plane wave] |W| at k'={kp:.2f}: {amp:.4f} (expect {abs(a):.4f}); "
          f"peak at k={kpk:.2f}")
    assert abs(amp - abs(a)) < 1e-3 * abs(a)
    assert abs(kpk - kp) < 0.5


def mock_mode_conversion(n=1024, L=1.0, xmc=0.6):
    x = np.arange(n) * L / n
    dx = x[1] - x[0]
    k_fw = 20 + 15 * x                                   # m^-1
    k_ibw = 60 + 600 * np.clip(xmc - x, 0, None)         # grows to the left of xmc
    phase_fw = np.cumsum(k_fw) * dx
    phase_ibw = -np.cumsum(k_ibw[::-1])[::-1] * dx       # d(phase)/dx = +k_ibw
    edge = smooth_step(x, 0.08, 0.02) * smooth_step(-x, -0.92, 0.02)  # periodic-safe
    fw_in = 1.0 * smooth_step(-x, -xmc, 0.03) * edge * np.exp(1j * phase_fw)
    fw_ref = 0.4 * edge * smooth_step(-x, -xmc, 0.03) * np.exp(-1j * phase_fw)
    ibw = 0.6 * smooth_step(-x, -xmc, 0.02) * smooth_step(x, 0.25, 0.03) * edge \
        * np.exp(1j * phase_ibw)
    return x, fw_in + fw_ref + ibw, k_fw, k_ibw


def test_mode_conversion(outdir):
    x, E, k_fw, k_ibw = mock_mode_conversion()
    dx = x[1] - x[0]
    k = np.linspace(-150, 350, 1001)
    k, W = kwavelet_1d(E, dx, k=k, c0=5.0, k0=40.0)
    P = np.abs(W) ** 2
    kb, _ = local_k_branches(P, k, max_branches=3, rel_height=0.02)

    def nearest_branch(ix, ktrue):
        row = kb[ix][np.isfinite(kb[ix])]
        return row[np.argmin(abs(row - ktrue))]

    for xc, ktrue, name in [(0.20, k_fw, "FW+"), (0.20, -k_fw, "FW-"),
                            (0.35, k_ibw, "IBW"), (0.45, k_ibw, "IBW")]:
        ix = np.argmin(abs(x - xc))
        kf = nearest_branch(ix, ktrue[ix])
        err = abs(kf - ktrue[ix]) / abs(ktrue[ix])
        print(f"[mode conv] {name} at x={xc:.2f}: k={kf:7.1f}, true={ktrue[ix]:7.1f}, "
              f"rel err={err:.3f}")
        assert err < 0.05

    fig, ax = plt.subplots(figsize=(7, 5))
    plot_xk(x, k, P, ax=ax, decades=3)
    m = x < 0.6
    ax.plot(x, k_fw, "r--", lw=1, label="true FW")
    ax.plot(x, -k_fw, "r--", lw=1)
    ax.plot(x[m & (x > 0.25)], k_ibw[m & (x > 0.25)], "w--", lw=1, label="true IBW")
    ax.set_title("k-wavelet P(x0,k): mock mode conversion (c0=5, k0=40)")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "synthetic_1d_mode_conversion.png"), dpi=150)


def test_2d(outdir):
    L, n = 1.0, 128
    x = np.arange(n) * L / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    d = x[1] - x[0]
    packets = [((0.3, 0.5), (80.0, -30.0)), ((0.7, 0.5), (-40.0, 60.0))]
    E = np.zeros_like(X, dtype=complex)
    for (xc, yc), (kx0, ky0) in packets:
        env = np.exp(-((X - xc) ** 2 + (Y - yc) ** 2) / (2 * 0.1 ** 2))
        E += env * np.exp(1j * (kx0 * X + ky0 * Y))
    kgrid = np.linspace(-200, 200, 81)
    pts = (np.array([np.argmin(abs(x - p[0][0])) for p in packets]),
           np.array([np.argmin(abs(x - p[0][1])) for p in packets]))
    out = kwavelet_2d(E, d, d, kgrid, kgrid, c0=5.0, k0=40.0, points=pts)
    for m, ((xc, yc), (kx0, ky0)) in enumerate(packets):
        kx_f, ky_f = out["k_peak"][:, pts[0][m], pts[1][m]]
        print(f"[2D] packet at ({xc},{yc}): k_peak=({kx_f:.0f},{ky_f:.0f}), "
              f"true=({kx0:.0f},{ky0:.0f})")
        assert abs(kx_f - kx0) <= 5 and abs(ky_f - ky0) <= 5

    fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
    im = axs[0].pcolormesh(x, x, np.real(E).T, cmap="RdBu_r", shading="auto")
    axs[0].set_title("Re E(x, y)")
    fig.colorbar(im, ax=axs[0])
    kmag = np.hypot(*out["k_peak"])
    kmag[out["P_peak"] < 0.05 * out["P_peak"].max()] = np.nan
    im = axs[1].pcolormesh(x, x, kmag.T, shading="auto")
    axs[1].set_title(r"|k| of peak local spectrum (m$^{-1}$)")
    fig.colorbar(im, ax=axs[1])
    im = axs[2].pcolormesh(kgrid, kgrid, out["P_points"][0].T, shading="auto")
    axs[2].set_title(f"local spectrum P(kx, ky) at {packets[0][0]}")
    axs[2].set_xlabel(r"k$_x$ (m$^{-1}$)")
    axs[2].set_ylabel(r"k$_y$ (m$^{-1}$)")
    fig.colorbar(im, ax=axs[2])
    for a in axs[:2]:
        a.set_xlabel("x (m)")
        a.set_ylabel("y (m)")
        a.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "synthetic_2d_packets.png"), dpi=150)


if __name__ == "__main__":
    outdir = '/global/homes/g/grutherf/codes/AORSA_scripts/plotHolder'
    test_plane_wave()
    test_mode_conversion(outdir)
    test_2d(outdir)
    print(f"all checks passed; figures in {outdir}")