"""
Build the combined 2x2 Waddington-OT figure for PNAS:
  A. Pooled whitened squared norm (r = 1391)
  B. Pooled whitened inner product (r = 1391)
  C. Rollout R^2 across every step (0-35) for Synth, DMD, and Synth_{on->off}
  D. Myc and Sox2 loadings in inferred control term u_t during DOX-ON
"""
import os
import sys
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.stats import chi2, norm as sp_norm

sys.path.insert(0, os.path.abspath("."))
from dgc_pipeline import FusedOperatorBuilder, TrajectoryBuilder

# ---------------------------------------------------------------
# Publication style (matches fig_synth_combined / concentration_of_measure)
# ---------------------------------------------------------------
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 6.8,
    "axes.titlesize": 7.2,
    "axes.titleweight": "bold",
    "axes.titlepad": 3.5,
    "axes.labelsize": 6.8,
    "axes.labelpad": 2.0,
    "xtick.labelsize": 6.0,
    "ytick.labelsize": 6.0,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "legend.fontsize": 5.8,
    "legend.frameon": True,
    "legend.framealpha": 0.90,
    "legend.edgecolor": "#CCCCCC",
    "legend.handlelength": 1.2,
    "legend.handletextpad": 0.35,
    "legend.borderpad": 0.25,
    "legend.labelspacing": 0.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
    "grid.linewidth": 0.5,
    "figure.dpi": 240,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE   = "#1F5A99"
C_ORANGE = "#D96B27"
C_TEAL   = "#1B8A6B"
C_RED    = "#C4252E"
C_PURPLE = "#7A4EA3"

# ---------------------------------------------------------------
# 1. Load uniform 0.5-day WOT trajectories (4556 x 37 x 1479)
# ---------------------------------------------------------------
WOT_TIMES = np.array([
    0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5,
    5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.25, 8.5, 8.75,
    9.0, 9.5, 10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0, 13.5,
    14.0, 14.5, 15.0, 15.5, 16.0, 16.5, 17.0, 17.5, 18.0
])
Z_cache = TrajectoryBuilder.load("traj_cache.npz")
valid_idx = np.where(WOT_TIMES % 0.5 == 0)[0]
traj_raw = Z_cache["traj_c"][:, valid_idx, :] + Z_cache["xbar"][None, None, :]
data = traj_raw - traj_raw[:, 0, :].mean(axis=0)[None, None, :]
L, K, P = data.shape


def differencing_data(d):
    return d - np.roll(d, shift=1, axis=0)


# ---------------------------------------------------------------
# 2. Panels A & B: Pooled whitened ensemble (r = 1391)
# ---------------------------------------------------------------
def whiten_active(X, rel_tol=1e-12):
    X = X.astype(np.float64)
    n = X.shape[0]
    Xc = X - X.mean(axis=0)
    C = (Xc.T @ Xc) / n
    w, V = np.linalg.eigh(C)
    order = np.argsort(w)[::-1]
    evals = np.maximum(w[order], 0.0)
    V = V[:, order]
    r_num = int(np.sum(evals > rel_tol * evals[0]))
    Z = Xc @ (V[:, :r_num] * (evals[:r_num] ** -0.5))
    return Z, r_num


def exact_inner_std(X):
    n, d = X.shape
    C = (X.T @ X) / n
    mu = X.mean(axis=0)
    tr_C = float(np.trace(C))
    tr_C2 = float(np.sum(C * C))
    mean_n4 = float(np.mean((np.sum(X * X, axis=1) / d) ** 2))
    e1 = (n * float(np.dot(mu, mu)) - tr_C) / ((n - 1) * d)
    e2 = (n * tr_C2 / (d * d) - mean_n4) / (n - 1)
    return float(np.sqrt(max(e2 - e1 * e1, 0.0)))


def batched_inner(X, n_pairs=300_000, seed=500, batch_size=50_000):
    n, d = X.shape
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    m = i != j
    ii, jj = i[m], j[m]
    out = np.empty(len(ii), dtype=np.float64)
    for st in range(0, len(ii), batch_size):
        slc = slice(st, st + batch_size)
        out[slc] = np.einsum("ij,ij->i", X[ii[slc]], X[jj[slc]]) / d
    return out


X_pair = differencing_data(data)
Z_pool, r_pool = whiten_active(X_pair.reshape(-1, P))
norms2_pool = np.sum(Z_pool * Z_pool, axis=1) / r_pool
inner_pool = batched_inner(Z_pool, n_pairs=300_000, seed=500, batch_size=50_000)
inner_pool_exact = exact_inner_std(Z_pool)
print(f"Whitened pooled (r={r_pool}): norm std/mean={norms2_pool.std()/norms2_pool.mean():.3f}, "
      f"inner std={inner_pool_exact:.4f} (Gaussian {1/np.sqrt(r_pool):.4f})")


# ---------------------------------------------------------------
# 3. Panel C: Table 1 models rolled out at every step 0..35
# ---------------------------------------------------------------
def full_model(M, d):
    mu = np.mean(d, axis=0)
    b = mu[1:] - (M @ mu[:-1].T).T
    return lambda x, t: (M @ x.T).T + b[t]


def stacked_DMD(x, y, diff=True, ridge=0.1, rank_p=0.99):
    orig_x = x
    dx = differencing_data(x) if diff else x
    dy = differencing_data(y) if diff else y
    X_T = dx.reshape(-1, dx.shape[2])
    Y_T = dy.reshape(-1, dy.shape[2])
    C = X_T.T @ X_T
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1]
    w, U = w[idx], V[:, idx]
    ok = w > 1e-10
    w, U = w[ok], U[:, ok]
    S = np.sqrt(w)
    ve = np.cumsum(S ** 2) / np.sum(S ** 2)
    r = int(np.argmax(ve >= rank_p) + 1)
    Ur, Sr = U[:, :r], S[:r]
    M = (Y_T.T @ X_T) @ Ur @ np.diag(1.0 / (Sr ** 2 + ridge)) @ Ur.T
    b = np.mean(y, axis=0) - (M @ np.mean(orig_x, axis=0).T).T
    return (lambda x_, t: x_ @ M.T + b[t]), M, r


def rollout_r2_all(x, f):
    x_t = x[:, 0, :].copy()
    r2s = []
    for t in range(x.shape[1] - 1):
        pred = f(x_t, t)
        yt = x[:, t + 1, :]
        mse = np.mean((yt - pred) ** 2)
        var = np.mean((yt - np.mean(yt, axis=0)) ** 2)
        r2s.append(float(1.0 - mse / var))
        x_t = pred
    return np.array(r2s)


# DMD (rank_p=0.99, ridge=0.1, diff=True -> r=644)
dmd_f, dmd_M, dmd_r = stacked_DMD(data[:, :-1, :], data[:, 1:, :], diff=True, ridge=0.1, rank_p=0.99)
r2_dmd = rollout_r2_all(data, dmd_f)

# Synth (full dataset, tau=0.95, eps_fuse=0.05, pair_seed=0 -> rank=1305)
D_full = FusedOperatorBuilder().build(
    data, ridge=0.0, eps_fuse=0.05,
    pair_lineages=True, pair_seed=0,
    explained_variance_threshold=0.95,
)
M_full = D_full + np.eye(P)
r2_synth = rollout_r2_all(data, full_model(M_full, data))

# Synth_{on->off} (fit on DOX-ON data[:, :16, :], tested on pair-differenced DOX-OFF data[:, 16:, :])
D_on = FusedOperatorBuilder().build(
    data[:, :16, :], ridge=0.0, eps_fuse=0.05,
    pair_lineages=True, pair_seed=0,
    explained_variance_threshold=0.95,
)
M_on = D_on + np.eye(P)
pdata2 = differencing_data(data[:, 16:, :])
r2_onoff = rollout_r2_all(pdata2, lambda x, t: x @ M_on.T)

steps_full = np.arange(len(r2_synth))   # 0..35
steps_onoff = np.arange(len(r2_onoff))  # 0..19

# ---------------------------------------------------------------
# 4. Panel D: Myc & Sox2 loadings in u_t (from plots.ipynb Cell 1)
# ---------------------------------------------------------------
day = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5,
                4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5])
sox2 = np.array([+0.0455, +0.0818, +0.2616, +0.2797,
                 +0.2915, +0.2849, +0.2162, +0.1756,
                 +0.1570, +0.1423, +0.1345, +0.1568,
                 +0.1357, +0.1143, +0.1190, +0.0558])
myc  = np.array([+2.1630, +1.8850, +1.6542, +0.6085,
                 +1.0010, +2.0646, +0.5808, +1.8857,
                 +2.2314, +2.1213, +1.5907, +0.3541,
                 +1.1009, +0.8216, -0.0358, +0.3215])

# ---------------------------------------------------------------
# 5. Plot compact single-column 2x2 square figure (8.7 cm wide)
# ---------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(3.55, 3.65))
(axA, axB), (axC, axD) = axes

for ax in (axA, axB, axC, axD):
    ax.set_box_aspect(1.0)

# --- A. Pooled whitened squared norm ---
xmax_w = 8.0
axA.hist(norms2_pool, bins=np.linspace(0.0, xmax_w, 80), density=True,
         color=C_BLUE, alpha=0.82, edgecolor="white", linewidth=0.15,
         label=f"WOT ({norms2_pool.std()/norms2_pool.mean():.2f})")
x1 = np.linspace(0.75, 1.25, 500)
axA.plot(x1, chi2.pdf(x1 * r_pool, df=r_pool) * r_pool, color=C_RED, lw=1.1,
         label=f"Gauss ({np.sqrt(2/r_pool):.3f})")
axA.set_yscale("log")
axA.set_ylim(5e-4, 40)
axA.set_xlim(0.0, xmax_w)
axA.set_xticks([0, 2, 4, 6, 8])
axA.set_xlabel(r"$\|z_j\|^2 / r$")
axA.set_ylabel("Density")
axA.set_title("A. Squared norm", loc="left")
axA.legend(loc="upper right")
axA.grid(True)

# --- B. Pooled whitened inner product ---
lim_w = np.percentile(np.abs(inner_pool), 99.5)
axB.hist(inner_pool, bins=np.linspace(-lim_w, lim_w, 90), density=True,
         color=C_ORANGE, alpha=0.82, edgecolor="white", linewidth=0.15,
         label=f"WOT ({inner_pool_exact:.3f})")
x2 = np.linspace(-lim_w, lim_w, 500)
axB.plot(x2, sp_norm.pdf(x2, 0.0, 1.0 / np.sqrt(r_pool)), color=C_RED, lw=1.1,
         label=f"Gauss ({1/np.sqrt(r_pool):.3f})")
axB.set_yscale("log")
axB.set_ylim(2e-3, 3500)
axB.set_xlim(-lim_w, lim_w)
axB.set_xticks([-0.05, 0.0, 0.05])
axB.set_xlabel(r"$z_j \cdot z_k / r$")
axB.set_ylabel("Density")
axB.set_title("B. Inner product", loc="left")
axB.legend(loc="upper right")
axB.grid(True)

# --- C. Rollout R^2 (steps 0..35) ---
axC.axhline(0.0, color="#888888", lw=0.6, ls=":")
axC.plot(steps_full, r2_synth, "o-", ms=1.8, lw=1.1, color=C_BLUE, label="Synth")
axC.plot(steps_full, r2_dmd, "s--", ms=1.7, lw=1.0, color=C_RED, label="DMD")
axC.plot(steps_onoff, r2_onoff, "^-.", ms=1.8, lw=1.0, color=C_TEAL,
         label=r"$\mathrm{Synth}_{\mathrm{on}\to\mathrm{off}}$")
axC.set_xlim(-1.0, 36.0)
axC.set_ylim(-0.08, 0.90)
axC.xaxis.set_major_locator(MultipleLocator(10))
axC.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
axC.set_xlabel("Rollout step")
axC.set_ylabel(r"Rollout $R^2$")
axC.set_title("C. Rollout accuracy", loc="left")
axC.legend(loc="lower right", fontsize=5.1, handlelength=0.95, handletextpad=0.3, borderpad=0.22, labelspacing=0.18)
axC.grid(True)

# --- D. Myc and Sox2 loadings in u_t ---
axD.axhline(0.0, color="#888888", lw=0.6, ls=":")
l1 = axD.plot(day, myc, "o-", ms=2.1, lw=1.1, color=C_BLUE,
              markeredgecolor="white", markeredgewidth=0.3, label="Myc")
axD2 = axD.twinx()
axD2.set_box_aspect(1.0)
axD2.spines["top"].set_visible(False)
axD2.spines["right"].set_visible(True)
axD2.spines["right"].set_linewidth(0.65)
l2 = axD2.plot(day, sox2, "s-", ms=2.0, lw=1.1, color=C_RED,
               markeredgecolor="white", markeredgewidth=0.3, label="Sox2")

axD.set_xlim(-0.3, 7.8)
axD.set_ylim(-0.55, 2.55)
axD2.set_ylim(-0.055, 0.355)
axD.xaxis.set_major_locator(MultipleLocator(2))
axD.set_yticks([0.0, 1.0, 2.0])
axD2.set_yticks([0.0, 0.1, 0.2, 0.3])
axD.set_xlabel("Day")
axD.set_ylabel(r"Myc in $u_t$", color=C_BLUE)
axD2.set_ylabel(r"Sox2 in $u_t$", color=C_RED)
axD.tick_params(axis="y", colors=C_BLUE)
axD2.tick_params(axis="y", colors=C_RED)
axD.set_title("D. Control loadings", loc="left")
lines = l1 + l2
axD.legend(lines, [ln.get_label() for ln in lines], loc="upper right")
axD.grid(True)

fig.tight_layout(h_pad=0.9, w_pad=1.0)
fig.savefig("fig_wot_combined.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig("fig_wot_combined.png", bbox_inches="tight", pad_inches=0.03)
print("Saved single-column square fig_wot_combined.pdf and fig_wot_combined.png")
