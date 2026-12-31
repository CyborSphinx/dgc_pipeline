"""Geometric synthesis of local low-rank linear models across trajectories.

For each trajectory (or lineage pair) l, fit a low-rank local increment operator
DX_l = D_l X_l via truncated SVD and project onto its active subspace P_l:

    D_fused = (sum_l D_l P_l) (sum_l P_l + eps_fuse * I)^{-1}.

When pair_lineages=True, parallel trajectories are differenced
(y_t = x_t^(i) - x_t^(j)) before fitting so any shared state-invariant input b_t
in x_{t+1} = A x_t + b_t cancels out.
"""
from __future__ import annotations

import numpy as np
from numpy.linalg import norm, svd


class FusedOperatorBuilder:
    """Fit a globally synthesized increment operator D over an ensemble of trajectories."""

    def build(
        self,
        traj_c: np.ndarray,
        rank_tol: float = 1e-8,
        gene_panel=None,
        ridge: float = 0.0,
        max_rank: int | None = None,
        explained_variance_threshold: float | None = None,
        eps_fuse: float = 0.0,
        pair_lineages: bool = False,
        pair_indices=None,
        n_pairs: int | None = None,
        pair_dropout: float = 0.0,
        pair_seed: int = 0,
        verbose: bool = True,
    ) -> np.ndarray:
        """Fit and return the synthesized increment operator D (shape G x G).

        Parameters
        ----------
        traj_c : ndarray of shape (L, K, G)
            Trajectory array (L trajectories, K time points, G features).
        rank_tol : float
            Relative singular-value cutoff for numerical rank per trajectory.
        gene_panel : array-like or None
            Optional subset of feature indices along the last axis.
        ridge : float
            Optional Tikhonov regularization for local DMD fits (default 0.0).
        max_rank : int or None
            Fixed local rank cap (mutually exclusive with explained_variance_threshold).
        explained_variance_threshold : float or None
            Cumulative variance threshold in (0, 1] selecting local rank per trajectory.
        eps_fuse : float
            Regularization parameter epsilon >= 0 added to S = sum_l P_l before inversion.
        pair_lineages : bool
            If True, form pairwise trajectory differences to cancel shared affine terms b_t.
        pair_indices : tuple of (I, J) or None
            Explicit pair index arrays when pair_lineages=True; sampled randomly if None.
        n_pairs : int or None
            Number of random pairs when pair_lineages=True (defaults to L).
        pair_dropout : float
            Fraction of trajectories/pairs randomly dropped (0 disables).
        pair_seed : int
            Random seed for pairing and dropout.
        verbose : bool
            Whether to print summary diagnostics.
        """
        if max_rank is not None and explained_variance_threshold is not None:
            raise ValueError("Specify at most one of max_rank and explained_variance_threshold.")
        if explained_variance_threshold is not None and not (0.0 < explained_variance_threshold <= 1.0):
            raise ValueError("explained_variance_threshold must be in (0, 1].")
        if eps_fuse < 0:
            raise ValueError("eps_fuse must be non-negative.")

        traj = np.asarray(traj_c, dtype=np.float64)
        if gene_panel is not None:
            traj = traj[:, :, gene_panel]
        L_orig, K, G = traj.shape

        # ---- Optional lineage pairing (cancels shared b_t) ----------------
        if pair_lineages:
            if pair_indices is None:
                if L_orig < 2:
                    raise ValueError("pair_lineages=True requires at least 2 trajectories.")
                rng = np.random.default_rng(pair_seed)
                budget = n_pairs if n_pairs is not None else L_orig
                I = rng.integers(0, L_orig, size=budget)
                J = rng.integers(0, L_orig, size=budget)
                same = I == J
                if same.any():
                    J[same] = (J[same] + 1) % L_orig
            else:
                I = np.asarray(pair_indices[0])
                J = np.asarray(pair_indices[1])
            traj = traj[I] - traj[J]
            if verbose:
                print(f"  lineage pairing: {len(I)} difference series from L={L_orig} lineages")

        if pair_dropout > 0:
            rng = np.random.default_rng(pair_seed + 1)
            keep = rng.random(traj.shape[0]) >= pair_dropout
            n_kept = int(keep.sum())
            if n_kept < 2:
                if verbose:
                    print(f"  [warn] pair_dropout={pair_dropout} left {n_kept} items; using all instead")
            else:
                traj = traj[keep]
                if verbose:
                    print(f"  pair dropout: keeping {n_kept}/{len(keep)} ({100 * n_kept / len(keep):.0f}%) at seed {pair_seed}")

        # ---- Fit local low-rank increment models --------------------------
        L = traj.shape[0]
        W_blocks, U_blocks, ranks, fit_r2 = [], [], [], []
        default_cap = max(2, (K - 1) // 2)

        for l in range(L):
            Xl = traj[l]                          # (K, G)
            Xsnap = Xl[:-1].T                     # (G, K-1)
            DX = (Xl[1:] - Xl[:-1]).T             # (G, K-1)

            U, S, Vt = svd(Xsnap, full_matrices=False)
            r_avail = int(np.sum(S > rank_tol * (S[0] if S.size else 1.0)))
            if r_avail == 0:
                continue

            if explained_variance_threshold is not None:
                energy = S[:r_avail] ** 2
                cum = np.cumsum(energy) / (energy.sum() + 1e-12)
                r = min(int(np.searchsorted(cum, explained_variance_threshold) + 1), r_avail)
            else:
                cap = max_rank if max_rank is not None else default_cap
                r = min(r_avail, cap)
            if r == 0:
                continue

            Ur, Sr, Vtr = U[:, :r], S[:r], Vt[:r, :]
            filt = Sr / (Sr ** 2 + ridge)
            W_l = (DX @ Vtr.T) * filt[None, :]

            if verbose:
                # Since Xsnap = U S V^T, Ur^T Xsnap = diag(Sr) Vtr.
                DX_pred = W_l @ (Sr[:, None] * Vtr)
                fit_r2.append(1.0 - norm(DX - DX_pred) ** 2 / (norm(DX) ** 2 + 1e-12))

            W_blocks.append(W_l)
            U_blocks.append(Ur)
            ranks.append(r)

        # ---- Geometric synthesis: (sum D_l P_l) (sum P_l + eps I)^{-1} ----
        if not W_blocks:
            return np.zeros((G, G), dtype=np.float64)

        Wcat = np.concatenate(W_blocks, axis=1)
        Ucat = np.concatenate(U_blocks, axis=1)
        sum_AP = Wcat @ Ucat.T
        sum_P = Ucat @ Ucat.T

        if eps_fuse > 0:
            sum_P.flat[:: G + 1] += eps_fuse
            D_fused = np.linalg.solve(sum_P, sum_AP.T).T
        else:
            D_fused = sum_AP @ np.linalg.pinv(sum_P, rcond=1e-10)

        if verbose:
            self._print_summary(D_fused, L, G, ranks, fit_r2)

        return D_fused

    @staticmethod
    def _print_summary(D_fused: np.ndarray, L: int, G: int, ranks: list[int], fit_r2: list[float]) -> None:
        fr = np.linalg.matrix_rank(D_fused, tol=1e-6)
        ra = np.asarray(ranks, dtype=int)
        fr2 = np.asarray(fit_r2, dtype=float)

        print(f"  fused over {L} trajectories; rank(D_fused)={fr} (G={G})")
        rmin, rmax = int(ra.min()), int(ra.max())
        counts = np.bincount(ra, minlength=rmax + 1)
        total = counts.sum()
        bar_max = max(int(counts.max()), 1)
        print("  per-trajectory rank histogram:")
        for r_val in range(rmin, rmax + 1):
            c = int(counts[r_val])
            bar = "#" * int(40 * c / bar_max)
            print(f"    r={r_val:>3}: {c:>5} ({100 * c / total:>5.1f}%) {bar}")

        print(
            f"  per-trajectory fit R^2: median={np.median(fr2):.3f} "
            f"mean={fr2.mean():.3f} "
            f"[10th={np.percentile(fr2, 10):.3f}, 90th={np.percentile(fr2, 90):.3f}]"
        )
