"""Waddington-OT data I/O and expected-path trajectory construction.

TrajectoryBuilder(tmap_chain, A, genes)
  .build(cell_filter=None)  -> (traj (L, K, G), seed_ids)
  .center(traj)             -> (traj_c, xbar)
  .panel(traj, n_top)       -> indices of the n_top most-variable genes
  .save(path, traj_c, xbar, panel, seed_ids=None)
  TrajectoryBuilder.load(path) -> dict of cached arrays
"""
from __future__ import annotations

import glob
import os
import re
import warnings

import numpy as np
import pandas as pd

try:
    import anndata as ad
except ImportError:
    ad = None

_FLOAT_RE = re.compile(r"[-+]?\d*\.?\d+")


# ---------------------------------------------------------------------------
# Waddington-OT file readers
# ---------------------------------------------------------------------------
def read_table_auto(path: str) -> pd.DataFrame:
    """Read a whitespace/comma/tab table, auto-sniffing the separator."""
    return pd.read_csv(path, sep=None, engine="python")


def load_expression(h5ad_path: str):
    """Load an AnnData .h5ad expression matrix (cells x genes)."""
    if ad is None:
        raise ImportError("anndata is required to load .h5ad expression files.")
    A = ad.read_h5ad(h5ad_path)
    print(f"  {A.shape[0]} cells x {A.shape[1]} genes")
    return A


def load_cell_days(path: str) -> dict[str, float]:
    """Map cell_id -> day (float) from a two-column table."""
    df = read_table_auto(path)
    c0, c1 = df.columns[:2]
    return dict(zip(df[c0].astype(str), df[c1].astype(float)))


def load_id_list(path: str) -> list[str]:
    """Load one identifier per non-empty line."""
    with open(path, encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def load_gmt(path: str) -> dict[str, list[str]]:
    """Parse a GMT gene/cell-set file into {set_name: [members]}."""
    sets = {}
    with open(path, encoding="utf-8") as fh:
        for ln in fh:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name, _desc, *members = parts
            sets[name] = [m for m in members if m]
    return sets


def discover_tmaps(tmap_dir: str) -> list[tuple[float, float, str]]:
    """Discover transport-map files '*_<d0>_<d1>.*' and sort by day0."""
    chain = []
    for path in sorted(glob.glob(os.path.join(tmap_dir, "*"))):
        nums = [float(x) for x in _FLOAT_RE.findall(os.path.basename(path))]
        if len(nums) >= 2:
            chain.append((nums[-2], nums[-1], path))
    chain.sort(key=lambda item: item[0])
    return chain


def load_tmap(path: str):
    """Load a transport map as (row_ids, col_ids, dense_matrix)."""
    if path.endswith(".npz"):
        with np.load(path, allow_pickle=True) as z:
            return list(z["row_ids"]), list(z["col_ids"]), z["matrix"]
    if ad is not None:
        T = ad.read_h5ad(path)
        mat = T.X.toarray() if hasattr(T.X, "toarray") else np.asarray(T.X)
        return list(np.asarray(T.obs_names)), list(np.asarray(T.var_names)), mat
    raise ValueError(f"Unsupported transport-map format: {path}")


# ---------------------------------------------------------------------------
# Expected-path trajectory builder & cache helpers
# ---------------------------------------------------------------------------
class TrajectoryBuilder:
    """Construct expected-path trajectories by chaining optimal transport maps."""

    def __init__(self, tmap_chain, A, genes):
        self.tmap_chain = tmap_chain  # list of (day0, day1, path)
        self.A = A
        self.genes = np.asarray(genes)

    def build(self, cell_filter=None):
        """Stream transport maps to construct (traj, seed_ids) of shape (L, K, G)."""
        if not self.tmap_chain:
            raise ValueError("tmap_chain must contain at least one transport map.")

        A, genes = self.A, self.genes
        gidx = {c: i for i, c in enumerate(np.asarray(A.obs_names))}
        Xall = A.X
        G = len(genes)

        def expr_rows(ids):
            E = np.zeros((len(ids), G), dtype=np.float64)
            dest_rows, src_rows = [], []
            for r, cid in enumerate(ids):
                ii = gidx.get(cid, -1)
                if ii >= 0:
                    dest_rows.append(r)
                    src_rows.append(ii)
            if src_rows:
                sub = Xall[src_rows, :]
                sub = sub.toarray() if hasattr(sub, "toarray") else np.asarray(sub)
                E[dest_rows] = sub
            return E

        rids0, cids0, M0 = load_tmap(self.tmap_chain[0][2])
        if cell_filter is not None:
            keep = set(cell_filter)
            seed_idx = [i for i, cid in enumerate(rids0) if cid in keep]
            if not seed_idx:
                warnings.warn("cell_filter matched no day-0 cells; falling back to all cells.")
                seed_idx = list(range(len(rids0)))
        else:
            seed_idx = list(range(len(rids0)))
        seed_idx = np.asarray(seed_idx, dtype=int)

        K = len(self.tmap_chain) + 1
        L = len(seed_idx)
        seed_ids = [rids0[i] for i in seed_idx]

        traj = np.zeros((L, K, G), dtype=np.float64)
        traj[:, 0, :] = expr_rows(seed_ids)

        P = M0[seed_idx, :].astype(np.float64)
        P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
        traj[:, 1, :] = P @ expr_rows(cids0)
        prev_cids = cids0

        for k in range(1, len(self.tmap_chain)):
            rids_k, cids_k, Mk = load_tmap(self.tmap_chain[k][2])
            if not np.array_equal(prev_cids, rids_k):
                pos = {cid: idx for idx, cid in enumerate(prev_cids)}
                sel = np.array([pos.get(cid, -1) for cid in rids_k], dtype=int)
                P_new = np.zeros((L, len(rids_k)), dtype=np.float64)
                good = sel >= 0
                P_new[:, good] = P[:, sel[good]]
                P = P_new
            P = P @ Mk
            P /= np.clip(P.sum(axis=1, keepdims=True), 1e-12, None)
            traj[:, k + 1, :] = P @ expr_rows(cids_k)
            prev_cids = cids_k

        print(f"  expected-path trajectories: L={L} seeds, K={K} days, G={G}")
        return traj, seed_ids

    @staticmethod
    def center(traj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        xbar = traj.reshape(-1, traj.shape[2]).mean(axis=0)
        return traj - xbar[None, None, :], xbar

    @staticmethod
    def panel(traj: np.ndarray, n_top: int | None = None) -> np.ndarray:
        """Indices of the n_top most variable genes (all genes if None)."""
        G = traj.shape[2]
        if n_top is None or n_top >= G:
            return np.arange(G)
        var = traj.reshape(-1, G).var(axis=0)
        return np.sort(np.argsort(-var)[:n_top])

    @staticmethod
    def save(path: str, traj_c, xbar, panel, seed_ids=None) -> None:
        """Save centered trajectories and metadata to a compressed .npz archive."""
        kw = dict(traj_c=traj_c, xbar=xbar, panel=np.asarray(panel))
        if seed_ids is not None:
            kw["seed_ids"] = np.asarray(seed_ids, dtype=object)
        np.savez(path, **kw)
        print(f"  trajectory cache saved -> {path}")

    @staticmethod
    def load(path: str) -> dict:
        """Load cached trajectory arrays from a .npz file."""
        with np.load(path, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
