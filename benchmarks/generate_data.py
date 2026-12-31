#!/usr/bin/env python3
"""Deterministic synthetic dataset generator for rddiag-rs parity and scale benchmarks."""

from __future__ import annotations

import math

import numpy as np


def generate_parity_suite(n: int = 2400, seed: int = 20261231) -> dict:
    """Generates a deterministic multi-module RD diagnostics fixture."""
    rng = np.random.default_rng(seed)

    # 1. Running variable for rddensity / mccrary (mild manipulation near 0)
    x_dens = rng.normal(0.0, 1.0, n)
    shift_mask = (x_dens >= -0.3) & (x_dens < 0.0) & (rng.random(n) < 0.5)
    x_dens[shift_mask] = -x_dens[shift_mask] * 0.85

    # 2. Sharp RD data for rdpower / rdsampsi / rdrandinf / rdwinselect / rdsensitivity
    x_rd = rng.uniform(-1.5, 1.5, n)
    z1 = rng.normal(0.0, 1.0, n) + 0.6 * np.where(np.abs(x_rd) > 0.45, np.sign(x_rd), 0.0)
    z2 = rng.normal(0.0, 1.0, n) + 0.4 * np.where(np.abs(x_rd) > 0.45, np.sign(x_rd), 0.0)
    z3 = rng.normal(0.0, 1.0, n)
    d = (x_rd >= 0.0).astype(np.float64)
    y_rd = 1.2 + 0.7 * x_rd + 0.3 * z1 - 0.2 * z2 + 0.85 * d + rng.normal(0.0, 0.75, n)

    # Small window slice for exact rdrandinf (in parity mode) / MC rdrandinf (in scale mode)
    win_mask = np.abs(x_rd) <= 0.25
    if n <= 3000:
        xl_w = x_rd[(x_rd >= -0.25) & (x_rd < 0.0)][:6]
        yl_w = y_rd[(x_rd >= -0.25) & (x_rd < 0.0)][:6]
        xr_w = x_rd[(x_rd >= 0.0) & (x_rd <= 0.25)][:6]
        yr_w = y_rd[(x_rd >= 0.0) & (x_rd <= 0.25)][:6]
        x_win = np.concatenate([xl_w, xr_w])
        y_win = np.concatenate([yl_w, yr_w])
        exact_thresh = 2000
    else:
        x_win = x_rd[win_mask][:140]
        y_win = y_rd[win_mask][:140]
        exact_thresh = 200

    # 3. Multi-cutoff RD (3 cutoffs)
    cutoffs = [-1.5, 0.0, 1.5]
    taus_mc = [0.6, 1.1, 1.7]
    n_mc = max(450, n // 3)
    x_mc_list = []
    y_mc_list = []
    cid_list = []
    for m, (c, tau) in enumerate(zip(cutoffs, taus_mc)):
        xm = c + rng.uniform(-0.8, 0.8, n_mc)
        ym = 0.5 + 0.5 * (xm - c) + tau * (xm >= c) + rng.normal(0.0, 0.4, n_mc)
        x_mc_list.append(xm)
        y_mc_list.append(ym)
        cid_list.append(np.full(n_mc, m, dtype=np.int64))
    x_mc = np.concatenate(x_mc_list)
    y_mc = np.concatenate(y_mc_list)
    cid_mc = np.concatenate(cid_list)

    # 4. 2D Geographic / Multi-Score Boundary RD
    boundary = [[round(-1.0 + 0.2 * k, 4), round(0.25 * math.sin(2.0 * (-1.0 + 0.2 * k)), 6)] for k in range(11)]
    s1 = rng.uniform(-1.0, 1.0, n)
    s2 = rng.uniform(-1.0, 1.0, n)
    tr_2d = (s2 >= 0.25 * np.sin(2.0 * s1)).tolist()
    y_2d = 1.0 + 0.4 * s1 + 1.4 * np.asarray(tr_2d, dtype=np.float64) + rng.normal(0.0, 0.45, n)

    return {
        "rddensity": {
            "x": x_dens.tolist(),
            "cutoff": 0.0,
            "p": 2,
            "q": 3,
            "kernel": "triangular",
            "fit_select": "unrestricted",
            "vce": "jackknife",
            "bw_select": "comb",
            "h_left": 0.45,
            "h_right": 0.45,
            "mass_points": False,
        },
        "mccrary": {
            "x": x_dens.tolist(),
            "cutoff": 0.0,
            "binwidth": 0.05,
            "bandwidth": 0.45,
        },
        "rdpower": {
            "tau": 0.40,
            "tau_null": 0.0,
            "alpha": 0.05,
            "target_power": 0.80,
            "se_rbc": 0.135,
            "se_conv": 0.115,
            "bias": 0.025,
        },
        "rdsampsi": {
            "tau": 0.35,
            "tau_null": 0.0,
            "alpha": 0.05,
            "target_power": 0.80,
            "treated_share": 0.5,
            "bw_scaling": "mse",
            "p": 1,
            "n_ref": 600,
            "se_ref": 0.18,
            "icc": 0.05,
            "cluster_size": 5.0,
        },
        "rdrandinf": {
            "x": x_win.tolist(),
            "y": y_win.tolist(),
            "cutoff": 0.0,
            "w_left": -0.25,
            "w_right": 0.25,
            "stat": "wilcoxon",
            "reps": 400,
            "seed": 666,
            "exact_threshold": exact_thresh,
            "compute_ci": True,
        },
        "rdwinselect": {
            "x": x_rd.tolist(),
            "covs": [z1.tolist(), z2.tolist(), z3.tolist()],
            "cutoff": 0.0,
            "windows": [0.15, 0.25, 0.35, 0.44, 0.60, 0.80],
            "level": 0.15,
            "reps": 0,
        },
        "rdsensitivity": {
            "x": x_win.tolist(),
            "y": y_win.tolist(),
            "cutoff": 0.0,
            "windows": [0.25],
            "gammas": [1.0, 1.25, 1.5, 2.0, 3.0],
            "stat": "wilcoxon",
        },
        "rdmc": {
            "x": x_mc.tolist(),
            "y": y_mc.tolist(),
            "cutoffs": cutoffs,
            "cutoff_id": cid_mc.tolist(),
            "p": 1,
            "kernel": "triangular",
            "h_list": [0.4, 0.4, 0.4],
            "b_list": [0.55, 0.55, 0.55],
        },
        "rdms": {
            "s1": s1.tolist(),
            "s2": s2.tolist(),
            "y": y_2d.tolist(),
            "treated": tr_2d,
            "boundary": boundary,
            "eval_points": [[-0.5, 0.25 * math.sin(-1.0)], [0.5, 0.25 * math.sin(1.0)]],
            "metric": "euclidean",
            "p": 1,
            "kernel": "triangular",
            "h": 0.45,
            "b": 0.60,
        },
    }


def generate_scale_suite(n: int = 20000, seed: int = 20261230) -> dict:
    """Generates a deterministic large-N suite for runtime and RSS benchmarking."""
    return generate_parity_suite(n=n, seed=seed)
