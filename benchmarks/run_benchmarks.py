#!/usr/bin/env python3
"""Local regression parity, real-data validation and timing receipt checks."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from generate_data import generate_parity_suite
from scipy.optimize import brentq
from scipy.special import gammaln
from scipy.stats import chi2, norm, rankdata, ttest_ind
from scipy.stats import f as f_dist

REPO_ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = REPO_ROOT / "target" / "release" / "rddiag"
RESULTS_PATH = REPO_ROOT / "benchmarks" / "results.json"


def _solve_wls(des: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xt_w = des.T * w
    inv = np.linalg.inv(xt_w @ des)
    beta = inv @ (xt_w @ y)
    resid = y - des @ beta
    return beta, inv, resid


def py_ref_rddensity(cfg: dict) -> dict:
    x = np.sort(np.asarray(cfg["x"], dtype=np.float64))
    n = len(x)
    c = float(cfg["cutoff"])
    hl = float(cfg["h_left"])
    hr = float(cfg["h_right"])
    p = int(cfg["p"])
    q = int(cfg["q"])
    edf = np.arange(1, n + 1, dtype=np.float64) / n

    def fit_side(h: float, order: int, is_right: bool) -> tuple[float, float, np.ndarray]:
        mask = (x >= c) & (x <= c + h) if is_right else (x < c) & (x >= c - h)
        u = (x[mask] - c) / h
        w = (1.0 - np.abs(u)) / h
        des = np.column_stack([u**k for k in range(order + 1)])
        beta, inv, resid = _solve_wls(des, edf[mask], w)
        f_hat = float(beta[1] / h)
        alpha = np.zeros(n, dtype=np.float64)
        alpha[mask] = ((des @ (inv[1, :] / h)) * w)
        z = np.cumsum(alpha[::-1])[::-1]
        rterm = np.zeros(n, dtype=np.float64)
        rterm[mask] = alpha[mask] * resid
        psi = z + n * rterm
        psi -= np.mean(psi)
        se_jk = float(np.sqrt(np.sum(psi**2) / (n * (n - 1))))
        return f_hat, se_jk, psi

    fl_p, sel_p, _ = fit_side(hl, p, False)
    fr_p, ser_p, _ = fit_side(hr, p, True)
    fl_q, _, psil_q = fit_side(hl, q, False)
    fr_q, _, psir_q = fit_side(hr, q, True)
    diff_q = fr_q - fl_q
    psi_d = psir_q - psil_q
    psi_d -= np.mean(psi_d)
    se_diff = float(np.sqrt(np.sum(psi_d**2) / (n * (n - 1))))
    t_stat = diff_q / se_diff
    p_val = float(2.0 * (norm.sf(abs(t_stat))))
    return {
        "f_left": fl_p,
        "f_right": fr_p,
        "se_left": sel_p,
        "se_right": ser_p,
        "diff_q": diff_q,
        "se_diff_q": se_diff,
        "t_stat": t_stat,
        "p_value": p_val,
    }


def py_ref_mccrary(cfg: dict) -> dict:
    x = np.asarray(cfg["x"], dtype=np.float64)
    n = len(x)
    c = float(cfg["cutoff"])
    b = float(cfg["binwidth"])
    h = float(cfg["bandwidth"])
    min_x, max_x = float(np.min(x)), float(np.max(x))
    nl = max(2, math.ceil((c - min_x) / b))
    nr = max(2, math.ceil((max_x - c) / b) + 1)

    xl = x[x < c]
    xr = x[x >= c]
    jl = np.minimum(np.ceil((c - xl) / b).astype(np.int64)-1, nl - 1)
    jr = np.minimum(np.floor((xr - c) / b).astype(np.int64), nr - 1)
    cl = np.bincount(jl, minlength=nl) / (n * b)
    cr = np.bincount(jr, minlength=nr) / (n * b)
    mid_l = c - (np.arange(nl) + 0.5) * b
    mid_r = c + (np.arange(nr) + 0.5) * b

    def fit_ll(mids: np.ndarray, ys: np.ndarray) -> float:
        u = (mids - c) / h
        w = np.maximum(0.0, 1.0 - np.abs(u))
        m = w > 0
        des = np.column_stack([np.ones(np.sum(m)), u[m]])
        beta, _, _ = _solve_wls(des, ys[m], w[m])
        return float(beta[0])

    fl = fit_ll(mid_l, cl)
    fr = fit_ll(mid_r, cr)
    theta = math.log(fr) - math.log(fl)
    se = math.sqrt((24.0 / (5.0 * n * h)) * (1.0 / fl + 1.0 / fr))
    z_stat = theta / se
    p_val = float(2.0 * (norm.sf(abs(z_stat))))
    return {"f_left": fl, "f_right": fr, "theta": theta, "se": se, "z_stat": z_stat, "p_value": p_val}


def py_ref_rdpower(cfg: dict) -> dict:
    tau = float(cfg["tau"])
    tau_null = float(cfg["tau_null"])
    alpha = float(cfg["alpha"])
    tp = float(cfg["target_power"])
    se_rbc = float(cfg["se_rbc"])
    se_conv = float(cfg["se_conv"])
    bias = float(cfg["bias"])
    z_crit = float(norm.ppf(1.0 - 0.5 * alpha))

    def gpow(delta: float, se: float) -> float:
        mu = delta / se
        return float((norm.sf(z_crit - mu)) + norm.cdf(-z_crit - mu))

    pow_rbc = gpow(tau - tau_null, se_rbc)
    pow_conv = gpow(tau - tau_null + bias, se_conv)
    mde = float(brentq(lambda d: gpow(d, se_rbc) - tp, 0.0, 20.0 * se_rbc))
    return {"power_rbc": pow_rbc, "power_conv": pow_conv, "mde_rbc": mde}


def py_ref_rdsampsi(cfg: dict) -> dict:
    delta = abs(float(cfg["tau"]) - float(cfg["tau_null"]))
    alpha = float(cfg["alpha"])
    tp = float(cfg["target_power"])
    p = int(cfg["p"])
    n_ref = int(cfg["n_ref"])
    se_ref = float(cfg["se_ref"])
    deff = 1.0 + (float(cfg["cluster_size"]) - 1.0) * float(cfg["icc"])
    z_crit = float(norm.ppf(1.0 - 0.5 * alpha))
    exp_half = (p + 1) / (2 * p + 3)

    def pow_n(nv: float) -> float:
        se = se_ref * math.sqrt(deff) * ((n_ref / nv) ** exp_half)
        mu = delta / se
        return float((norm.sf(z_crit - mu)) + norm.cdf(-z_crit - mu))

    n_cont = float(brentq(lambda nv: pow_n(nv) - tp, 2.0, 1e9))
    n_star = max(4, math.ceil(n_cont))
    while n_star > 4 and pow_n(n_star - 1) >= tp:
        n_star -= 1
    while pow_n(n_star) < tp:
        n_star += 1
    return {"n_total": n_star, "achieved_power": pow_n(n_star)}


def py_ref_rdwinselect(cfg: dict) -> dict:
    x = np.asarray(cfg["x"], dtype=np.float64)
    covs = np.asarray(cfg["covs"], dtype=np.float64)  # shape (M, N)
    c = float(cfg["cutoff"])
    level = float(cfg["level"])
    rows = []
    for w in cfg["windows"]:
        mask = (x >= c - w) & (x <= c + w)
        d = x[mask] >= c
        zw = covs[:, mask]
        n1 = int(np.sum(d))
        n0 = int(np.sum(~d))
        m = zw.shape[0]
        nw = zw.shape[1]
        z1 = zw[:, d]
        z0 = zw[:, ~d]
        diff = np.mean(z1, axis=1) - np.mean(z0, axis=1)
        s_pool = (
            (z1 - np.mean(z1, axis=1, keepdims=True)) @ (z1 - np.mean(z1, axis=1, keepdims=True)).T
            + (z0 - np.mean(z0, axis=1, keepdims=True)) @ (z0 - np.mean(z0, axis=1, keepdims=True)).T
        ) / (nw - 2)
        t2 = float((n0 * n1 / nw) * (diff @ np.linalg.inv(s_pool) @ diff))
        f_stat = ((nw - m - 1) / (m * (nw - 2))) * t2
        t2_p = float(f_dist.sf(f_stat, m, nw - m - 1))
        min_p = 1.0
        for j in range(m):
            pj = float(ttest_ind(z1[j], z0[j], equal_var=False).pvalue)
            min_p = min(min_p, pj)
        rows.append({"w": w, "min_p_value": min_p, "hotelling_t2": t2, "hotelling_p": t2_p})
    sel_idx = 0
    for idx, r in enumerate(rows):
        if r["min_p_value"] >= level:
            sel_idx = idx
        else:
            break
    return {"selected_w": rows[sel_idx]["w"], "rows": rows}


def _ln_comb(n: int, k: int) -> float:
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def py_ref_rdsensitivity(cfg: dict) -> dict:
    x = np.asarray(cfg["x"], dtype=np.float64)
    y = np.asarray(cfg["y"], dtype=np.float64)
    c = float(cfg["cutoff"])
    rows = []
    for w in cfg["windows"]:
        mask = (x >= c - w) & (x <= c + w)
        yw = y[mask]
        dw = x[mask] >= c
        scores = rankdata(yw, method="average")
        t_obs = float(np.sum(scores[dw]))
        q = np.sort(scores)
        n = len(q)
        m = int(np.sum(dw))

        def eval_k(
            k: int,
            gamma: float,
            n_obs: int = n,
            q_arr: np.ndarray = q,
            m_tr: int = m,
        ) -> tuple[float, float]:
            n0 = n_obs - k
            q0, q1 = q_arr[:n0], q_arr[n0:]
            mu0, mu1 = float(np.mean(q0)), float(np.mean(q1))
            s0 = float(np.var(q0, ddof=1)) if n0 > 1 else 0.0
            s1 = float(np.var(q1, ddof=1)) if k > 1 else 0.0
            j_min = max(0, m_tr + k - n_obs)
            j_max = min(m_tr, k)
            js = np.arange(j_min, j_max + 1, dtype=np.int64)
            lw = np.array([
                _ln_comb(k, int(j)) + _ln_comb(n_obs - k, m_tr - int(j)) + j * math.log(gamma)
                for j in js
            ])
            lw -= np.max(lw)
            w_p = np.exp(lw)
            w_p /= np.sum(w_p)
            em1 = float(np.sum(js * w_p))
            em1_sq = float(np.sum((js**2) * w_p))
            vm1 = max(0.0, em1_sq - em1**2)
            exp_t = m_tr * mu0 + em1 * (mu1 - mu0)
            f1 = (k * em1 - em1_sq) / k
            em0 = m_tr - em1
            em0_sq = m_tr**2 - 2.0 * m_tr * em1 + em1_sq
            f0 = (n0 * em0 - em0_sq) / n0
            var_t = ((mu1 - mu0) ** 2) * vm1 + f1 * s1 + f0 * s0
            return exp_t, math.sqrt(max(1e-12, var_t))

        for gamma in cfg["gammas"]:
            if abs(gamma - 1.0) < 1e-12:
                mu, sd = eval_k(1, 1.0)
                p = float(2.0 * (norm.sf(abs((t_obs - mu) / sd))))
                rows.append({"p_lower": p, "p_upper": p})
            else:
                mu_base, _ = eval_k(1, 1.0)
                pos = t_obs >= mu_base
                max_p, min_p = 0.0, 1.0
                for k in range(1, n):
                    mh, sh = eval_k(k, gamma)
                    ml, sl = eval_k(k, 1.0 / gamma)
                    if pos:
                        ph = float(norm.sf((t_obs - mh) / sh))
                        pl = float(norm.sf((t_obs - ml) / sl))
                    else:
                        ph = float(norm.cdf((t_obs - ml) / sl))
                        pl = float(norm.cdf((t_obs - mh) / sh))
                    max_p = max(max_p, ph)
                    min_p = min(min_p, pl)
                rows.append({"p_lower": min(1.0, 2.0 * min_p), "p_upper": min(1.0, 2.0 * max_p)})
    return {"rows": rows}


def py_ref_rdrandinf(cfg: dict) -> dict:
    x = np.asarray(cfg["x"], dtype=np.float64)
    y = np.asarray(cfg["y"], dtype=np.float64)
    c = float(cfg.get("cutoff", 0.0))
    wl = float(cfg.get("w_left", -0.5))
    wr = float(cfg.get("w_right", 0.5))
    alpha = float(cfg.get("alpha", 0.05))
    mask = (x >= wl) & (x <= wr)
    xw = x[mask]
    yw = y[mask]
    dw = xw >= c
    nw = len(yw)
    n1 = int(np.sum(dw))
    n0 = nw - n1

    combs = list(itertools.combinations(range(nw), n1))
    perm_masks = np.zeros((len(combs), nw), dtype=bool)
    for idx_c, combo in enumerate(combs):
        perm_masks[idx_c, list(combo)] = True

    def eval_wilcoxon(y_shift: np.ndarray, tr_mask: np.ndarray) -> float:
        ranks = rankdata(y_shift, method="average")
        return float(np.sum(ranks[tr_mask]) - 0.5 * n1 * (nw + 1))

    obs_stat = eval_wilcoxon(yw, dw)

    def p_val_tau0(tau0: float) -> float:
        y_shift = yw - tau0 * dw.astype(np.float64)
        ranks = rankdata(y_shift, method="average")
        t_obs = float(np.sum(ranks[dw]) - 0.5 * n1 * (nw + 1))
        t_perms = perm_masks @ ranks - 0.5 * n1 * (nw + 1)
        return float(np.mean(np.abs(t_perms) >= abs(t_obs) - 1e-13))

    p_two = p_val_tau0(0.0)
    sd_w = math.sqrt(n1 * n0 * (nw + 1) / 12.0)
    p_asymp = float(2.0 * (norm.sf(abs(obs_stat / sd_w))))

    y1 = np.sort(yw[dw])
    y0 = np.sort(yw[~dw])
    hl = float(np.median((y1[:, None] - y0[None, :]).ravel()))
    sd_pool = math.sqrt(float(np.var(y1, ddof=1) + np.var(y0, ddof=1)))
    se_approx = sd_pool / max(1.0, math.sqrt(min(n0, n1)))
    step = max(sd_pool * 0.25, float(norm.ppf(1.0 - 0.5 * alpha)) * se_approx * 2.5)

    lo_out = hl - step
    for _ in range(24):
        if p_val_tau0(lo_out) < alpha:
            break
        lo_out -= step
    a_lo, b_lo = lo_out, hl
    for _ in range(32):
        mid = 0.5 * (a_lo + b_lo)
        if p_val_tau0(mid) >= alpha:
            b_lo = mid
        else:
            a_lo = mid

    hi_out = hl + step
    for _ in range(24):
        if p_val_tau0(hi_out) < alpha:
            break
        hi_out += step
    a_hi, b_hi = hl, hi_out
    for _ in range(32):
        mid = 0.5 * (a_hi + b_hi)
        if p_val_tau0(mid) >= alpha:
            a_hi = mid
        else:
            b_hi = mid

    return {
        "obs_stat": obs_stat,
        "p_value_two_sided": p_two,
        "p_value_asymp": p_asymp,
        "hl_estimate": hl,
        "ci_low": b_lo,
        "ci_high": a_hi,
    }


def _py_local_poly_rd(
    x: np.ndarray, y: np.ndarray, c: float, h: float, b: float, p: int = 1, alpha: float = 0.05
) -> dict:
    def side_fit(xs: np.ndarray, orig_idx: np.ndarray, ys: np.ndarray, bw: float, order: int) -> dict:
        u = (xs - c) / bw
        w = np.maximum(0.0, 1.0 - np.abs(u)) / bw
        m = w > 0
        xm = u[m]
        ym = ys[m]
        wm = w[m]
        idx_m = orig_idx[m]
        des = np.column_stack([xm**j for j in range(order + 1)])
        beta_s, inv, resid = _solve_wls(des, ym, wm)
        beta = np.array([beta_s[j] / (bw**j) for j in range(order + 1)])
        inf0 = (des @ inv[0, :]) * wm * resid
        inf_hi = ((des @ inv[order, :]) / (bw**order)) * wm * resid
        dof = len(xm) / (len(xm) - (order + 1))
        var0 = float(dof * np.sum(inf0**2))
        return {
            "beta": beta,
            "var0": var0,
            "dx": xm * bw,
            "idx": idx_m,
            "inf0": inf0,
            "inf_hi": inf_hi,
            "dof_sqrt": math.sqrt(dof),
        }

    idx_all = np.arange(len(x))
    lm = x < c
    rm = x >= c
    lp = side_fit(x[lm], idx_all[lm], y[lm], h, p)
    rp = side_fit(x[rm], idx_all[rm], y[rm], h, p)
    lq = side_fit(x[lm], idx_all[lm], y[lm], b, p + 1)
    rq = side_fit(x[rm], idx_all[rm], y[rm], b, p + 1)

    def side_bias_weight(dx: np.ndarray) -> float:
        u = dx / h
        w = np.maximum(0.0, 1.0 - np.abs(u)) / h
        des = np.column_stack([u**j for j in range(p + 1)])
        g_inv = np.linalg.inv((des.T * w) @ des)
        mq = (des.T * w) @ (dx ** (p + 1))
        return float(g_inv[0, :] @ mq)

    bwl = side_bias_weight(lp["dx"])
    bwr = side_bias_weight(rp["dx"])
    bias_l = bwl * float(lq["beta"][p + 1])
    bias_r = bwr * float(rq["beta"][p + 1])
    tau_conv = float(rp["beta"][0] - lp["beta"][0])
    se_conv = math.sqrt(lp["var0"] + rp["var0"])
    tau_rbc = float((rp["beta"][0] - bias_r) - (lp["beta"][0] - bias_l))

    def side_rbc_var(sp: dict, sq: dict, bw_w: float) -> float:
        psi = np.zeros(len(x), dtype=np.float64)
        psi[sp["idx"]] += sp["dof_sqrt"] * sp["inf0"]
        psi[sq["idx"]] -= bw_w * sq["dof_sqrt"] * sq["inf_hi"]
        return float(np.sum(psi**2))

    se_rbc = math.sqrt(side_rbc_var(lp, lq, bwl) + side_rbc_var(rp, rq, bwr))
    p_val_rbc = float(2.0 * (norm.sf(abs(tau_rbc / se_rbc))))
    z_crit = float(norm.ppf(1.0 - 0.5 * alpha))
    return {
        "tau_conv": tau_conv,
        "se_conv": se_conv,
        "tau_rbc": tau_rbc,
        "se_rbc": se_rbc,
        "p_value_rbc": p_val_rbc,
        "ci_low_rbc": tau_rbc - z_crit * se_rbc,
        "ci_high_rbc": tau_rbc + z_crit * se_rbc,
    }


def py_ref_rdmc(cfg: dict) -> dict:
    x = np.asarray(cfg["x"], dtype=np.float64)
    y = np.asarray(cfg["y"], dtype=np.float64)
    cid = np.asarray(cfg["cutoff_id"], dtype=np.int64)
    cutoffs = cfg["cutoffs"]
    h_list = cfg["h_list"]
    b_list = cfg["b_list"]
    p = int(cfg["p"])
    res = []
    for m, (cm, hm, bm) in enumerate(zip(cutoffs, h_list, b_list)):
        mask = cid == m
        res.append(_py_local_poly_rd(x[mask], y[mask], float(cm), float(hm), float(bm), p))
    ivs = np.array([1.0 / (r["se_rbc"] ** 2) for r in res])
    taus = np.array([r["tau_rbc"] for r in res])
    tau_ivw = float(np.sum(ivs * taus) / np.sum(ivs))
    se_ivw = math.sqrt(1.0 / float(np.sum(ivs)))
    het_q = float(np.sum(ivs * ((taus - tau_ivw) ** 2)))
    het_p = float(chi2.sf(het_q, len(res) - 1))
    return {
        "by_cutoff": res,
        "tau_ivw": tau_ivw,
        "se_ivw": se_ivw,
        "heterogeneity_q": het_q,
        "heterogeneity_p_value": het_p,
    }


def py_ref_rdms(cfg: dict) -> dict:
    s1 = np.asarray(cfg["s1"], dtype=np.float64)
    s2 = np.asarray(cfg["s2"], dtype=np.float64)
    y = np.asarray(cfg["y"], dtype=np.float64)
    tr = np.asarray(cfg["treated"], dtype=bool)
    bnd = np.asarray(cfg["boundary"], dtype=np.float64)
    h = float(cfg["h"])
    b = float(cfg["b"])
    p = int(cfg["p"])
    ax = bnd[:-1, 0]
    ay = bnd[:-1, 1]
    vx = bnd[1:, 0] - ax
    vy = bnd[1:, 1] - ay
    len2 = vx**2 + vy**2
    wx = s1[:, None] - ax[None, :]
    wy = s2[:, None] - ay[None, :]
    t = np.clip((wx * vx[None, :] + wy * vy[None, :]) / len2[None, :], 0.0, 1.0)
    qx = ax[None, :] + t * vx[None, :]
    qy = ay[None, :] + t * vy[None, :]
    d2 = (s1[:, None] - qx) ** 2 + (s2[:, None] - qy) ** 2
    dists = np.sqrt(np.min(d2, axis=1))
    signed_d = np.where(tr, dists, -dists)
    pooled = _py_local_poly_rd(signed_d, y, 0.0, h, b, p)

    by_point = []
    for bx, by in cfg["eval_points"]:
        dk = np.sqrt((s1 - bx) ** 2 + (s2 - by) ** 2)
        signed_k = np.where(tr, dk, -dk)
        by_point.append(_py_local_poly_rd(signed_k, y, 0.0, h, b, p))
    return {"signed_distances": signed_d, "pooled": pooled, "by_point": by_point}


def py_ref_suite(payload: dict, include_exact_randinf: bool = True) -> dict:
    out = {
        "rddensity": py_ref_rddensity(payload["rddensity"]),
        "mccrary": py_ref_mccrary(payload["mccrary"]),
        "rdpower": py_ref_rdpower(payload["rdpower"]),
        "rdsampsi": py_ref_rdsampsi(payload["rdsampsi"]),
        "rdwinselect": py_ref_rdwinselect(payload["rdwinselect"]),
        "rdsensitivity": py_ref_rdsensitivity(payload["rdsensitivity"]),
        "rdmc": py_ref_rdmc(payload["rdmc"]),
        "rdms": py_ref_rdms(payload["rdms"]),
    }
    if include_exact_randinf:
        out["rdrandinf"] = py_ref_rdrandinf(payload["rdrandinf"])
    return out


def verify_parity(rust_out: dict, py_out: dict) -> dict[str, float]:
    pairs: list[tuple[str, float, float]] = []

    for k in ["f_left", "f_right", "se_left", "se_right", "diff_q", "se_diff_q", "t_stat", "p_value"]:
        pairs.append((f"rddensity.{k}", rust_out["rddensity"][k], py_out["rddensity"][k]))
    for k in ["f_left", "f_right", "theta", "se", "z_stat", "p_value"]:
        pairs.append((f"mccrary.{k}", rust_out["mccrary"][k], py_out["mccrary"][k]))
    for k in ["power_rbc", "power_conv", "mde_rbc"]:
        pairs.append((f"rdpower.{k}", rust_out["rdpower"][k], py_out["rdpower"][k]))
    pairs.append(("rdsampsi.n_total", float(rust_out["rdsampsi"]["n_total"]), float(py_out["rdsampsi"]["n_total"])))
    pairs.append(("rdsampsi.achieved_power", rust_out["rdsampsi"]["achieved_power"], py_out["rdsampsi"]["achieved_power"]))

    pairs.append(("rdwinselect.selected_w", rust_out["rdwinselect"]["selected_w"], py_out["rdwinselect"]["selected_w"]))
    for i, (rr, pr) in enumerate(zip(rust_out["rdwinselect"]["rows"], py_out["rdwinselect"]["rows"],strict=True)):
        pairs.append((f"rdwinselect.row{i}.hotelling_t2", rr["hotelling_t2"], pr["hotelling_t2"]))
        pairs.append((f"rdwinselect.row{i}.hotelling_p", rr["hotelling_p"], pr["hotelling_p"]))
        pairs.append((f"rdwinselect.row{i}.min_p_value", rr["min_p_value"], pr["min_p_value"]))

    for i, (rr, pr) in enumerate(zip(rust_out["rdsensitivity"]["rows"], py_out["rdsensitivity"]["rows"],strict=True)):
        pairs.append((f"rdsensitivity.row{i}.p_lower", rr["p_lower"], pr["p_lower"]))
        pairs.append((f"rdsensitivity.row{i}.p_upper", rr["p_upper"], pr["p_upper"]))

    for k in ["obs_stat", "p_value_two_sided", "p_value_asymp", "hl_estimate", "ci_low", "ci_high"]:
        pairs.append((f"rdrandinf.{k}", rust_out["rdrandinf"][k], py_out["rdrandinf"][k]))

    for i, (rc, pc) in enumerate(zip(rust_out["rdmc"]["by_cutoff"], py_out["rdmc"]["by_cutoff"],strict=True)):
        for k in ["tau_conv", "se_conv", "tau_rbc", "se_rbc", "p_value_rbc", "ci_low_rbc", "ci_high_rbc"]:
            pairs.append((f"rdmc.c{i}.{k}", rc["rd"][k], pc[k]))
    for k in ["tau_ivw", "se_ivw", "heterogeneity_q", "heterogeneity_p_value"]:
        pairs.append((f"rdmc.{k}", rust_out["rdmc"][k], py_out["rdmc"][k]))

    for k in ["tau_conv", "se_conv", "tau_rbc", "se_rbc", "p_value_rbc", "ci_low_rbc", "ci_high_rbc"]:
        pairs.append((f"rdms.pooled.{k}", rust_out["rdms"]["pooled_boundary"][k], py_out["rdms"]["pooled"][k]))
    for i, (rp, pp) in enumerate(zip(rust_out["rdms"]["by_point"], py_out["rdms"]["by_point"],strict=True)):
        for k in ["tau_conv", "se_conv", "tau_rbc", "se_rbc", "p_value_rbc", "ci_low_rbc", "ci_high_rbc"]:
            pairs.append((f"rdms.pt{i}.{k}", rp["rd"][k], pp[k]))
    sd_diff = float(np.max(np.abs(np.asarray(rust_out["rdms"]["signed_distances"]) - py_out["rdms"]["signed_distances"])))
    pairs.append(("rdms.signed_distances_max", sd_diff, 0.0))

    max_abs = 0.0
    max_rel = 0.0
    worst_name = ""
    for name, a, b in pairs:
        assert math.isfinite(a) and math.isfinite(b), name
        ad = abs(a - b)
        rd = ad / max(abs(b), 1e-15)
        if ad > max_abs:
            max_abs = ad
            worst_name = name
        max_rel = max(max_rel, rd)

    if max_abs > 1e-10:
        raise RuntimeError(f"Parity tolerance violated on {worst_name}: max_abs={max_abs} > 1e-10")

    if max_rel > 1e-10:
        raise RuntimeError(f"Relative tolerance violated: max_rel={max_rel}")
    return {"max_abs_diff": max_abs, "max_rel_diff": max_rel}


def senate():
    path = REPO_ROOT / "data/senate.csv"
    data = np.genfromtxt(path, delimiter=",", names=True)
    assert len(data) == 1390 and len(data.dtype.names) == 5
    x = data["margin"]
    y = data["vote"]
    complete = np.isfinite(y)
    assert complete.sum() == 1297
    active = complete & (np.abs(x) < 15)
    u = x[active] / 15
    d = u >= 0
    w = np.sqrt(1 - np.abs(u))
    design = np.column_stack((np.ones(len(u)), d, u, d * u)) * w[:, None]
    inverse = np.linalg.pinv(design)
    coef = inverse @ (y[active] * w)
    res = y[active] * w - design @ coef
    hat = design @ inverse
    scores = inverse[1] * res
    n = len(u)
    ses = {
        "hc0": np.linalg.norm(scores),
        "hc1": np.linalg.norm(scores) * math.sqrt(n / (n - 4)),
    }
    for power in (1, 2):
        ses[f"hc{power + 1}"] = np.linalg.norm(
            scores / (1 - np.diag(hat)) ** (power / 2)
        )
    ids = data["year"][active]
    groups = np.unique(ids)
    g = len(groups)
    ss = np.zeros(3)
    for group in groups:
        mask = ids == group
        values, vectors = np.linalg.eigh(np.eye(mask.sum()) - hat[np.ix_(mask, mask)])
        for i in range(3):
            adjusted = vectors @ ((vectors.T @ res[mask]) / values ** (i / 2))
            ss[i] += (inverse[1, mask] @ adjusted) ** 2
    ss *= np.array([g / (g - 1) * (n - 1) / (n - 4), 1, (g - 1) / g])
    ses.update({f"crv{i + 1}": math.sqrt(v) for i, v in enumerate(ss)})
    ordered = np.zeros(complete.sum())
    ordered[active[complete]] = scores
    ses["hac"] = math.sqrt(
        ordered @ ordered
        + 2 * sum((1 - i / 4) * (ordered[i:] @ ordered[:-i]) for i in range(1, 4))
    )

    def invoke(command, **options):
        return json.loads(
            subprocess.check_output(
                [
                    RUST_BIN,
                    command,
                    "-i",
                    path,
                    "--options",
                    json.dumps(dict(x="margin", **options)),
                ]
            )
        )

    estimates = {}
    for method, se in ses.items():
        extra = (
            {"cluster": "year"}
            if method.startswith("crv")
            else {"lags": 3}
            if method == "hac"
            else {}
        )
        fit = invoke("linear", y="vote", h=15, vce=method, **extra)
        assert (fit["n_left"], fit["n_right"], fit["dropped"]) == (
            (~d).sum(),
            d.sum(),
            (~complete).sum(),
        )
        assert abs(fit["jump"] - coef[1]) < 1e-10
        assert abs(fit["se"] - se) < 1e-10, (method, fit["se"], se)
        estimates[method] = fit["se"]
    boot = invoke("linear", y="vote", h=15, vce="bootstrap", reps=999, seed=1)
    assert boot == invoke("linear", y="vote", h=15, vce="bootstrap", reps=999, seed=1)
    assert boot["se"] > 0
    density = invoke("rddensity", h_left=15, h_right=15, vce="loo")

    # Compare the suffix update with literal leave-one-out EDF refits.
    def density_jump(values, restricted):
        cdf = np.searchsorted(np.sort(values), values, side="right") / len(values)
        mask = np.abs(values) < 15
        score = values[mask]
        weights = np.sqrt(1 - np.abs(score) / 15)
        right = score >= 0
        if restricted:
            matrix = np.column_stack(
                (
                    np.ones(len(score)),
                    score * (~right),
                    score * right,
                    score**2,
                    score**3,
                )
            )
            beta = np.linalg.lstsq(
                matrix * weights[:, None], cdf[mask] * weights, rcond=None
            )[0]
            return beta[2] - beta[1]

        def slope(side):
            return np.polynomial.polynomial.polyfit(
                score[side], cdf[mask][side], 3, w=weights[side]
            )[1]

        return slope(right) - slope(~right)

    for restricted in (False, True):
        actual = (
            invoke(
                "rddensity", h_left=15, h_right=15, vce="loo", fit_select="restricted"
            )
            if restricted
            else density
        )
        assert abs(density_jump(x, restricted) - actual["diff_q"]) < 1e-10
        deleted = np.array(
            [density_jump(np.delete(x, i), restricted) for i in range(len(x))]
        )
        assert abs(deleted.std() * np.sqrt(len(x) - 1) - actual["se_diff_q"]) < 1e-10
    mc = invoke("mccrary", binwidth=1, bandwidth=15)
    mc_ref = py_ref_mccrary({"x": x, "cutoff": 0, "binwidth": 1, "bandwidth": 15})
    for key in mc_ref:
        assert abs(mc[key] - mc_ref[key]) < 1e-10, key
    ri = invoke("rdrandinf", y="vote", w_left=-0.25, w_right=0.25, compute_ci=False)
    from scipy.stats import permutation_test

    left = y[complete & (x < 0) & (x >= -0.25)]
    right = y[complete & (x >= 0) & (x <= 0.25)]
    ref = permutation_test(
        (right, left),
        lambda a, b: abs(a.mean() - b.mean()),
        alternative="greater",
        n_resamples=np.inf,
    )
    assert ri["used_exact"] and ri["permutations_used"] == math.comb(
        len(left) + len(right), len(left)
    )
    assert abs(ref.pvalue - ri["p_value_two_sided"]) < 1e-10
    assert abs(right.mean() - left.mean() - ri["obs_stat"]) < 1e-10
    power = invoke("rdpower", y="vote", h=15, b=15, tau=5)
    sample = invoke("rdsampsi", y="vote", h=15, b=15, tau=5)
    assert sample["n_ref"] == n and sample["se_ref"] == power["se_rbc"]
    assert sample["n_left"] + sample["n_right"] == sample["n_total"]

    def probability(size, delta):
        mu = delta / (sample["se_ref"] * math.sqrt(n / size))
        z = norm.isf(0.025)
        return norm.sf(z - mu) + norm.sf(z + mu)

    assert abs(probability(n, 5) - power["power_rbc"]) < 1e-10
    assert abs(probability(n, power["mde_rbc"]) - 0.8) < 1e-10
    required = sample["n_total"]
    assert probability(required - 1, 5) < 0.8 <= probability(required, 5)
    assert abs(probability(required, 5) - sample["achieved_power"]) < 1e-10
    return {
        "power": power,
        "sample_size": sample,
        "jump": fit["jump"],
        "se": estimates,
        "bootstrap": boot["se"],
        "left": fit["n_left"],
        "right": fit["n_right"],
        "density": density,
        "mc": mc,
        "randomization": ri,
    }


def tables(receipt):
    findings = receipt["senate"]
    rows = [
        "| Senate diagnostic | Left / right | Estimate | SE | Two-sided p |",
        "|---|---:|---:|---:|---:|",
    ]
    jump = findings["jump"]
    se = findings["se"]["hc0"]
    rows.append(
        f"| Vote jump, percentage points | {findings['left']} / {findings['right']} | {jump:.6f} | {se:.6f} | {2 * norm.sf(abs(jump / se)):.6g} |"
    )
    dens = findings["density"]
    mc = findings["mc"]
    ri = findings["randomization"]
    rows.append(
        f"| Cubic density difference per margin point | {dens['n_eff_left']} / {dens['n_eff_right']} | {dens['diff_q']:.6f} | {dens['se_diff_q']:.6f} | {dens['p_value']:.6g} |"
    )
    rows.append(
        f"| McCrary log density ratio | {mc['n_bins_left']} / {mc['n_bins_right']} bins overall | {mc['theta']:.6f} | {mc['se']:.6f} | {mc['p_value']:.6g} |"
    )
    rows.append(
        f"| Fisher mean difference, percentage points | {ri['n_left']} / {ri['n_right']} | {ri['obs_stat']:.6f} | n/a | {ri['p_value_two_sided']:.6g} |"
    )
    timing = [
        "| Engine | Compute ms | Wall ms | Compute / Rust | Absolute jump error | Absolute SE error |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, engine in receipt["engines"].items():
        errors = engine["abs_diff"]
        timing.append(
            f"| {name} | {engine['compute_ms']:.6f} | {engine['wall_ms']:.3f} | {engine['ratio']:.2f}× | {errors['jump']:.3e} | {errors['hc0']:.3e} |"
        )
    return "\n".join(rows), "\n".join(timing)


def check_receipt():
    from measure import digest, pairs

    receipt = json.loads(RESULTS_PATH.read_text())
    assert 0 <= receipt["fixture_parity"]["max_abs_diff"] <= 1e-10
    assert 0 <= receipt["fixture_parity"]["max_rel_diff"] <= 1e-10
    manifest = (REPO_ROOT / "data/MANIFEST.md").read_text()
    for name in ("senate.csv", "ff49.csv.gz"):
        checksum = digest(REPO_ROOT / "data" / name)
        assert receipt["data"][name] == checksum and checksum in manifest
    engines = receipt["engines"]
    assert set(engines) == {
        "Rust",
        "Clang",
        "NumPy",
        "R",
        "Stata regress",
        "Stata rdrobust",
    }
    ref = engines["Rust"]["runs"][0]
    for engine in engines.values():
        runs = engine["runs"]
        assert len(runs) >= 7
        for key in ("compute_ms", "wall_ms"):
            assert all(math.isfinite(r[key]) and r[key] > 0 for r in runs)
            assert statistics.median(r[key] for r in runs) == engine[key]
        assert engine["ratio"] == engine["compute_ms"] / engines["Rust"]["compute_ms"]
        assert all(
            r["active"] == ref["active"] and r["compute_ms"] <= r["wall_ms"]
            for r in runs
        )
        for key in ("jump", "hc0"):
            errors = [abs(r[key] - ref[key]) for r in runs]
            assert (
                all(v <= 1e-10 for v in errors)
                and max(errors) == engine["abs_diff"][key]
            )
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "pairs.csv"
        assert pairs(path) == receipt["workload"]
        raw = subprocess.check_output(
            [RUST_BIN.parent / "examples/kernel", path, str(receipt["workload"]["h"])],
            text=True,
        )
        _, jump, se, n = map(float, raw.split())
        assert (
            n == ref["active"]
            and abs(jump - ref["jump"]) < 1e-10
            and abs(se - ref["hc0"]) < 1e-10
        )

    def compare(a, b):
        if isinstance(a, dict):
            assert a.keys() == b.keys()
            for key, value in a.items():
                compare(value, b[key])
        elif isinstance(a, list):
            for x, y in zip(a, b, strict=True):
                compare(x, y)
        elif isinstance(a, float):
            assert abs(a - b) < 1e-10, (a, b)
        else:
            assert a == b

    compare(senate(), receipt["senate"])
    for table in tables(receipt):
        assert table in (REPO_ROOT / "README.md").read_text()
    print("Empirical results, checksums, timings, parity and README agree.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parity and scale benchmarks for rddiag-rs"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify parity and timing without modifying results.json",
    )
    parser.parse_args()

    if not RUST_BIN.exists() or not (RUST_BIN.parent / "examples/kernel").exists():
        subprocess.run(
            ["cargo", "build", "--release", "--bins", "--examples"],
            cwd=REPO_ROOT,
            check=True,
        )

    print("Nine-command numerical fixture", fixture_parity())
    check_receipt()


def fixture_parity():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Parity suite (N=2,400 across all 9 subcommands)
        parity_payload = generate_parity_suite(2400, seed=20261231)
        parity_in = tmp / "parity_in.json"
        parity_in.write_text(json.dumps(parity_payload), encoding="utf-8")

        proc = subprocess.run(
            [str(RUST_BIN), "suite", "--input", str(parity_in)],
            capture_output=True,
            check=True,
            text=True,
        )
        rust_parity = json.loads(proc.stdout)
        py_parity = py_ref_suite(parity_payload)
        parity_metrics = verify_parity(rust_parity, py_parity)

        # Sanity-check rdrandinf output presence & validity
        ri = rust_parity["rdrandinf"]
        assert ri["ci_low"] is not None and ri["ci_high"] is not None
        assert ri["ci_low"] <= ri["hl_estimate"] <= ri["ci_high"]

        return parity_metrics


if __name__ == "__main__":
    main()
