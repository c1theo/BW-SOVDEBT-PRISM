"""
BW-SOVDEBT-PRISM: Institutional Sovereign Portfolio, Crisis Attribution & Spread/Conformal Metrics.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

# Four canonical 21st-century sovereign debt & rate crises (inclusive YYYY-MM windows)
SOVEREIGN_CRISES: Dict[str, Tuple[str, str]] = {
    "euro_debt_2011_12": ("2011-04", "2012-07"),
    "covid_2020": ("2020-02", "2020-04"),
    "uk_gilt_2022": ("2022-08", "2022-10"),
    "bond_bear_2022_24": ("2022-01", "2023-10"),
}


def compute_sov_portfolio_series(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    tc_bps: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Drifted-weight monthly portfolio accounting with exact gross-exposure & turnover costs.
    weights[t] is chosen strictly using information <= t-1 and earns excess_ret[t].
    """
    T, N = excess_ret.shape
    net = np.zeros(T, dtype=np.float64)
    to = np.zeros(T, dtype=np.float64)
    w_prev_drift = np.zeros(N, dtype=np.float64)

    for t in range(T):
        w_t = weights[t]
        turn_t = float(np.sum(np.abs(w_t - w_prev_drift)))
        gross_t = float(np.dot(w_t, excess_ret[t]))
        cost_t = (tc_bps / 10000.0) * turn_t
        net[t] = gross_t - cost_t
        to[t] = turn_t

        # Exact end-of-month drifted weights
        denom = max(1.0 + gross_t, 0.25)
        w_prev_drift = w_t * (1.0 + excess_ret[t]) / denom

    return net, to


def jobson_korkie_memmel_test(r_a: np.ndarray, r_b: np.ndarray) -> Tuple[float, float]:
    """Two-sided Jobson-Korkie (1981) / Memmel (2003) asymptotic test for equal Sharpe ratios."""
    T = len(r_a)
    mu_a, mu_b = float(np.mean(r_a)), float(np.mean(r_b))
    sd_a = max(float(np.std(r_a, ddof=1)), 1e-12)
    sd_b = max(float(np.std(r_b, ddof=1)), 1e-12)
    sr_a, sr_b = mu_a / sd_a, mu_b / sd_b
    rho = float(np.corrcoef(r_a, r_b)[0, 1])
    rho = float(np.clip(rho, -0.9999, 0.9999))
    theta = (1.0 / T) * (2.0 * (1.0 - rho) + 0.5 * (sr_a ** 2 + sr_b ** 2 - 2.0 * sr_a * sr_b * (rho ** 2)))
    if theta <= 1e-18:
        return 0.0, 1.0
    z = (sr_a - sr_b) / float(np.sqrt(theta))
    p = float(2.0 * (1.0 - norm.cdf(abs(z))))
    return float(z), p


def evaluate_sov_portfolio(
    weights: np.ndarray,
    excess_ret: np.ndarray,
    dates: List[str],
    ref_net10: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Full institutional sovereign portfolio metrics at 10 bps and 25 bps TC."""
    r0, _ = compute_sov_portfolio_series(weights, excess_ret, tc_bps=0.0)
    r10, to = compute_sov_portfolio_series(weights, excess_ret, tc_bps=10.0)
    r25, _ = compute_sov_portfolio_series(weights, excess_ret, tc_bps=25.0)

    def _sr(r: np.ndarray) -> float:
        sd = float(np.std(r, ddof=1))
        return float(np.sqrt(12.0) * np.mean(r) / sd) if sd > 1e-12 else 0.0

    ann_ret = float(12.0 * np.mean(r10))
    ann_vol = float(np.sqrt(12.0) * np.std(r10, ddof=1))
    down = np.minimum(r10, 0.0)
    down_dev = float(np.sqrt(12.0 * np.mean(down ** 2)))
    sortino = ann_ret / down_dev if down_dev > 1e-12 else 0.0
    cer = float(ann_ret - 0.5 * 3.0 * (ann_vol ** 2))

    wealth = np.cumprod(1.0 + r10)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    dd = wealth / peak - 1.0
    max_dd = float(np.min(dd))
    calmar = ann_ret / abs(max_dd) if abs(max_dd) > 1e-12 else 0.0

    crises_out: Dict[str, Dict[str, float]] = {}
    for cname, (d0, d1) in SOVEREIGN_CRISES.items():
        idx = [i for i, d in enumerate(dates) if d0 <= d <= d1]
        if idx:
            sub = r10[idx]
            cw = np.cumprod(1.0 + sub)
            cp = np.maximum.accumulate(np.concatenate([[1.0], cw]))[1:]
            crises_out[cname] = {
                "cum_ret_pct": round(100.0 * float(cw[-1] - 1.0), 2),
                "max_dd_pct": round(100.0 * float(np.min(cw / cp - 1.0)), 2),
            }

    if ref_net10 is not None:
        jk_z, jk_p = jobson_korkie_memmel_test(ref_net10, r10)
    else:
        jk_z, jk_p = 0.0, 1.0

    gross_lev = np.sum(np.abs(weights), axis=1)
    return {
        "gross_sharpe": _sr(r0),
        "net_sharpe_10bp": _sr(r10),
        "net_sharpe_25bp": _sr(r25),
        "sortino_10bp": float(sortino),
        "ann_ret_10bp_pct": 100.0 * ann_ret,
        "ann_vol_10bp_pct": 100.0 * ann_vol,
        "cer_10bp_pct": 100.0 * cer,
        "max_dd_10bp_pct": 100.0 * max_dd,
        "calmar_10bp": float(calmar),
        "final_wealth_10bp": float(wealth[-1]),
        "ann_turnover_pct": 100.0 * float(12.0 * np.mean(to)),
        "mean_gross_lev": float(np.mean(gross_lev)),
        "max_gross_lev": float(np.max(gross_lev)),
        "jk_z_vs_prism": jk_z,
        "jk_p_vs_prism": jk_p,
        "crises": crises_out,
    }


def diebold_mariano_hac(e_bench: np.ndarray, e_model: np.ndarray, max_lag: int) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West Bartlett HAC variance (positive = model beats bench)."""
    d = (e_bench ** 2) - (e_model ** 2)
    T = len(d)
    d_mean = float(np.mean(d))
    dm = d - d_mean
    gamma0 = float(np.dot(dm, dm) / T)
    lrv = gamma0
    for lag in range(1, max(1, max_lag) + 1):
        w = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(dm[lag:], dm[:-lag]) / T)
        lrv += 2.0 * w * cov
    lrv = max(lrv, 1e-18)
    stat = d_mean / float(np.sqrt(lrv / T))
    p = float(2.0 * (1.0 - norm.cdf(abs(stat))))
    return float(stat), p


def evaluate_spread_forecasts(
    y_true_bps: np.ndarray,
    y_pred_bps: np.ndarray,
    y_rw_bps: np.ndarray,
    spread_names: List[str],
    horizon_m: int,
) -> Dict[str, object]:
    """Cross-5 sovereign spread RMSE (bps), MAE, per-spread RMSE, and DM HAC p-value vs Random Walk."""
    err_m = y_true_bps - y_pred_bps
    err_rw = y_true_bps - y_rw_bps

    per_s: Dict[str, float] = {}
    rmses = []
    rw_rmses = []
    for i, sname in enumerate(spread_names):
        rm = float(np.sqrt(np.mean(err_m[:, i] ** 2)))
        rrw = float(np.sqrt(np.mean(err_rw[:, i] ** 2)))
        per_s[sname] = round(rm, 3)
        rmses.append(rm)
        rw_rmses.append(rrw)

    mean_rmse = float(np.mean(rmses))
    mean_rw = float(np.mean(rw_rmses))
    mae = float(np.mean(np.abs(err_m)))

    # Pooled cross-spread squared-error loss differential at each month for Newey-West DM HAC
    loss_rw_t = np.mean(err_rw ** 2, axis=1)
    loss_m_t = np.mean(err_m ** 2, axis=1)
    dm_stat, dm_p = diebold_mariano_hac(np.sqrt(loss_rw_t), np.sqrt(loss_m_t), max_lag=max(horizon_m, 1))

    return {
        "mean_rmse_bps": mean_rmse,
        "rel_rw": mean_rmse / max(mean_rw, 1e-12),
        "mae_bps": mae,
        "dm_stat_vs_rw": dm_stat,
        "dm_p_vs_rw": dm_p,
        "per_spread_rmse_bps": per_s,
    }


def evaluate_sovereign_corridors(
    y_true_bps: np.ndarray,
    lo_bps: np.ndarray,
    hi_bps: np.ndarray,
    alpha: float,
    spread_names: List[str],
) -> Dict[str, float]:
    """Empirical coverage, coverage error, mean width (bps), and Winkler interval score (bps)."""
    inside = (y_true_bps >= lo_bps) & (y_true_bps <= hi_bps)
    width = np.maximum(hi_bps - lo_bps, 0.0)
    below = np.maximum(lo_bps - y_true_bps, 0.0)
    above = np.maximum(y_true_bps - hi_bps, 0.0)
    winkler = width + (2.0 / alpha) * (below + above)

    cov_pct = 100.0 * float(np.mean(inside))
    nom_pct = 100.0 * (1.0 - alpha)

    uk_idx = [i for i, s in enumerate(spread_names) if s.startswith("UK_")]
    uk_cov = 100.0 * float(np.mean(inside[:, uk_idx])) if uk_idx else cov_pct
    uk_wink = float(np.mean(winkler[:, uk_idx])) if uk_idx else float(np.mean(winkler))

    return {
        "nominal_pct": nom_pct,
        "coverage_pct": cov_pct,
        "uk_coverage_pct": uk_cov,
        "coverage_err_pp": abs(cov_pct - nom_pct),
        "winkler_bps": float(np.mean(winkler)),
        "uk_winkler_bps": uk_wink,
        "mean_width_bps": float(np.mean(width)),
    }
