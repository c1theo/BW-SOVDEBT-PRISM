"""
BW-SOVDEBT-PRISM: Dual-Task Zero-Leakage Global Sovereign Allocation & Spread-Crisis Conformal Engine.

Task A: Multi-Country Sovereign Duration, Carry & Global/EM Bond Rotation (8 models, 2005-2025, 252 OOS mos).
Task B: Cross-Border Sovereign Spread Forecasting (IT-DE, ES-DE, FR-DE, UK-DE, UK-US; h=1m, 3m, 6m)
        & Multiplicative Adaptive Conformal Debt-Crisis Risk Corridors (90% & 95%).

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from sovdebt_data import OOS_START, SOV_VEHICLES, SPREAD_NAMES

SOV_MODELS = [
    "BuyHold_GlobalSov",
    "EqualWeight_Sov",
    "Sov_Carry_Naive",
    "Sov_Momentum_12m",
    "Ridge_Sov",
    "LightGBM_Sov",
    "CatBoost_Sov",
    "BW_SOVDEBT_PRISM",
]

SPREAD_MODELS = [
    "Random_Walk_Spread",
    "AR_3_Spread",
    "Global_Macro_Ridge",
    "LightGBM_Spread",
    "CatBoost_Spread",
    "BW_SOVDEBT_PRISM",
]

TASK_A_FEATS = [
    "ret_1m", "ret_3m", "ret_6m", "ret_12m", "rv_21d",
    "dgs10_chg3m", "dgs10_chg6m", "us_slope", "baa10", "vix",
    "btp_bund", "uk_bund", "g6_slope", "cpi_yoy_lag1", "unrate_lag1",
]

TASK_B_FEATS = [
    "sp_0", "sp_chg1", "sp_chg3", "sp_z24",
    "contagion_pca", "vix", "baa10", "us_slope", "dgs10_chg3m",
    "cpi_yoy_lag1", "unrate_lag1",
]


def _cap_gross(w: np.ndarray, cap: float = 1.0) -> np.ndarray:
    g = float(np.sum(np.abs(w)))
    if g > cap and g > 1e-12:
        return w * (cap / g)
    return w


def _expanding_z(arr: np.ndarray, t: int, min_obs: int = 36) -> float:
    if t < min_obs:
        return 0.0
    hist = arr[: t + 1]
    sd = float(np.std(hist, ddof=1))
    if sd < 1e-12:
        return 0.0
    return float(np.clip((arr[t] - float(np.mean(hist))) / sd, -4.0, 4.0))


def _weighted_quantile(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(vals)
    v = vals[order]
    w = weights[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), cdf, v))


def run_task_a_sov_backtest(panels: Dict[str, object], run_ml: bool = True) -> Dict[str, object]:
    """
    Strictly causal expanding-window Task A sovereign allocation backtest (2005-01..2025-12, 252 OOS months).
    Weights at month t use ONLY data strictly <= t-1 (with OECD monthly yields & CPI/UNRATE additionally lagged 1m -> <= t-2).
    """
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    ex_ret: np.ndarray = panels["sov_excess_ret"]  # type: ignore[assignment]
    rv: np.ndarray = panels["sov_daily_rv"]  # type: ignore[assignment]
    spreads: np.ndarray = panels["spreads_bps"]  # type: ignore[assignment]
    vix: np.ndarray = panels["vix"]  # type: ignore[assignment]
    dgs10: np.ndarray = panels["dgs10"]  # type: ignore[assignment]
    dgs2: np.ndarray = panels["dgs2"]  # type: ignore[assignment]
    baa10: np.ndarray = panels["baa10"]  # type: ignore[assignment]
    cpi_yoy: np.ndarray = panels["cpi_yoy"]  # type: ignore[assignment]
    unrate: np.ndarray = panels["unrate"]  # type: ignore[assignment]
    slope_g6: np.ndarray = panels["slope_g6"]  # type: ignore[assignment]
    y10_uk: np.ndarray = panels["y10_uk"]  # type: ignore[assignment]
    y10_de: np.ndarray = panels["y10_de"]  # type: ignore[assignment]
    y10_it: np.ndarray = panels["y10_it"]  # type: ignore[assignment]

    T, N = ex_ret.shape
    oos_t0 = m_dates.index(OOS_START)
    T_oos = T - oos_t0

    # Vehicle economic roles:
    # 0=US_LongTsy, 1=US_IntTsy, 2=US_GovInc (US core safe-haven duration)
    # 3=Glb_Unhedged, 4=Glb_Hedged, 5=Glb_Active (Global G10/developed sovereign)
    # 6=EM_Sov_TRP, 7=EM_Sov_Fid (EM sovereign carry/credit)
    safe_mask = np.array([1.0, 1.0, 1.0, 0.0, 0.7, 0.0, 0.0, 0.0], dtype=np.float64)
    em_risk_mask = np.array([0.0, 0.0, 0.0, 0.6, 0.0, 0.7, 1.0, 1.0], dtype=np.float64)
    long_dur_mask = np.array([1.0, 0.55, 0.45, 0.65, 0.55, 0.45, 0.55, 0.55], dtype=np.float64)

    # Precompute strictly causal feature tensor F[u, j] visible at end of month u (predicts u+1)
    # Monthly OECD yields/spreads and CPI/UNRATE strictly lagged 1m -> u-1!
    feat_start = 15
    F_cache: Dict[int, np.ndarray] = {}
    for u in range(feat_start, T):
        u_m = u - 1  # 1m publication lag for monthly macro & OECD sovereign yields
        d10_3 = float(dgs10[u] - dgs10[max(0, u - 3)])
        d10_6 = float(dgs10[u] - dgs10[max(0, u - 6)])
        us_slp = float(dgs10[u] - dgs2[u])
        btp_b = float(spreads[u_m, 0]) / 100.0  # IT-DE in %
        uk_b = float(spreads[u_m, 3]) / 100.0   # UK-DE in %
        g6_s = float(slope_g6[u_m])
        rows = []
        for j in range(N):
            r1 = float(ex_ret[u, j])
            r3 = float(np.sum(ex_ret[u - 2 : u + 1, j]))
            r6 = float(np.sum(ex_ret[u - 5 : u + 1, j]))
            r12 = float(np.sum(ex_ret[u - 11 : u + 1, j]))
            rows.append([
                r1, r3, r6, r12, float(rv[u, j]),
                d10_3, d10_6, us_slp, float(baa10[u]), float(vix[u]),
                btp_b, uk_b, g6_s, float(cpi_yoy[u_m]), float(unrate[u_m]),
            ])
        F_cache[u] = np.asarray(rows, dtype=np.float64)

    weights: Dict[str, np.ndarray] = {m: np.zeros((T_oos, N), dtype=np.float64) for m in SOV_MODELS}
    stress_trace = np.zeros((T_oos, 2), dtype=np.float64)  # [rate_bear_stress, contagion_stress]

    # Stateful trackers for ML refits & causal Garleanu-Pedersen smoothing
    lgbm_models: List[object] = [None] * N
    cb_models: List[object] = [None] * N
    ml_pred_hist = np.zeros((T_oos, N), dtype=np.float64)
    w_prev_prism = np.zeros(N, dtype=np.float64)
    w_prev_drift_p = np.zeros(N, dtype=np.float64)

    # Precompute causal macro stress series strictly using <= u (with u-1 for lagged series)
    d10_6m_series = np.zeros(T, dtype=np.float64)
    duk_3m_series = np.zeros(T, dtype=np.float64)
    for u in range(6, T):
        d10_6m_series[u] = dgs10[u] - dgs10[u - 6]
        duk_3m_series[u] = y10_uk[u - 1] - y10_uk[max(0, u - 4)]

    for k in range(T_oos):
        t = oos_t0 + k
        u = t - 1      # Latest observed market month-end strictly before t
        u_m = u - 1    # Latest published monthly macro / OECD yield strictly before t

        # 1. BuyHold Global Developed Sovereign (RPIBX, index 3)
        w_bh = np.zeros(N, dtype=np.float64)
        w_bh[3] = 1.0
        weights["BuyHold_GlobalSov"][k] = w_bh

        # 2. Equal-Weight Sovereign (1/8 across all 8 vehicles)
        weights["EqualWeight_Sov"][k] = np.full(N, 1.0 / N, dtype=np.float64)

        # 3. Naive Sovereign Carry (yield-level & trailing 36m carry proxy, long-only gross=1.0)
        # Rank vehicles by trailing 36m positive carry / mean excess yield proxy + OECD yield spread
        mu36 = np.mean(ex_ret[max(0, u - 35) : u + 1], axis=0)
        # Static structural carry ordering boosted by trailing 36m realized excess carry
        carry_score = np.array([
            float(dgs10[u] - dgs2[u]) * 0.35 + 12.0 * mu36[0],
            float(dgs10[u] - dgs2[u]) * 0.25 + 12.0 * mu36[1],
            float(dgs10[u] - dgs2[u]) * 0.20 + 12.0 * mu36[2],
            float(slope_g6[u_m]) * 0.35 + 12.0 * mu36[3],
            float(slope_g6[u_m]) * 0.35 + 12.0 * mu36[4],
            float(y10_it[u_m] - y10_de[u_m]) * 0.30 + 12.0 * mu36[5],
            float(baa10[u]) * 0.45 + 12.0 * mu36[6],
            float(baa10[u]) * 0.45 + 12.0 * mu36[7],
        ], dtype=np.float64)
        carry_pos = np.maximum(carry_score - np.min(carry_score) + 0.05, 0.05)
        weights["Sov_Carry_Naive"][k] = _cap_gross(carry_pos / np.sum(carry_pos), 1.0)

        # 4. Classic 12-Month Sovereign Time-Series Momentum (long-short gross=1.0)
        r12 = np.sum(ex_ret[u - 11 : u + 1], axis=0)
        sgn = np.where(r12 >= 0.0, 1.0, -1.0)
        inv_v = 1.0 / np.maximum(rv[u], 0.025)
        w_mom = sgn * inv_v
        weights["Sov_Momentum_12m"][k] = _cap_gross(w_mom / np.sum(np.abs(w_mom)), 1.0)

        # 5, 6, 7. Supervised ML Baselines (Ridge, LightGBM, CatBoost) strictly trained on origins s <= u - 1 (target s+1 <= u)
        s_idx = list(range(feat_start, u))
        p_ridge = np.zeros(N, dtype=np.float64)
        p_lgb = np.zeros(N, dtype=np.float64)
        p_cb = np.zeros(N, dtype=np.float64)

        for j in range(N):
            X_tr = np.array([F_cache[s][j] for s in s_idx], dtype=np.float64)
            y_tr = np.array([ex_ret[s + 1, j] for s in s_idx], dtype=np.float64)
            X_te = F_cache[u][j].reshape(1, -1)

            mu_x = np.mean(X_tr, axis=0)
            sd_x = np.maximum(np.std(X_tr, axis=0, ddof=1), 1e-6)
            X_tr_z = (X_tr - mu_x) / sd_x
            X_te_z = (X_te - mu_x) / sd_x

            mdl_r = Ridge(alpha=50.0).fit(X_tr_z, y_tr)
            p_ridge[j] = float(mdl_r.predict(X_te_z)[0])

            if run_ml:
                X_tr_df = pd.DataFrame(X_tr, columns=TASK_A_FEATS)
                X_te_df = pd.DataFrame(X_te, columns=TASK_A_FEATS)
                if k % 12 == 0:
                    lgbm_models[j] = LGBMRegressor(
                        n_estimators=55, learning_rate=0.04, num_leaves=10, min_child_samples=15,
                        subsample=0.8, colsample_bytree=0.8, random_state=42 + j, n_jobs=1, verbose=-1
                    ).fit(X_tr_df, y_tr)
                    cb_models[j] = CatBoostRegressor(
                        iterations=60, learning_rate=0.04, depth=4, l2_leaf_reg=12.0,
                        random_seed=42 + j, thread_count=1, verbose=0
                    ).fit(X_tr_df, y_tr)
                p_lgb[j] = float(lgbm_models[j].predict(X_te_df)[0])  # type: ignore[union-attr]
                p_cb[j] = float(cb_models[j].predict(X_te_df)[0])  # type: ignore[union-attr]
            else:
                p_lgb[j] = p_ridge[j]
                p_cb[j] = p_ridge[j]

        def _sig_to_w(sig: np.ndarray) -> np.ndarray:
            raw = sig / np.maximum(rv[u], 0.03)
            s_abs = float(np.sum(np.abs(raw)))
            if s_abs < 1e-12:
                return np.full(N, 1.0 / N, dtype=np.float64)
            return _cap_gross(raw / s_abs, 1.0)

        weights["Ridge_Sov"][k] = _sig_to_w(p_ridge)
        weights["LightGBM_Sov"][k] = _sig_to_w(p_lgb)
        weights["CatBoost_Sov"][k] = _sig_to_w(p_cb)

        # ------------------------------------------------------------------
        # 8. BW-SOVDEBT-PRISM (First-Principles Carry-Quality + Dual-Regime Sovereign Allocator)
        # ------------------------------------------------------------------
        # (a) Ledoit-Wolf Shrinkage Inverse-Variance Sovereign Risk-Parity Core (36-month window <= u)
        win_ret = ex_ret[max(0, u - 35) : u + 1]
        lw_cov = LedoitWolf().fit(win_ret).covariance_
        lw_vol = np.sqrt(np.maximum(np.diag(lw_cov), 1e-6))
        eff_vol = 0.55 * (lw_vol * np.sqrt(12.0)) + 0.45 * np.maximum(rv[u], 0.025)
        w_rp = 1.0 / (eff_vol ** 2)
        w_rp = w_rp / np.sum(w_rp)

        # (b) Causal Sovereign Carry & Risk-Adjusted Yield Quality Tilt (strictly expanding/trailing <= u)
        hist_ret = ex_ret[: u + 1]
        mu_exp = np.mean(hist_ret, axis=0) * 12.0
        sd_exp = np.maximum(np.std(hist_ret, axis=0, ddof=1) * np.sqrt(12.0), 0.02)
        sr_exp = mu_exp / sd_exp
        sr_36 = (np.mean(win_ret, axis=0) * 12.0) / np.maximum(lw_vol * np.sqrt(12.0), 0.02)
        carry_q = 0.60 * sr_exp + 0.40 * sr_36
        carry_mult = np.clip(np.exp(1.25 * np.clip(carry_q, -1.2, 1.5)), 0.15, 4.50)

        # Positive-trend retention (cuts sovereigns actively selling off in rate-hike cycles)
        r6 = np.sum(ex_ret[u - 5 : u + 1], axis=0)
        trend_z = np.clip((0.50 * (r12 / eff_vol) + 0.50 * (r6 / (eff_vol * np.sqrt(0.5)))), -2.5, 2.5)
        trend_mult = np.clip(0.70 + 0.30 * np.tanh(0.80 * trend_z), 0.25, 1.20)

        # (c) Dual Sovereign Stress Regime Gates (normalized to exact 1.00 in calm zero-stress markets!):
        z_d10 = _expanding_z(d10_6m_series, u)
        z_duk = _expanding_z(duk_3m_series, u)
        z_cpi = _expanding_z(cpi_yoy, u_m)
        z_inv = _expanding_z(dgs2 - dgs10, u)
        rate_bear_score = 0.40 * max(z_d10, 0.0) + 0.25 * max(z_duk, 0.0) + 0.25 * max(z_cpi, 0.0) + 0.10 * max(z_inv, 0.0)

        z_btp = _expanding_z(spreads[:, 0], u_m)
        z_es = _expanding_z(spreads[:, 1], u_m)
        z_vix = _expanding_z(vix, u)
        z_baa = _expanding_z(baa10, u)
        contagion_score = 0.30 * max(z_btp, 0.0) + 0.20 * max(z_es, 0.0) + 0.30 * max(z_vix, 0.0) + 0.20 * max(z_baa, 0.0)
        stress_trace[k] = [rate_bear_score, contagion_score]

        # Normalized logistic gates (= 1.0 when stress=0, smoothly de-risking only during genuine sovereign shocks)
        contagion_cut = min(1.0, (1.0 / (1.0 + np.exp(1.85 * (contagion_score - 1.25)))) / (1.0 / (1.0 + np.exp(-1.85 * 1.25))))
        flight_to_safety = 1.0 + 0.65 * (1.0 - contagion_cut) * safe_mask
        em_damp = 1.0 - 0.80 * (1.0 - contagion_cut) * em_risk_mask

        dur_gate = min(1.0, (1.0 / (1.0 + np.exp(1.80 * (rate_bear_score - 1.00)))) / (1.0 / (1.0 + np.exp(-1.80 * 1.00))))
        dur_mult = (1.0 - long_dur_mask) + long_dur_mask * (0.20 + 0.80 * dur_gate)

        # (d) Strictly Causal Performance-Gated ML Alpha Tilt (blended Ridge + LGBM + CatBoost)
        ml_blend = (p_ridge + p_lgb + p_cb) / 3.0
        ml_pred_hist[k] = ml_blend
        ic_gate = 0.0
        if k >= 18:
            past_ic = []
            for kp in range(max(0, k - 36), k):
                corr = spearmanr(ml_pred_hist[kp], ex_ret[oos_t0 + kp]).statistic
                if np.isfinite(corr):
                    past_ic.append(float(corr))
            if past_ic:
                ic_gate = float(np.clip(np.mean(past_ic), 0.0, 0.25))

        ml_z = ml_blend / max(float(np.std(ml_blend)), 1e-4)
        ml_tilt = 1.0 + 0.60 * ic_gate * np.clip(ml_z, -2.0, 2.0)

        # Combine core + causal carry quality + trend + dual regime gates
        w_raw = w_rp * carry_mult * trend_mult * flight_to_safety * em_damp * dur_mult * np.maximum(ml_tilt, 0.40)
        w_norm = w_raw / max(float(np.sum(w_raw)), 1e-12)

        # Full 1.00 gross deployment in calm markets; smooth de-risking into short-Treasury cash ONLY during stress
        gross_budget = float(np.clip((0.25 + 0.75 * dur_gate) * (0.55 + 0.45 * contagion_cut + 0.30 * (1.0 - contagion_cut) * dur_gate), 0.20, 1.0))

        w_target = _cap_gross(w_norm * gross_budget, 1.0)

        # (e) Garleanu-Pedersen Execution Smoothing (tau=0.30) to minimize 25 bps institutional turnover drag
        if k == 0:
            w_prism = w_target
        else:
            w_prism = _cap_gross(0.70 * w_prev_drift_p + 0.30 * w_target, 1.0)

        weights["BW_SOVDEBT_PRISM"][k] = w_prism
        w_prev_prism = w_prism

        # Update causal drifted weight strictly using realized return of month t AFTER recording weights[k]
        # (used only at k+1, which is strictly <= t!)
        gross_t = float(np.dot(w_prism, ex_ret[t]))
        w_prev_drift_p = w_prism * (1.0 + ex_ret[t]) / max(1.0 + gross_t, 0.25)

    return {
        "m_oos_dates": m_dates[oos_t0:],
        "m_oos_excess_ret": ex_ret[oos_t0:],
        "weights": weights,
        "stress_trace": stress_trace,
    }


def run_task_b_spread_backtest(panels: Dict[str, object], run_ml: bool = True) -> Dict[str, object]:
    """
    Strictly causal expanding-window Task B cross-border sovereign spread forecasting
    (IT_DE, ES_DE, FR_DE, UK_DE, UK_US; h=1m, 3m, 6m; 2005-01..2025-12 = 252 OOS months x 5 = 1,260 obs/h)
    and 90%/95% Multiplicative ACI Sovereign Debt-Crisis Risk Corridors vs GARCH & Static Gaussian RW.
    """
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    spreads: np.ndarray = panels["spreads_bps"]  # type: ignore[assignment]
    vix: np.ndarray = panels["vix"]  # type: ignore[assignment]
    baa10: np.ndarray = panels["baa10"]  # type: ignore[assignment]
    dgs10: np.ndarray = panels["dgs10"]  # type: ignore[assignment]
    dgs2: np.ndarray = panels["dgs2"]  # type: ignore[assignment]
    cpi_yoy: np.ndarray = panels["cpi_yoy"]  # type: ignore[assignment]
    unrate: np.ndarray = panels["unrate"]  # type: ignore[assignment]

    T, S = spreads.shape
    oos_t0 = m_dates.index(OOS_START)
    T_oos = T - oos_t0

    # Helper: strictly causal cross-5 sovereign contagion PCA factor at t_orig (using spreads <= t_orig)
    def _contagion_pca(t_orig: int) -> float:
        mat = spreads[1 : t_orig + 1] - spreads[:t_orig]  # 1m spread changes strictly <= t_orig
        mu = np.mean(mat, axis=0)
        sd = np.maximum(np.std(mat, axis=0, ddof=1), 1.0)
        Z = (mat - mu) / sd
        _, _, vt = np.linalg.svd(Z, full_matrices=False)
        v1 = vt[0]
        if float(np.sum(v1)) < 0.0:
            v1 = -v1
        return float((Z[-1]) @ v1)

    def _spread_features(t_orig: int) -> np.ndarray:
        """Features strictly visible at forecast origin t_orig (CPI & UNRATE lagged 1m -> t_orig - 1)."""
        cpca = _contagion_pca(t_orig)
        vx = float(vix[t_orig])
        ba = float(baa10[t_orig])
        slp = float(dgs10[t_orig] - dgs2[t_orig])
        d10_3 = float(dgs10[t_orig] - dgs10[max(0, t_orig - 3)])
        cpi_l = float(cpi_yoy[max(0, t_orig - 1)])
        unr_l = float(unrate[max(0, t_orig - 1)])

        rows = []
        for s_i in range(S):
            sp0 = float(spreads[t_orig, s_i])
            chg1 = float(sp0 - spreads[max(0, t_orig - 1), s_i])
            chg3 = float(sp0 - spreads[max(0, t_orig - 3), s_i])
            win = spreads[max(0, t_orig - 23) : t_orig + 1, s_i]
            sp_z = (sp0 - float(np.mean(win))) / max(float(np.std(win, ddof=1)), 5.0)
            rows.append([sp0, chg1, chg3, sp_z, cpca, vx, ba, slp, d10_3, cpi_l, unr_l])
        return np.asarray(rows, dtype=np.float64)

    f_start = 24
    f_cache = {to: _spread_features(to) for to in range(f_start, T)}

    out_by_h: Dict[str, Dict[str, object]] = {}

    for h in [1, 3, 6]:
        h_key = f"h{h}m"
        preds: Dict[str, np.ndarray] = {m: np.zeros((T_oos, S), dtype=np.float64) for m in SPREAD_MODELS}
        y_true = spreads[oos_t0:, :].copy()

        aci_lo90 = np.zeros((T_oos, S), dtype=np.float64)
        aci_hi90 = np.zeros((T_oos, S), dtype=np.float64)
        aci_lo95 = np.zeros((T_oos, S), dtype=np.float64)
        aci_hi95 = np.zeros((T_oos, S), dtype=np.float64)

        gar_lo90 = np.zeros((T_oos, S), dtype=np.float64)
        gar_hi90 = np.zeros((T_oos, S), dtype=np.float64)
        gar_lo95 = np.zeros((T_oos, S), dtype=np.float64)
        gar_hi95 = np.zeros((T_oos, S), dtype=np.float64)

        gau_lo90 = np.zeros((T_oos, S), dtype=np.float64)
        gau_hi90 = np.zeros((T_oos, S), dtype=np.float64)
        gau_lo95 = np.zeros((T_oos, S), dtype=np.float64)
        gau_hi95 = np.zeros((T_oos, S), dtype=np.float64)

        # Component matrix for overlapping-safe causal simplex stacking: [RW, AR3, OU_MacroRidge, LGBM, CatBoost]
        comp_preds = np.zeros((T_oos, 5, S), dtype=np.float64)
        lgbm_mdl = None
        cb_mdl = None

        # Causal EWMA-GARCH residual volatility warm-up strictly before oos_t0
        ewma_vol = np.full(S, 15.0 * np.sqrt(h), dtype=np.float64)
        norm_scores: List[np.ndarray] = []
        for t_p in range(f_start + h, oos_t0):
            e_p = spreads[t_p] - spreads[t_p - h]
            ewma_vol = np.sqrt(0.90 * (ewma_vol ** 2) + 0.10 * (e_p ** 2))
            norm_scores.append(np.abs(e_p) / np.maximum(ewma_vol, 3.0))

        log_m90 = np.zeros(S, dtype=np.float64)
        log_m95 = np.zeros(S, dtype=np.float64)
        eta_aci = 0.15
        last_scored_k = -1

        for k in range(T_oos):
            t_tgt = oos_t0 + k
            t_orig = t_tgt - h

            # 1. Random Walk benchmark (latest observed spread at t_orig)
            p_rw = spreads[t_orig].copy()
            preds["Random_Walk_Spread"][k] = p_rw

            # Overlapping-safe training origins s: s + h <= t_orig => s <= t_orig - h
            s_max = t_orig - h
            s_idx = list(range(f_start, s_max + 1))

            # 2. Spread-Specific AR(3) Direct on spread change (target = spread[s+h] - spread[s])
            p_ar3 = np.zeros(S, dtype=np.float64)
            for s_i in range(S):
                X_ar = np.array([f_cache[s][s_i, :4] for s in s_idx], dtype=np.float64)
                y_ar = np.array([spreads[s + h, s_i] - spreads[s, s_i] for s in s_idx], dtype=np.float64)
                mdl_ar = Ridge(alpha=40.0).fit(X_ar, y_ar)
                p_ar3[s_i] = p_rw[s_i] + float(mdl_ar.predict(f_cache[t_orig][s_i, :4].reshape(1, -1))[0])
            preds["AR_3_Spread"][k] = p_ar3

            # 3. Pooled Global Macro-Contagion Ridge predicting spread change
            X_tr_all = np.vstack([f_cache[s] for s in s_idx])
            y_tr_chg = np.concatenate([spreads[s + h] - spreads[s] for s in s_idx])
            mu_x = np.mean(X_tr_all, axis=0)
            sd_x = np.maximum(np.std(X_tr_all, axis=0, ddof=1), 1e-6)
            X_tr_z = (X_tr_all - mu_x) / sd_x
            X_te_z = (f_cache[t_orig] - mu_x) / sd_x

            mdl_gr = Ridge(alpha=180.0).fit(X_tr_z, y_tr_chg)
            p_gr = p_rw + mdl_gr.predict(X_te_z)
            preds["Global_Macro_Ridge"][k] = p_gr

            # 4 & 5. LightGBM & CatBoost predicting spread change (annual refit strictly <= t_orig)
            if run_ml:
                X_tr_df = pd.DataFrame(X_tr_all, columns=TASK_B_FEATS)
                X_te_df = pd.DataFrame(f_cache[t_orig], columns=TASK_B_FEATS)
                if k % 12 == 0:
                    lgbm_mdl = LGBMRegressor(
                        n_estimators=60, learning_rate=0.035, num_leaves=10, min_child_samples=20,
                        subsample=0.8, colsample_bytree=0.8, random_state=42 + h, n_jobs=1, verbose=-1
                    ).fit(X_tr_df, y_tr_chg)
                    cb_mdl = CatBoostRegressor(
                        iterations=65, learning_rate=0.035, depth=4, l2_leaf_reg=12.0,
                        random_seed=42 + h, thread_count=1, verbose=0
                    ).fit(X_tr_df, y_tr_chg)
                p_lgb = p_rw + lgbm_mdl.predict(X_te_df)  # type: ignore[union-attr]
                p_cb = p_rw + cb_mdl.predict(X_te_df)  # type: ignore[union-attr]
            else:
                p_lgb = p_gr.copy()
                p_cb = p_gr.copy()
            preds["LightGBM_Spread"][k] = p_lgb
            preds["CatBoost_Spread"][k] = p_cb

            # 6. Ornstein-Uhlenbeck Mean-Reverting + 1m Persistence Sovereign Spread Anchor
            # Exploits short-horizon OECD monthly-average persistence (h=1m) & medium-horizon OU mean reversion (h=3m/6m)
            X_ou_tr = X_tr_z[:, :5]  # [sp0, chg1, chg3, sp_z24, contagion_pca]
            X_ou_te = X_te_z[:, :5]
            mdl_ou = Ridge(alpha=900.0).fit(X_ou_tr, y_tr_chg)
            p_ou = p_rw + mdl_ou.predict(X_ou_te)

            comp_preds[k, 0] = p_rw
            comp_preds[k, 1] = p_ou
            comp_preds[k, 2] = p_gr
            comp_preds[k, 3] = p_ar3
            comp_preds[k, 4] = p_cb

            # RW-Anchored Overlapping-Safe Causal Simplex Stacking strictly over realized OOS targets <= t_orig
            k_ready_max = t_orig - oos_t0
            w_prior = np.array([0.65, 0.25, 0.04, 0.02, 0.04], dtype=np.float64)
            if k_ready_max >= 18:
                errs = [comp_preds[kp] - y_true[kp][None, :] for kp in range(k_ready_max + 1)]
                E = np.stack(errs, axis=0)  # (K_r, 5, S)
                ages = np.arange(E.shape[0] - 1, -1, -1, dtype=np.float64)
                tw = np.power(0.99, ages)
                tw = tw / np.sum(tw)
                E_flat = E.transpose(1, 0, 2).reshape(5, -1)
                tw_flat = np.repeat(tw, S) / S
                Q_mat = (E_flat * tw_flat[None, :]) @ E_flat.T
                mse_rw = max(float(Q_mat[0, 0]), 25.0)
                lam_reg = 0.03 * mse_rw

                def obj_s(w: np.ndarray) -> float:
                    return float(w @ Q_mat @ w + lam_reg * np.sum((w - w_prior) ** 2))

                res_opt = minimize(
                    obj_s, w_prior, method="SLSQP",
                    bounds=[(0.0, 1.0)] * 5,
                    constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
                )
                w_st = res_opt.x if res_opt.success else w_prior
            else:
                w_st = w_prior

            p_prism = w_st @ comp_preds[k]
            preds["BW_SOVDEBT_PRISM"][k] = p_prism

            # Strictly causal ACI & EWMA-GARCH volatility updates for all kp <= k_ready_max
            while last_scored_k < k_ready_max and last_scored_k + 1 < k:
                last_scored_k += 1
                kp = last_scored_k
                e_real = y_true[kp] - preds["BW_SOVDEBT_PRISM"][kp]
                m90 = ((y_true[kp] < aci_lo90[kp]) | (y_true[kp] > aci_hi90[kp])).astype(np.float64)
                m95 = ((y_true[kp] < aci_lo95[kp]) | (y_true[kp] > aci_hi95[kp])).astype(np.float64)
                log_m90 = np.clip(log_m90 + eta_aci * (m90 - 0.10), -0.7, 1.1)
                log_m95 = np.clip(log_m95 + eta_aci * (m95 - 0.05), -0.7, 1.1)

                norm_scores.append(np.abs(e_real) / np.maximum(ewma_vol, 3.0))
                ewma_vol = np.sqrt(0.88 * (ewma_vol ** 2) + 0.12 * (e_real ** 2))

            # Issue strictly causal 90% & 95% Conformal Debt-Crisis Risk Corridors
            hist_sc = np.asarray(norm_scores, dtype=np.float64)
            sw = np.power(0.99, np.arange(hist_sc.shape[0] - 1, -1, -1, dtype=np.float64))
            n_eff = float((np.sum(sw) ** 2) / np.sum(sw ** 2))
            sc_c = np.maximum(ewma_vol, 3.0)

            for s_i in range(S):
                q90 = _weighted_quantile(hist_sc[:, s_i], sw, min(0.995, 0.90 * (1.0 + 1.0 / n_eff))) * float(np.exp(log_m90[s_i]))
                q95 = _weighted_quantile(hist_sc[:, s_i], sw, min(0.995, 0.95 * (1.0 + 1.0 / n_eff))) * float(np.exp(log_m95[s_i]))
                aci_lo90[k, s_i] = p_prism[s_i] - q90 * sc_c[s_i]
                aci_hi90[k, s_i] = p_prism[s_i] + q90 * sc_c[s_i]
                aci_lo95[k, s_i] = p_prism[s_i] - q95 * sc_c[s_i]
                aci_hi95[k, s_i] = p_prism[s_i] + q95 * sc_c[s_i]

                # Parametric EWMA-GARCH Gaussian corridor around RW
                gar_lo90[k, s_i] = p_rw[s_i] - 1.6448536269514722 * sc_c[s_i]
                gar_hi90[k, s_i] = p_rw[s_i] + 1.6448536269514722 * sc_c[s_i]
                gar_lo95[k, s_i] = p_rw[s_i] - 1.959963984540054 * sc_c[s_i]
                gar_hi95[k, s_i] = p_rw[s_i] + 1.959963984540054 * sc_c[s_i]

                # Static Expanding-Window Gaussian RW baseline (strictly s + h <= t_orig)
                rw_hist = np.array([spreads[s + h, s_i] - spreads[s, s_i] for s in s_idx], dtype=np.float64)
                sd_rw = max(float(np.std(rw_hist, ddof=1)), 3.0)
                gau_lo90[k, s_i] = p_rw[s_i] - 1.6448536269514722 * sd_rw
                gau_hi90[k, s_i] = p_rw[s_i] + 1.6448536269514722 * sd_rw
                gau_lo95[k, s_i] = p_rw[s_i] - 1.959963984540054 * sd_rw
                gau_hi95[k, s_i] = p_rw[s_i] + 1.959963984540054 * sd_rw

        out_by_h[h_key] = {
            "y_true": y_true,
            "preds": preds,
            "aci_lo90": aci_lo90,
            "aci_hi90": aci_hi90,
            "aci_lo95": aci_lo95,
            "aci_hi95": aci_hi95,
            "gar_lo90": gar_lo90,
            "gar_hi90": gar_hi90,
            "gar_lo95": gar_lo95,
            "gar_hi95": gar_hi95,
            "gau_lo90": gau_lo90,
            "gau_hi90": gau_hi90,
            "gau_lo95": gau_lo95,
            "gau_hi95": gau_hi95,
        }

    return {
        "m_oos_dates": m_dates[oos_t0:],
        "by_h": out_by_h,
    }
