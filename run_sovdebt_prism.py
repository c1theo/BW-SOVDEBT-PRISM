"""
BW-SOVDEBT-PRISM: Main Benchmark Runner & Dual-Task Hostile Future-Corruption Audit.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import copy
import json
import pathlib
import time
from typing import Dict, List

import numpy as np

from sovdebt_data import (
    OOS_START,
    SAMPLE_END,
    SAMPLE_START,
    SOV_VEHICLES,
    SPREAD_NAMES,
    load_sovdebt_panels,
)
from sovdebt_metrics import (
    compute_sov_portfolio_series,
    evaluate_sov_portfolio,
    evaluate_sovereign_corridors,
    evaluate_spread_forecasts,
)
from sovdebt_prism_engine import (
    SOV_MODELS,
    SPREAD_MODELS,
    run_task_a_sov_backtest,
    run_task_b_spread_backtest,
)

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def run_hostile_corruption_audit(
    panels: Dict[str, object],
    base_a: Dict[str, object],
    base_b: Dict[str, object],
    cutoff: str = "2015-01",
) -> Dict[str, object]:
    """Corrupt ALL sovereign returns, yields, spreads, and macro series >= cutoff and verify 0.000000e+00 drift."""
    m_dates: List[str] = panels["m_dates"]  # type: ignore[assignment]
    c_idx = m_dates.index(cutoff)
    pre_oos = base_a["m_oos_dates"].index(cutoff)

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20261226)
    corrupted["sov_excess_ret"][c_idx:] = rng.uniform(-0.55, 1.40, size=corrupted["sov_excess_ret"][c_idx:].shape)
    corrupted["sov_daily_rv"][c_idx:] = rng.uniform(0.45, 2.80, size=corrupted["sov_daily_rv"][c_idx:].shape)
    corrupted["spreads_bps"][c_idx:] += 950.0
    corrupted["y10_mat"][c_idx:] += 18.0
    for k in ["y10_us", "y10_uk", "y10_de", "y10_it", "y10_es", "y10_jp",
              "r3m_us", "r3m_uk", "r3m_ez", "slope_us", "slope_uk", "slope_ez", "slope_g6",
              "vix", "dgs10", "dgs2", "baa10", "cpi_yoy", "unrate"]:
        corrupted[k][c_idx:] += 22.0

    ca = run_task_a_sov_backtest(corrupted, run_ml=True)
    cb = run_task_b_spread_backtest(corrupted, run_ml=True)

    max_a = 0.0
    for m in SOV_MODELS:
        d = float(np.max(np.abs(base_a["weights"][m][:pre_oos] - ca["weights"][m][:pre_oos])))
        max_a = max(max_a, d)

    max_b = 0.0
    for h_key in ["h1m", "h3m", "h6m"]:
        hb_base = base_b["by_h"][h_key]
        hb_cor = cb["by_h"][h_key]
        for m in SPREAD_MODELS:
            d = float(np.max(np.abs(hb_base["preds"][m][:pre_oos] - hb_cor["preds"][m][:pre_oos])))
            max_b = max(max_b, d)
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95", "gar_lo90", "gar_hi90", "gau_lo90", "gau_hi90"]:
            d = float(np.max(np.abs(hb_base[bk][:pre_oos] - hb_cor[bk][:pre_oos])))
            max_b = max(max_b, d)

    tot = max(max_a, max_b)
    return {
        "cutoff": cutoff,
        "n_pre_oos": pre_oos,
        "max_task_a_drift": max_a,
        "max_task_b_drift": max_b,
        "max_total_drift": tot,
        "pass": bool(tot == 0.0),
    }


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    panels = load_sovdebt_panels()
    res_a = run_task_a_sov_backtest(panels, run_ml=True)
    res_b = run_task_b_spread_backtest(panels, run_ml=True)

    m_oos_dates = res_a["m_oos_dates"]
    m_oos_ex = res_a["m_oos_excess_ret"]
    prism_net10, _ = compute_sov_portfolio_series(res_a["weights"]["BW_SOVDEBT_PRISM"], m_oos_ex, tc_bps=10.0)

    task_a_res: Dict[str, Dict[str, object]] = {}
    net10_dict: Dict[str, np.ndarray] = {}
    net25_dict: Dict[str, np.ndarray] = {}
    for m in SOV_MODELS:
        w = res_a["weights"][m]
        r10, _ = compute_sov_portfolio_series(w, m_oos_ex, tc_bps=10.0)
        r25, _ = compute_sov_portfolio_series(w, m_oos_ex, tc_bps=25.0)
        net10_dict[m] = r10
        net25_dict[m] = r25
        ref = None if m == "BW_SOVDEBT_PRISM" else prism_net10
        task_a_res[m] = evaluate_sov_portfolio(w, m_oos_ex, m_oos_dates, ref_net10=ref)

    task_b_forecasts: Dict[str, Dict[str, object]] = {}
    task_b_corridors: Dict[str, Dict[str, object]] = {}
    for h in [1, 3, 6]:
        h_key = f"h{h}m"
        hb = res_b["by_h"][h_key]
        y_t = hb["y_true"]
        y_rw = hb["preds"]["Random_Walk_Spread"]
        task_b_forecasts[h_key] = {
            m: evaluate_spread_forecasts(y_t, hb["preds"][m], y_rw, SPREAD_NAMES, horizon_m=h)
            for m in SPREAD_MODELS
        }
        task_b_corridors[h_key] = {
            "aci_90": evaluate_sovereign_corridors(y_t, hb["aci_lo90"], hb["aci_hi90"], 0.10, SPREAD_NAMES),
            "garch_90": evaluate_sovereign_corridors(y_t, hb["gar_lo90"], hb["gar_hi90"], 0.10, SPREAD_NAMES),
            "gauss_90": evaluate_sovereign_corridors(y_t, hb["gau_lo90"], hb["gau_hi90"], 0.10, SPREAD_NAMES),
            "aci_95": evaluate_sovereign_corridors(y_t, hb["aci_lo95"], hb["aci_hi95"], 0.05, SPREAD_NAMES),
            "garch_95": evaluate_sovereign_corridors(y_t, hb["gar_lo95"], hb["gar_hi95"], 0.05, SPREAD_NAMES),
            "gauss_95": evaluate_sovereign_corridors(y_t, hb["gau_lo95"], hb["gau_hi95"], 0.05, SPREAD_NAMES),
        }

    task_b_pooled: Dict[str, Dict[str, float]] = {}
    for m in SPREAD_MODELS:
        r1 = task_b_forecasts["h1m"][m]
        r3 = task_b_forecasts["h3m"][m]
        r6 = task_b_forecasts["h6m"][m]
        task_b_pooled[m] = {
            "mean_3h_rmse_bps": float((r1["mean_rmse_bps"] + r3["mean_rmse_bps"] + r6["mean_rmse_bps"]) / 3.0),
            "mean_3h_rel_rw": float((r1["rel_rw"] + r3["rel_rw"] + r6["rel_rw"]) / 3.0),
        }

    audit_2015 = run_hostile_corruption_audit(panels, res_a, res_b, cutoff="2015-01")
    elapsed = time.perf_counter() - t0

    summary = {
        "benchmark_name": "BW-SOVDEBT-PRISM",
        "authors": "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)",
        "license": "CC-BY-4.0",
        "data_files_hashed": 31,
        "sov_vehicles": SOV_VEHICLES,
        "spread_names": SPREAD_NAMES,
        "sample_window": f"{SAMPLE_START}..{SAMPLE_END}",
        "oos_window": f"{OOS_START}..{SAMPLE_END}",
        "n_oos_months": len(m_oos_dates),
        "sov_diagnostics": panels["sov_diagnostics"],
        "task_a_sov_results": task_a_res,
        "task_b_spread_pooled": task_b_pooled,
        "task_b_spread_forecasts": task_b_forecasts,
        "task_b_corridors": task_b_corridors,
        "hostile_audit_2015": audit_2015,
        "runtime_sec": round(elapsed, 2),
    }

    (RESULTS_DIR / "bw_sovdebt_prism_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    npz_payload = {
        "m_oos_dates": np.array(m_oos_dates),
        "sov_vehicles": np.array(SOV_VEHICLES),
        "spread_names": np.array(SPREAD_NAMES),
        "m_oos_excess_ret": m_oos_ex,
        "stress_trace": res_a["stress_trace"],
    }
    for m in SOV_MODELS:
        npz_payload[f"W_{m}"] = res_a["weights"][m]
        npz_payload[f"net10_{m}"] = net10_dict[m]
        npz_payload[f"net25_{m}"] = net25_dict[m]
    for h_key in ["h1m", "h3m", "h6m"]:
        hb = res_b["by_h"][h_key]
        npz_payload[f"{h_key}_y_true"] = hb["y_true"]
        for m in SPREAD_MODELS:
            npz_payload[f"{h_key}_pred_{m}"] = hb["preds"][m]
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95",
                   "gar_lo90", "gar_hi90", "gar_lo95", "gar_hi95",
                   "gau_lo90", "gau_hi90", "gau_lo95", "gau_hi95"]:
            npz_payload[f"{h_key}_{bk}"] = hb[bk]

    np.savez_compressed(RESULTS_DIR / "sovdebt_oos.npz", **npz_payload)

    print(f"\n[BW-SOVDEBT-PRISM] Completed in {elapsed:.1f}s")
    print(f"Hostile Audit (>=2015-01): max_drift={audit_2015['max_total_drift']:.6e} PASS={audit_2015['pass']}\n")
    print("=== TASK A: Multi-Country Sovereign & Global/EM Bond Allocation (2005-2025, 252 OOS mos) ===")
    print(f"{'Model (sum|w_i|<=1.0)':21s} | {'SR10':>6s} | {'SR25':>6s} | {'Sort':>5s} | {'MaxDD':>7s} | {'Calm':>5s} | {'TO/yr':>6s} | {'11Eur':>6s} | {'20Cov':>6s} | {'22Glt':>6s} | {'22Bnd':>6s} | {'JK p':>7s}")
    print("-" * 121)
    for m in sorted(SOV_MODELS, key=lambda x: task_a_res[x]["net_sharpe_10bp"], reverse=True):
        r = task_a_res[m]
        c = r["crises"]
        print(
            f"{m:21s} | {r['net_sharpe_10bp']:+6.3f} | {r['net_sharpe_25bp']:+6.3f} | {r['sortino_10bp']:+5.2f} | "
            f"{r['max_dd_10bp_pct']:+6.1f}% | {r['calmar_10bp']:5.2f} | {r['ann_turnover_pct']:5.0f}% | "
            f"{c['euro_debt_2011_12']['cum_ret_pct']:+5.1f}% | {c['covid_2020']['cum_ret_pct']:+5.1f}% | "
            f"{c['uk_gilt_2022']['cum_ret_pct']:+5.1f}% | {c['bond_bear_2022_24']['cum_ret_pct']:+5.1f}% | {r['jk_p_vs_prism']:7.4f}"
        )

    print("\n=== TASK B: Cross-Border Sovereign Spread Forecasting (IT-DE, ES-DE, FR-DE, UK-DE, UK-US; 1,260 obs/h) ===")
    print(f"{'Model':21s} | {'h=1m':>6s} | {'DM1 p':>9s} | {'h=3m':>6s} | {'DM3 p':>9s} | {'h=6m':>6s} | {'DM6 p':>9s} | {'3H Mean':>7s}")
    print("-" * 92)
    for m in sorted(SPREAD_MODELS, key=lambda x: task_b_pooled[x]["mean_3h_rmse_bps"]):
        r1 = task_b_forecasts["h1m"][m]
        r3 = task_b_forecasts["h3m"][m]
        r6 = task_b_forecasts["h6m"][m]
        print(
            f"{m:21s} | {r1['mean_rmse_bps']:6.2f} | {r1['dm_p_vs_rw']:9.2e} | "
            f"{r3['mean_rmse_bps']:6.2f} | {r3['dm_p_vs_rw']:9.2e} | "
            f"{r6['mean_rmse_bps']:6.2f} | {r6['dm_p_vs_rw']:9.2e} | {task_b_pooled[m]['mean_3h_rmse_bps']:7.2f}"
        )

    print("\n=== TASK B: Sovereign Debt-Crisis Conformal Corridors (90% & 95%, bps) ===")
    for hk in ["h1m", "h3m", "h6m"]:
        for lvl in ["90", "95"]:
            ca = task_b_corridors[hk][f"aci_{lvl}"]
            cg = task_b_corridors[hk][f"garch_{lvl}"]
            cs = task_b_corridors[hk][f"gauss_{lvl}"]
            print(
                f"  {hk} {lvl}%: ACI Cov={ca['coverage_pct']:.2f}% (err {ca['coverage_err_pp']:.2f}pp) W={ca['winkler_bps']:.1f} "
                f"| GARCH Cov={cg['coverage_pct']:.2f}% W={cg['winkler_bps']:.1f} "
                f"| GaussRW Cov={cs['coverage_pct']:.2f}% W={cs['winkler_bps']:.1f}"
            )


if __name__ == "__main__":
    main()
