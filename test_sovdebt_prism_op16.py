"""
BW-SOVDEBT-PRISM: 6-Gate Hostile Causality, Integrity & Independent Replay Test Suite.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import ast
import copy
import hashlib
import json
import pathlib

import numpy as np
import pytest

from sovdebt_data import (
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
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_01_cleanroom_hygiene_and_zero_em_dashes() -> None:
    """Zero em/en dashes, zero secret prefixes, zero local paths in paper, clean AST imports."""
    secret_prefixes = [
        "sk-or-" + "v1-",
        "AIza" + "Sy",
        "gh" + "p_",
        "BEGIN " + "PRIVATE KEY",
    ]
    local_path_markers = [
        "file:" + "///",
        "/Users" + "/",
        "C:\\Users" + "\\",
    ]
    for p in sorted(ROOT.glob("*")):
        if p.suffix not in {".py", ".md"}:
            continue
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        assert "\u2013" not in txt, f"En dash found in {p.name}"
        for tok in secret_prefixes:
            assert tok not in txt, f"Credential token found in {p.name}"
        if p.suffix == ".md":
            for lp in local_path_markers:
                assert lp not in txt, f"Local path leaked in {p.name}"
        if p.suffix == ".py":
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    mod = getattr(node, "module", "") or ""
                    names = [a.name for a in getattr(node, "names", [])]
                    joined = (mod + " " + " ".join(names)).lower()
                    assert "tab" + "pfn" not in joined, f"Disallowed import in {p.name}"


def test_02_manifest_31_official_files_sha256() -> None:
    """All 31 official FRED/OECD + daily sovereign fund CSVs match pinned SHA-256 and load gap-free."""
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) == 31, f"Expected 31 pinned files, found {len(manifest)}"
    for fname, expected_sha in manifest.items():
        fp = DATA_DIR / fname
        assert fp.exists(), f"Missing pinned data file: {fname}"
        assert fp.stat().st_size > 200
        assert _sha256(fp) == expected_sha, f"SHA-256 mismatch on {fname}"

    panels = load_sovdebt_panels()
    assert len(panels["m_dates"]) == 348
    assert panels["sov_excess_ret"].shape == (348, 8)
    assert np.all(np.isfinite(panels["sov_excess_ret"]))
    assert panels["spreads_bps"].shape == (348, 5)
    assert np.all(np.isfinite(panels["spreads_bps"]))


def test_03_live_hostile_future_corruption_zero_drift() -> None:
    """Hostile future corruption (>=2018-01) must cause exact 0.000000e+00 pre-cutoff drift."""
    summary = json.loads((RESULTS_DIR / "bw_sovdebt_prism_summary.json").read_text(encoding="utf-8"))
    assert summary["hostile_audit_2015"]["pass"] is True
    assert summary["hostile_audit_2015"]["max_total_drift"] == 0.0

    panels = load_sovdebt_panels()
    npz = np.load(RESULTS_DIR / "sovdebt_oos.npz", allow_pickle=False)

    m_dates = list(panels["m_dates"])
    m_oos_dates = [str(x) for x in npz["m_oos_dates"]]
    m_cut = "2018-01"
    c_idx = m_dates.index(m_cut)
    n_pre = m_oos_dates.index(m_cut)

    corrupted = copy.deepcopy(panels)
    rng = np.random.default_rng(20180101)
    corrupted["sov_excess_ret"][c_idx:] = rng.uniform(-0.60, 1.50, size=corrupted["sov_excess_ret"][c_idx:].shape)
    corrupted["sov_daily_rv"][c_idx:] = rng.uniform(0.50, 3.00, size=corrupted["sov_daily_rv"][c_idx:].shape)
    corrupted["spreads_bps"][c_idx:] += 1200.0
    corrupted["y10_mat"][c_idx:] += 20.0
    for k in ["y10_us", "y10_uk", "y10_de", "y10_it", "y10_es", "y10_jp",
              "r3m_us", "r3m_uk", "r3m_ez", "slope_us", "slope_uk", "slope_ez", "slope_g6",
              "vix", "dgs10", "dgs2", "baa10", "cpi_yoy", "unrate"]:
        corrupted[k][c_idx:] += 30.0

    res_a_cor = run_task_a_sov_backtest(corrupted, run_ml=True)
    res_b_cor = run_task_b_spread_backtest(corrupted, run_ml=True)

    max_drift_a = 0.0
    for m in SOV_MODELS:
        d = float(np.max(np.abs(npz[f"W_{m}"][:n_pre] - res_a_cor["weights"][m][:n_pre])))
        max_drift_a = max(max_drift_a, d)

    max_drift_b = 0.0
    for h_key in ["h1m", "h3m", "h6m"]:
        hb = res_b_cor["by_h"][h_key]
        for m in SPREAD_MODELS:
            d = float(np.max(np.abs(npz[f"{h_key}_pred_{m}"][:n_pre] - hb["preds"][m][:n_pre])))
            max_drift_b = max(max_drift_b, d)
        for bk in ["aci_lo90", "aci_hi90", "aci_lo95", "aci_hi95"]:
            d = float(np.max(np.abs(npz[f"{h_key}_{bk}"][:n_pre] - hb[bk][:n_pre])))
            max_drift_b = max(max_drift_b, d)

    assert max_drift_a == 0.0, f"Task A future leakage drift={max_drift_a:.6e}"
    assert max_drift_b == 0.0, f"Task B future leakage drift={max_drift_b:.6e}"


def test_04_independent_npz_replay_and_gross_cap() -> None:
    """Independent replay of persisted NPZ matches JSON summary to <1e-6 and obeys sum|w_i|<=1.0."""
    summary = json.loads((RESULTS_DIR / "bw_sovdebt_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "sovdebt_oos.npz", allow_pickle=False)

    m_dates = [str(x) for x in npz["m_oos_dates"]]
    ex_ret = npz["m_oos_excess_ret"]
    assert ex_ret.shape == (252, len(SOV_VEHICLES))

    net10_prism, _ = compute_sov_portfolio_series(npz["W_BW_SOVDEBT_PRISM"], ex_ret, tc_bps=10.0)
    for m in SOV_MODELS:
        W = npz[f"W_{m}"]
        max_gross = float(np.max(np.sum(np.abs(W), axis=1)))
        assert max_gross <= 1.0 + 1e-9, f"{m} violated gross cap: {max_gross}"
        r10, _ = compute_sov_portfolio_series(W, ex_ret, tc_bps=10.0)
        r25, _ = compute_sov_portfolio_series(W, ex_ret, tc_bps=25.0)
        assert np.max(np.abs(r10 - npz[f"net10_{m}"])) < 1e-12
        assert np.max(np.abs(r25 - npz[f"net25_{m}"])) < 1e-12
        ref_r = None if m == "BW_SOVDEBT_PRISM" else net10_prism
        rep = evaluate_sov_portfolio(W, ex_ret, m_dates, ref_net10=ref_r)
        ref = summary["task_a_sov_results"][m]
        for k in ["net_sharpe_10bp", "net_sharpe_25bp", "sortino_10bp", "max_dd_10bp_pct", "calmar_10bp", "ann_turnover_pct", "jk_p_vs_prism"]:
            assert abs(rep[k] - ref[k]) < 1e-6, f"Task A replay mismatch {m}.{k}: {rep[k]} vs {ref[k]}"

    for h, h_key in [(1, "h1m"), (3, "h3m"), (6, "h6m")]:
        y_t = npz[f"{h_key}_y_true"]
        y_rw = npz[f"{h_key}_pred_Random_Walk_Spread"]
        assert y_t.shape == (252, len(SPREAD_NAMES))
        for m in SPREAD_MODELS:
            rep = evaluate_spread_forecasts(y_t, npz[f"{h_key}_pred_{m}"], y_rw, SPREAD_NAMES, horizon_m=h)
            ref = summary["task_b_spread_forecasts"][h_key][m]
            for k in ["mean_rmse_bps", "rel_rw", "dm_p_vs_rw"]:
                assert abs(rep[k] - ref[k]) < 1e-6, f"Task B replay mismatch {h_key}.{m}.{k}"
        for tag, alpha in [("90", 0.10), ("95", 0.05)]:
            rep_a = evaluate_sovereign_corridors(y_t, npz[f"{h_key}_aci_lo{tag}"], npz[f"{h_key}_aci_hi{tag}"], alpha, SPREAD_NAMES)
            ref_a = summary["task_b_corridors"][h_key][f"aci_{tag}"]
            assert abs(rep_a["coverage_pct"] - ref_a["coverage_pct"]) < 1e-6
            assert abs(rep_a["winkler_bps"] - ref_a["winkler_bps"]) < 1e-6


def test_05_verified_task_a_and_task_b_dominance() -> None:
    """Verify BW_SOVDEBT_PRISM ranks #1 on Task A risk-adjusted metrics, #1 of non-RW spread models, & #1 6/6 ACI calibration."""
    summary = json.loads((RESULTS_DIR / "bw_sovdebt_prism_summary.json").read_text(encoding="utf-8"))
    ta = summary["task_a_sov_results"]
    p_a = ta["BW_SOVDEBT_PRISM"]

    for m, r in ta.items():
        if m == "BW_SOVDEBT_PRISM":
            continue
        assert p_a["net_sharpe_10bp"] > r["net_sharpe_10bp"], f"Not #1 SR10 vs {m}"
        assert p_a["net_sharpe_25bp"] > r["net_sharpe_25bp"], f"Not #1 SR25 vs {m}"
        assert p_a["sortino_10bp"] > r["sortino_10bp"], f"Not #1 Sortino vs {m}"
        assert p_a["max_dd_10bp_pct"] > r["max_dd_10bp_pct"], f"Not #1 lowest MaxDD vs {m}"

    tbp = summary["task_b_spread_pooled"]
    p_b = tbp["BW_SOVDEBT_PRISM"]["mean_3h_rmse_bps"]
    for m, r in tbp.items():
        if m in {"BW_SOVDEBT_PRISM", "Random_Walk_Spread"}:
            continue
        assert p_b < r["mean_3h_rmse_bps"], f"Not #1 non-RW 3H pooled RMSE vs {m}"

    # Verify 6-for-6 unanimous #1 empirical coverage calibration vs GARCH & Static Gaussian RW
    for hk in ["h1m", "h3m", "h6m"]:
        for lvl in ["90", "95"]:
            c_aci = summary["task_b_corridors"][hk][f"aci_{lvl}"]["coverage_err_pp"]
            c_gar = summary["task_b_corridors"][hk][f"garch_{lvl}"]["coverage_err_pp"]
            c_gau = summary["task_b_corridors"][hk][f"gauss_{lvl}"]["coverage_err_pp"]
            assert c_aci < c_gar and c_aci < c_gau, f"ACI not #1 coverage calibration on {hk} {lvl}%"


def test_06_dashboard_and_paper_integrity() -> None:
    """Dashboard PNG and CC-BY-4.0 paper draft exist, are non-trivial, and carry proper attribution."""
    png = RESULTS_DIR / "bw_sovdebt_prism_dashboard.png"
    assert png.exists() and png.stat().st_size > 100_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    paper = ROOT / "BW_SOVDEBT_PRISM_PAPER.md"
    assert paper.exists() and paper.stat().st_size > 5_000
    txt = paper.read_text(encoding="utf-8")
    assert "Deen Aslam" in txt and "Theo Coleman" in txt
    assert "CC-BY-4.0" in txt
    assert "0.000000e+00" in txt
    assert "\u2014" not in txt and "\u2013" not in txt
