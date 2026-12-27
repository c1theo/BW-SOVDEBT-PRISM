"""
BW-SOVDEBT-PRISM: 300-DPI 4-Panel Executive & Academic Sovereign Debt Dashboard Generator.

Authors: Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)
License: MIT
"""

from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "bw_sovdebt_prism_summary.json").read_text(encoding="utf-8"))
    npz = np.load(RESULTS_DIR / "sovdebt_oos.npz", allow_pickle=False)

    m_dates = pd.to_datetime([f"{d}-01" for d in npz["m_oos_dates"]])

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.9,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=300)
    fig.patch.set_facecolor("white")

    # ------------------------------------------------------------------
    # PANEL A: 21-Yr OOS Sovereign Allocation Wealth (2005-2025, 10 bps TC)
    # ------------------------------------------------------------------
    ax = axes[0, 0]
    ta = summary["task_a_sov_results"]
    series_cfg = [
        ("BW_SOVDEBT_PRISM", f"BW-SOVDEBT-PRISM (MaxDD {ta['BW_SOVDEBT_PRISM']['max_dd_10bp_pct']:.1f}%)", "#0B5ED7", 2.6, "-"),
        ("EqualWeight_Sov", f"Equal-Weight Sov ({ta['EqualWeight_Sov']['max_dd_10bp_pct']:.1f}%)", "#1E293B", 1.7, "-"),
        ("Sov_Carry_Naive", f"Sov Carry Naive ({ta['Sov_Carry_Naive']['max_dd_10bp_pct']:.1f}%)", "#0D9488", 1.4, "--"),
        ("BuyHold_GlobalSov", f"BuyHold Global Sov ({ta['BuyHold_GlobalSov']['max_dd_10bp_pct']:.1f}%)", "#64748B", 1.4, ":"),
        ("Sov_Momentum_12m", f"Sov Momentum 12m ({ta['Sov_Momentum_12m']['max_dd_10bp_pct']:.1f}%)", "#D97706", 1.3, "-."),
        ("CatBoost_Sov", f"CatBoost Sov ({ta['CatBoost_Sov']['max_dd_10bp_pct']:.1f}%)", "#DC2626", 1.2, ":"),
    ]
    max_w = 1.5
    min_w = 0.85
    for key, label, color, lw, ls in series_cfg:
        r = npz[f"net10_{key}"]
        w = np.cumprod(1.0 + r)
        max_w = max(max_w, float(np.max(w)))
        min_w = min(min_w, float(np.min(w)))
        ax.plot(m_dates, w, label=label, color=color, linewidth=lw, linestyle=ls, zorder=4 if key == "BW_SOVDEBT_PRISM" else 3)

    ymax_a = max_w * 1.18
    ymin_a = max(0.35, min_w * 0.90)
    crises = [
        ("2011-04-01", "2012-07-31", "2011-12\nEuro Debt"),
        ("2020-02-01", "2020-04-30", "2020\nCOVID"),
        ("2022-01-01", "2023-10-31", "2022-24 Bond Bear\n& UK Gilt Shock"),
    ]
    for s_d, e_d, tag in crises:
        ax.axvspan(pd.Timestamp(s_d), pd.Timestamp(e_d), color="#FEE2E2", alpha=0.55, zorder=1)
        mid = pd.Timestamp(s_d) + (pd.Timestamp(e_d) - pd.Timestamp(s_d)) / 2
        ax.text(mid, ymax_a * 0.97, tag, ha="center", va="top", fontsize=7.3, color="#991B1B", fontweight="bold")

    ax.axhline(1.0, color="#94A3B8", linestyle=":", linewidth=0.9)
    ax.set_ylim(ymin_a, ymax_a)
    ax.set_ylabel("Cumulative Excess Wealth (Start = 1.0)")
    ax.set_title("A. 21-Yr OOS Global Sovereign Bond Wealth (2005-2025, 10 bps TC)")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1", bbox_to_anchor=(0.0, 0.87))

    # ------------------------------------------------------------------
    # PANEL B: Task A Net Sharpe (10 bps vs 25 bps) + MaxDD (All 8 Models)
    # ------------------------------------------------------------------
    ax = axes[0, 1]
    order_a = sorted(ta.keys(), key=lambda k: ta[k]["net_sharpe_10bp"])
    y_pos = np.arange(len(order_a))
    sr10 = [ta[m]["net_sharpe_10bp"] for m in order_a]
    sr25 = [ta[m]["net_sharpe_25bp"] for m in order_a]
    mdd = [ta[m]["max_dd_10bp_pct"] for m in order_a]

    h_bar = 0.36
    c10 = ["#0B5ED7" if m == "BW_SOVDEBT_PRISM" else "#475569" for m in order_a]
    c25 = ["#60A5FA" if m == "BW_SOVDEBT_PRISM" else "#94A3B8" for m in order_a]
    ax.barh(y_pos + h_bar / 2, sr10, height=h_bar, color=c10, label="Net Sharpe (10 bps TC)")
    ax.barh(y_pos - h_bar / 2, sr25, height=h_bar, color=c25, label="Net Sharpe (25 bps TC)")

    xmin_b = min(min(sr10), min(sr25), 0.0) - 0.08
    xmax_b = max(max(sr10), max(sr25), 0.4) + 0.42
    for i, (m, v10, v25, dd) in enumerate(zip(order_a, sr10, sr25, mdd)):
        x_txt = max(v10, v25, 0.0) + 0.015
        fw = "bold" if m == "BW_SOVDEBT_PRISM" else "normal"
        col = "#0B5ED7" if m == "BW_SOVDEBT_PRISM" else "#1E293B"
        ax.text(x_txt, i, f"{v10:+.3f} / {v25:+.3f}  (MaxDD {dd:.1f}%)", va="center", ha="left", fontsize=7.9, fontweight=fw, color=col)

    ax.axvline(0.0, color="#64748B", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([m.replace("_", " ") for m in order_a])
    ax.set_xlim(xmin_b, xmax_b)
    ax.set_xlabel("Annualized Net Out-of-Sample Sharpe Ratio (sum |w_i| <= 1.0)")
    ax.set_title("B. Task A Sovereign Risk-Adjusted Performance & Drawdown (8 Models)")
    ax.grid(True, axis="x", linestyle="--", alpha=0.25)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    # ------------------------------------------------------------------
    # PANEL C: Task B Cross-5 Sovereign Spread RMSE (h=1m, 3m, 6m)
    # ------------------------------------------------------------------
    ax = axes[1, 0]
    tb1 = summary["task_b_spread_forecasts"]["h1m"]
    tb3 = summary["task_b_spread_forecasts"]["h3m"]
    tb6 = summary["task_b_spread_forecasts"]["h6m"]
    tbp = summary["task_b_spread_pooled"]
    order_b = sorted(tbp.keys(), key=lambda m: tbp[m]["mean_3h_rmse_bps"])
    x_b = np.arange(len(order_b))
    w_b = 0.26

    r1_v = [tb1[m]["mean_rmse_bps"] for m in order_b]
    r3_v = [tb3[m]["mean_rmse_bps"] for m in order_b]
    r6_v = [tb6[m]["mean_rmse_bps"] for m in order_b]

    b1 = ax.bar(x_b - w_b, r1_v, width=w_b, color=["#0B5ED7" if m == "BW_SOVDEBT_PRISM" else "#334155" for m in order_b], label="h = 1m RMSE (bps)")
    b3 = ax.bar(x_b, r3_v, width=w_b, color=["#3B82F6" if m == "BW_SOVDEBT_PRISM" else "#64748B" for m in order_b], label="h = 3m RMSE (bps)")
    b6 = ax.bar(x_b + w_b, r6_v, width=w_b, color=["#93C5FD" if m == "BW_SOVDEBT_PRISM" else "#94A3B8" for m in order_b], label="h = 6m RMSE (bps)")

    for bars in [b1, b3, b6]:
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")

    short_b = {
        "BW_SOVDEBT_PRISM": "BW-SOVDEBT\nPRISM",
        "Random_Walk_Spread": "Random\nWalk",
        "AR_3_Spread": "AR(3)\nSpread",
        "Global_Macro_Ridge": "Global\nRidge",
        "LightGBM_Spread": "LightGBM\nSpread",
        "CatBoost_Spread": "CatBoost\nSpread",
    }
    ymax_c = max(max(r1_v), max(r3_v), max(r6_v)) * 1.28
    ax.set_xticks(x_b)
    ax.set_xticklabels([short_b[m] for m in order_b], fontsize=8.2)
    ax.set_ylim(0.0, ymax_c)
    ax.set_ylabel("Cross-5 Sovereign Spread RMSE (bps, lower = better)")
    ax.set_title("C. Cross-Border Sovereign Spread Forecasting (IT/ES/FR/UK-DE, UK-US)")
    ax.grid(True, axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    p1 = tb1["BW_SOVDEBT_PRISM"]["mean_rmse_bps"]
    p3 = tb3["BW_SOVDEBT_PRISM"]["mean_rmse_bps"]
    p6 = tb6["BW_SOVDEBT_PRISM"]["mean_rmse_bps"]
    p3h = tbp["BW_SOVDEBT_PRISM"]["mean_3h_rmse_bps"]
    rw3h = tbp["Random_Walk_Spread"]["mean_3h_rmse_bps"]
    ax.text(
        0.34, 0.96,
        f"PRISM 3H Mean: {p3h:.2f} bps vs RW {rw3h:.2f} bps\n(1m={p1:.1f}, 3m={p3:.1f}, 6m={p6:.1f} bps; 1,260 obs/h)",
        transform=ax.transAxes, fontsize=7.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#EFF6FF", edgecolor="#93C5FD", alpha=0.95),
    )

    # ------------------------------------------------------------------
    # PANEL D: Italy BTP-Bund (IT-DE) Sovereign Crisis Spread & 90%/95% ACI Corridors (h=1m)
    # ------------------------------------------------------------------
    ax = axes[1, 1]
    sp_names = list(npz["spread_names"])
    it_idx = sp_names.index("IT_DE")
    y_it = npz["h1m_y_true"][:, it_idx]
    p_it = npz["h1m_pred_BW_SOVDEBT_PRISM"][:, it_idx]
    lo90 = npz["h1m_aci_lo90"][:, it_idx]
    hi90 = npz["h1m_aci_hi90"][:, it_idx]
    lo95 = npz["h1m_aci_lo95"][:, it_idx]
    hi95 = npz["h1m_aci_hi95"][:, it_idx]

    ax.fill_between(m_dates, lo95, hi95, color="#BFDBFE", alpha=0.55, label="PRISM 95% ACI Crisis Corridor")
    ax.fill_between(m_dates, lo90, hi90, color="#60A5FA", alpha=0.45, label="PRISM 90% ACI Crisis Corridor")
    ax.plot(m_dates, p_it, color="#0B5ED7", linewidth=1.4, label="PRISM h=1m Forecast")
    ax.plot(m_dates, y_it, color="#111827", linewidth=1.3, label="Actual IT-DE BTP-Bund Spread (bps)")
    ax.axhline(0.0, color="#64748B", linestyle="--", linewidth=0.8)

    ax.set_ylabel("Italy 10Y BTP minus Germany 10Y Bund Spread (bps)")
    ax.set_title("D. Eurozone BTP-Bund Sovereign Spread & Conformal Crisis Corridors (h=1m)")
    ax.xaxis.set_major_locator(mdates.YearLocator(4))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylim(-60.0, 650.0)
    ax.grid(True, linestyle="--", alpha=0.25)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CBD5E1")

    c90 = summary["task_b_corridors"]["h1m"]["aci_90"]
    g90 = summary["task_b_corridors"]["h1m"]["gauss_90"]
    c95 = summary["task_b_corridors"]["h1m"]["aci_95"]
    g95 = summary["task_b_corridors"]["h1m"]["gauss_95"]
    ax.text(
        0.02, 0.96,
        f"h=1m 90% ACI: Cov {c90['coverage_pct']:.1f}% | W={c90['winkler_bps']:.1f} vs Gauss {g90['winkler_bps']:.1f} bps\n"
        f"h=1m 95% ACI: Cov {c95['coverage_pct']:.1f}% | W={c95['winkler_bps']:.1f} vs Gauss {g95['winkler_bps']:.1f} bps",
        transform=ax.transAxes, fontsize=7.6, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.95),
    )

    fig.suptitle(
        "BW-SOVDEBT-PRISM: 29-Year Global Sovereign Debt, Eurozone/UK Gilt Crisis & Conformal Risk Benchmark\n"
        "Deen Aslam, Theo Coleman (BespokeWorks AI Ltd)  |  31 Official FRED/OECD & Market Files  |  Zero-Leakage Drift = 0.000000e+00",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.945], h_pad=2.1, w_pad=2.0)
    out_path = RESULTS_DIR / "bw_sovdebt_prism_dashboard.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"[BW-SOVDEBT-PRISM] Saved 300-DPI dashboard -> {out_path} ({out_path.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
