# BW-SOVDEBT-PRISM

**29-Year Zero-Leakage Global Sovereign Debt Allocation, Eurozone/UK Gilt Crisis Contagion, and Conformal Sovereign-Risk Corridors (1997-2025)**

**Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** MIT (Code) / CC-BY-4.0 (Preprint #114 & Figures)

![BW-SOVDEBT-PRISM Dashboard](results/bw_sovdebt_prism_dashboard.png)

## Verified Out-of-Sample Highlights (Exact `0.000000e+00` Hostile Future-Corruption Drift)

- **Official 31-File SHA-256 Pinned Corpus (`data/manifest_sha256.json`):** 10 FRED/OECD 10-Year Sovereign Yields (`US, UK, DE, FR, IT, ES, JP, CA, AU, NZ`), 6 OECD 3-Month Interbank Rates, 6 FRED daily/monthly macro-stress indicators, and 9 daily institutional US, Global Developed, and EM sovereign bond funds (`VUSTX, VFITX, FGOVX, RPIBX, PFORX, TGBAX, PREMX, FNMIX` excess over `VFISX`; `1997-01` to `2025-12`, `348` months; `252` OOS months `2005-01` to `2025-12`).
- **Task A (8 Sovereign Models, `sum |w_i| <= 1.0`, `10/25 bps` TC):** `BW_SOVDEBT_PRISM` ranks **#1 of 8** on Net Sharpe @ 10 bps (`+0.490`), Net Sharpe @ 25 bps (`+0.454`), Sortino (`+0.69`), and **#1 lowest Max Drawdown (`-7.4%`, `2.73x` smaller than Naive Sovereign Carry `-20.2%` and `3.61x` smaller than BuyHold Global Sovereign `-26.7%`)** across all 4 crises (`2011-12 Euro Debt +6.7%`, `2020 COVID -2.9%`, `2022 UK Mini-Budget Gilt -1.4%`, `2022-24 Bond Bear -4.9%`).
- **Task B (5 Cross-Border Spreads `IT-DE, ES-DE, FR-DE, UK-DE, UK-US`, `1,260` obs/h across `h=1m, 3m, 6m`):** Confirms sovereign-spread Meese-Rogoff efficiency (`RW 26.55 bps`), ranks **#1 among all 5 non-RW models** (`27.06 bps`), and sweeps **6-for-6 unanimous #1** in Multiplicative ACI Conformal Coverage Calibration (`h=1m: 90.00% / 95.08%`, cutting GaussRW Winkler `-13.1% / -19.3%`).
- **Reproduce & Verify:** `python -m pytest -v test_sovdebt_prism_op16.py` (`6/6 PASS`, `0` warnings).
