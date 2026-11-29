# Amortized Contextual Inference, Ratchet Pollution, and the Quasi-Pivotal Representation Bottleneck in Cross-Sectional Structural Break Detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24647105.svg)](https://doi.org/10.5281/zenodo.24647105)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0001--5306--6383-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0001-5306-6383)
[![SSRN](https://img.shields.io/badge/SSRN-7766718-1B365D)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7766718)

**Official Data & Code Replication Archive**  
**Author:** Darío Hernández Balladares (`d.hernandez@qaibit.com` · [ORCID: 0009-0001-5306-6383](https://orcid.org/0009-0001-5306-6383))  
**Institution:** Qaibit Research and Innovation · Paseo de la Castellana 257, 28046 Madrid, Spain  
**Working Paper Records:** [Zenodo DOI: `10.5281/zenodo.24647105`](https://doi.org/10.5281/zenodo.24647105) · [SSRN Abstract `7766718`](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7766718)  
**Compiled PDFs:** [`paper/econometrica_breakpfn.pdf`](paper/econometrica_breakpfn.pdf) (20 pages) · [`paper/econometrica_breakpfn_slides.pdf`](paper/econometrica_breakpfn_slides.pdf) (16:9 Beamer slides)

---

## 1. Overview

This repository contains the complete source code, compiled streaming Numba/PyTorch operators, five-fold out-of-fold predictions ($5{,}036{,}517$ online ticks across $10{,}000$ series), $100$-stream holdout predictions ($50{,}983$ online ticks), and series-clustered Hájek–DeLong influence-function evaluators needed to replicate all tables, figures, and formal hypothesis tests of the paper alongside the compiled manuscript and presentation PDFs.

### Core Contributions Replicated in This Archive
1. **Cross-Sectional Ratchet Pollution ($\mathcal{H}_1$, Proposition 1 & Figure 1):** Proves and empirically verifies that under cross-sectional null innovation-scale heterogeneity, monotone running-maximum stopping accumulators inflate unbroken null scores at a logarithmic Euler–Mascheroni rate and degrade non-grid cross-sectional `wTS-AUC` by **$-85.9\text{ bps}$** ($z = -8.40$, $p = 4.4 \times 10^{-17}$) on `Ref-Cascade` and **$-82.9\text{ bps}$** ($z = -5.68$) on `QP-ICAN`.
2. **Synthetic-Prior Contextual Regularization ($\mathcal{H}_2$, `BreakPFN`, Panel B of Table 1 & Figure 2):** Demonstrates that pretraining a selective state-space cross-attention operator (`BreakPFN`, $48$ boundary-safe Laplace–PIT channels) on a compact domain prior of $12{,}000$ synthetic stochastic processes plus exact $\mathbb{Z}_2$ Reynolds averaging (`M3`, zero teacher) eliminates unpretrained prototype overfitting (**$+333.1\text{ bps}$** over `M2`, $z = 7.96$) and outperforms classical `Page-CUSUM` ($+438.2\text{ bps}$) and `Shiryaev–Roberts` ($+220.8\text{ bps}$) with exact $0.0\text{ bps}$ sign-reflection bias.
3. **Quasi-Pivotal Representation Bottleneck ($\mathcal{H}_3$, `QP-ICAN`, Panel C of Table 1 & Figure 3):** Shows that in sub-asymptotic monitoring regimes ($79.4\%$ of true breaks with retrospective $p_{\mathrm{KS}} > 0.05$), feeding $180$ AR–GARCH whitened and nonparametric rank/scale/dwell summary statistics conditioned on $K=16$ leak-free pre-break pseudo-online anchors into `QP-ICAN` yields **$+451.4\text{ bps}$** without a teacher (`M5`: $62.09\%$, $z = 8.27$) and **$+548.3\text{ bps}$** with distillation (`M6`: $64.54\%$ non-grid; $66.20\%$ full benchmark), matching a standalone five-branch GBDT+MLP ensemble (`S1`: $64.11\%$, $p = 0.15$) while delivering a **$54\times$ four-thread CPU inference speedup** ($7.6\text{ min}$ vs. $411.8\text{ min}$).

---

## 2. Repository Structure

```text
breakpfn/
├── README.md                              # Replication instructions and code-to-paper map
├── CITATION.cff                           # Bibliographic citation metadata
├── LICENSE                                # MIT (software) + CC-BY-4.0 (manuscript & slides)
├── requirements.txt                       # Pinned Python scientific dependencies
├── Makefile                               # One-command targets (`make verify`, `make figures`)
├── reproduce_all.sh                       # Push-button verification + vector figure generation script
├── paper/
│   ├── econometrica_breakpfn.pdf          # Compiled 20-page manuscript PDF
│   ├── econometrica_breakpfn_slides.pdf   # Compiled Beamer presentation PDF
│   └── figures/                           # Vector PDF figures (Figures 1, 2, and 3)
├── src/
│   ├── delong_clustered.py                # Tie-adjusted wTS-AUC & series-clustered Hájek-DeLong SEs (Eqs. 1-2)
│   ├── baselines.py                       # Page Joint CUSUM (C1) & Shiryaev-Roberts Mixture (C2) (App. B.1)
│   ├── grid_lr.py                         # Closed-form float32 LLL lattice detector & Bernoulli SR (App. B.2)
│   ├── raw_laplace_fe.py                  # 48-channel boundary-safe Laplace-PIT tokenizer (Sec. 4.1, Eq. 3)
│   ├── synth_prior.py                     # 6-family synthetic stochastic-process prior generator (Sec. 4.1)
│   ├── qp_summaries.py                    # 180-channel AR-GARCH whitened & rank summary engine (Sec. 4.2)
│   └── contextual_ssm_net.py              # Dilated selective SSM + 4-head prototype cross-attention + Z2 net (Sec. 4.3)
├── scripts/
│   ├── verify_paper_results.py            # Recomputes all Table 1, DeLong z-stats, and audits in ~10 seconds
│   ├── build_figures.py                   # Regenerates all vector PDF figures (Figures 1-3)
│   ├── prepare_benchmark_data.py          # Converts raw ADIA Lab Parquet files -> ragged caches & Grid-LR
│   ├── train_eval_breakpfn.py             # End-to-end synthetic pretraining & 5-fold CV for B0, M1-M4
│   └── train_eval_qpican.py               # End-to-end 180-channel extraction & 5-fold CV for M5 and M6
└── results/
    ├── econometrica_rigor_audit.json      # Complete audited metrics dictionary
    ├── benchmark_metadata.npz             # Stream lengths (H, L), break times (tau), folds, regimes, Grid-LR
    ├── holdout_100_predictions.npz        # All-tick Holdout-100 predictions (+x and -x) for all 11 models
    └── oof_*.npz                          # 5-fold out-of-fold predictions (5,036,517 ticks) for C1..Ref-Cascade
```

---

## 3. System Requirements & Installation

* **Python:** `3.10+` (`numpy`, `scipy`, `numba`, `torch`, `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`, `matplotlib`).
* **Hardware:** Any modern multi-core CPU (benchmark latencies in Figure 3b were measured on a 4-thread Apple M3 CPU with 16 GB RAM; no GPU is required).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 4. Push-Button Replication (Level A — ~15 Seconds, Zero External Downloads)

In accordance with journal data-availability best practices — and while respecting ADIA Lab / CrunchDAO's raw time-series redistribution terms — `results/` ships with stream-level metadata (`H_i`, `L_i`, `tau_i`, 5-fold `GroupKFold` assignments, `Grid-LR` log-likelihood ratios, disjoint regime indicators) and exact all-tick out-of-fold predictions ($5{,}036{,}517$ main-panel ticks and $50{,}983$ holdout ticks) across all eleven specifications (`C1` through `Ref-Cascade`).

Run the entire econometric verification and vector figure generation pipeline with a single command:

```bash
./reproduce_all.sh
```

Or step-by-step:

```bash
# 1. Recompute Table 1, exact series-clustered Hájek-DeLong SEs (Eq. 2), and all paired z-statistics (~10s)
python3 -B scripts/verify_paper_results.py

# 2. Regenerate all vector PDF figures (Figures 1-3)
python3 -B scripts/build_figures.py
```

---

## 5. Full Raw-to-Results Retraining (Level B — From Official ADIA Lab Parquet Dataset)

To re-extract every feature channel from raw time series and retrain `BreakPFN` (`B0`, `M1`–`M4`) and `QP-ICAN` (`M5`, `M6`) from random initialization across all five `GroupKFold` splits:

1. **Obtain Official Benchmark Parquet Files:** Download `X_train.parquet`, `y_train_index.parquet`, `X_test.reduced.parquet`, and `y_test_index.reduced.parquet` from the [ADIA Lab Structural Break Real-Time Challenge on CrunchDAO](https://hub.crunchdao.com/competitions/structural-break-real-time) (`crunch setup`) and place them in `./data/raw/`.
2. **Prepare Ragged Caches & Closed-Form Lattice Screening (`Grid-LR`):**
   ```bash
   python3 -B scripts/prepare_benchmark_data.py --raw-dir ./data/raw --cache-dir ./data/cache
   ```
3. **Train & Evaluate Raw-Stream Contextual Models (`B0`, `M1`–`M4`, Section 4.1):**
   ```bash
   python3 -B scripts/train_eval_breakpfn.py
   ```
   *(Tokenizes $10{,}000$ real streams into $48$ Laplace–PIT channels, generates $12{,}000$ synthetic stochastic-process trajectories from `src/synth_prior.py`, pretrains `BreakPFN`, and runs five-fold CV with exact $\mathbb{Z}_2$ Reynolds averaging.)*
4. **Train & Evaluate Quasi-Pivotal Summary Models (`M5: QP-ICAN-Pure` & `M6: QP-ICAN-Distill`, Section 4.2):**
   ```bash
   python3 -B scripts/train_eval_qpican.py
   ```
   *(Extracts $180$ AR–GARCH whitened and nonparametric summary channels on $\pm x$ plus $K=16$ leak-free pre-break pseudo-online anchors, then fits teacher-free `M5` and distilled `M6` across all five folds.)*

---

## 6. Code-to-Manuscript Mapping

| Manuscript Component | Equation / Section | Implementation File |
| :--- | :--- | :--- |
| Tie-adjusted `wTS-AUC` & Series-Clustered Hájek–DeLong SE | Sec. 3.1, Eqs. (1)–(2) | [`src/delong_clustered.py`](src/delong_clustered.py) |
| Leaky vs. monotone running-maximum ratchet $R_{i,t}(\gamma)$ | Sec. 3.2, Prop. 1 & Fig. 1b | [`src/delong_clustered.py`](src/delong_clustered.py) (`apply_leaky_ratchet_nb`) |
| Boundary-safe Laplace–PIT 48-channel tokenizer | Sec. 4.1, Eq. (3) | [`src/raw_laplace_fe.py`](src/raw_laplace_fe.py) |
| Six-family synthetic stochastic-process prior ($12{,}000$ series) | Sec. 4.1 | [`src/synth_prior.py`](src/synth_prior.py) |
| 180-channel AR–GARCH whitened & rank/dwell summaries | Sec. 4.2 | [`src/qp_summaries.py`](src/qp_summaries.py) |
| Dilated selective SSM + 4-head cross-attention + $\mathbb{Z}_2$ Reynolds | Sec. 4.3 | [`src/contextual_ssm_net.py`](src/contextual_ssm_net.py) |
| Classical `Page-CUSUM` (`C1`) & `Shiryaev–Roberts` (`C2`) | App. B.1 | [`src/baselines.py`](src/baselines.py) |
| Closed-form `float32` LLL lattice detector (`Grid-LR`) | App. B.2 | [`src/grid_lr.py`](src/grid_lr.py) |
| Table 1, paired DeLong $z$-tests, subgroup & nested-CV audits | Sec. 5.1–6 | [`scripts/verify_paper_results.py`](scripts/verify_paper_results.py) |

---

## 7. Citation

```bibtex
@techreport{hernandez2026breakpfn,
  title       = {Amortized Contextual Inference, Ratchet Pollution, and the Quasi-Pivotal Representation Bottleneck in Cross-Sectional Structural Break Detection},
  author      = {Hern{\'a}ndez Balladares, Dar{\'i}o},
  institution = {Qaibit Research and Innovation},
  address     = {Madrid, Spain},
  year        = {2026},
  month       = nov,
  doi         = {10.5281/zenodo.24647105},
  url         = {https://doi.org/10.5281/zenodo.24647105}
}
```
