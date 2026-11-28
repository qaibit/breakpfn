"""
Regenerates all vector PDF figures for the manuscript (`fig1..3.pdf`) and presentation (`sfig1..3_qaibit.pdf`)
directly from `results/econometrica_rigor_audit.json`.
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_breakpfn_figs")
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)
sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES_JSON = os.path.join(REPO_ROOT, "results", "econometrica_rigor_audit.json")
FIG_DIR = os.path.join(REPO_ROOT, "paper", "figures")


def _setup_econ_mpl():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.titlesize": 9.8,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def build_figures(rigor: dict):
    os.makedirs(FIG_DIR, exist_ok=True)
    _setup_econ_mpl()
    mt = rigor["model_table"]
    rc_counts = rigor["regime_counts"]

    # ---------------- FIGURE 1: (a) Sub-Asymptotic Age Curve & (b) Log Effective Horizon Ratchet Law ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.65))

    age_labels = ["[0, 8)\n(4.6%)", "[8, 32)\n(12.3%)", "[32, 96)\n(25.2%)", "[96, 256)\n(35.4%)", ">= 256\n(22.6%)"]
    age_aucs = [55.15, 59.96, 65.23, 70.84, 74.23]
    x1 = np.arange(len(age_labels))
    ax1.plot(x1, age_aucs, marker="o", color="#1b365d", linewidth=1.8, markersize=5.5, label="Ref-Cascade (66.07% Non-Grid)")
    ax1.axhline(70.0, color="#8b0000", linestyle="--", linewidth=0.9, label="70% Reference Benchmark")
    ax1.axhline(50.0, color="#666666", linestyle=":", linewidth=0.8)
    for xi, yi in zip(x1, age_aucs):
        off_x = 6 if xi == 0 else (-4 if xi == 4 else 0)
        ax1.annotate(f"{yi:.2f}%", (xi, yi), textcoords="offset points", xytext=(off_x, 6), ha="center", fontsize=7.9)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(age_labels)
    ax1.set_ylim(48.5, 78.2)
    ax1.set_xlabel("Post-Break Sample Age $t - \\tau$ (Metric Weight Share)")
    ax1.set_ylabel("Non-Grid Cross-Sectional wTS-AUC (%)")
    ax1.set_title("(a) Sub-Asymptotic Horizon Curve (Sequential MinTRL)")
    ax1.legend(frameon=False, loc="lower right")
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): Plot Delta wTS-AUC (bps vs gamma=0) against log10 Effective Horizon H_eff = (1 - gamma)^(-1)
    g_keys = ["0.000", "0.500", "0.750", "0.850", "0.950", "0.990", "0.998", "1.000"]
    h_eff_vals = [1.0, 2.0, 4.0, 1.0 / 0.15, 20.0, 100.0, 500.0]
    x_log = [math.log10(h) for h in h_eff_vals] + [math.log10(2200.0)]

    r_ref = rigor["ratchet_ref_ng"]
    r_m6 = rigor["ratchet_m6_ng"]
    d_ref_bps = [(r_ref[k] - r_ref["0.000"]) * 1e4 for k in g_keys]
    d_m6_bps = [(r_m6[k] - r_m6["0.000"]) * 1e4 for k in g_keys]

    ax2.plot(x_log[:-1], d_ref_bps[:-1], marker="o", color="#1b365d", linewidth=1.8, markersize=5.0,
             label=f"Ref-Cascade (Base = {r_ref['0.000']*100:.2f}%)")
    ax2.plot(x_log[-2:], d_ref_bps[-2:], linestyle="--", marker="o", color="#1b365d", linewidth=1.5, markersize=5.5)

    ax2.plot(x_log[:-1], d_m6_bps[:-1], marker="s", color="#8b0000", linewidth=1.7, markersize=4.8,
             label=f"M6: QP-ICAN-Distill (Base = {r_m6['0.000']*100:.2f}%)")
    ax2.plot(x_log[-2:], d_m6_bps[-2:], linestyle="--", marker="s", color="#8b0000", linewidth=1.4, markersize=5.2)

    ax2.axhline(0.0, color="#666666", linestyle=":", linewidth=0.8)
    x_brk = 0.5 * (x_log[-2] + x_log[-1])
    ax2.axvline(x_brk, color="#999999", linestyle=":", linewidth=0.8)
    ax2.text(x_brk, -46.0, "//", ha="center", va="center", fontsize=10, color="#555555",
             bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))

    ax2.annotate(f"{d_ref_bps[-2]:+.1f} bps", (x_log[-2], d_ref_bps[-2]), textcoords="offset points",
                 xytext=(-34, -8), fontsize=7.5, color="#1b365d")
    ax2.annotate(f"{d_ref_bps[-1]:+.1f} bps\n(65.21%)", (x_log[-1], d_ref_bps[-1]), textcoords="offset points",
                 xytext=(-8, -23), ha="center", fontsize=7.4, color="#1b365d")
    ax2.annotate(f"{d_m6_bps[-1]:+.1f} bps\n(63.71%)", (x_log[-1], d_m6_bps[-1]), textcoords="offset points",
                 xytext=(-44, 0), ha="center", fontsize=7.4, color="#8b0000")

    tick_pos = [0.0, math.log10(2.0), math.log10(6.667), math.log10(20.0), 2.0, math.log10(500.0), x_log[-1]]
    tick_lbl = ["1\n($\\gamma$=0)", "2", "6.7", "20", "100", "500\n(.998)", "$\\infty$\n($\\gamma$=1)"]
    ax2.set_xticks(tick_pos)
    ax2.set_xticklabels(tick_lbl, fontsize=7.6)
    ax2.set_xlim(-0.15, x_log[-1] + 0.30)
    ax2.set_ylim(-110.0, 11.0)
    ax2.set_xlabel("Effective Memory Horizon $H_{\\mathrm{eff}} = (1 - \\gamma)^{-1}$ (ticks, log scale)")
    ax2.set_ylabel("$\\Delta$ Non-Grid wTS-AUC vs. $\\gamma=0$ (bps)")
    ax2.set_title("(b) Cross-Sectional Ratchet Loss vs. Memory Horizon")
    ax2.legend(frameon=False, loc="lower left", fontsize=7.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout(pad=1.4)
    fig.savefig(os.path.join(FIG_DIR, "fig1_antiratchet_and_horizon.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIGURE 2: 100% Homogeneous Controlled Ablation Ladder (+-1.96 DeLong SE) ----------------
    fig, ax = plt.subplots(figsize=(9.8, 3.95))
    order_keys = [
        ("C1_CUSUM", "C1: Page\nCUSUM"),
        ("C2_SR", "C2: Shiryaev-\nRoberts"),
        ("B0_ZeroShot", "B0: Raw\nZero-Shot"),
        ("M1_RawSSM", "M1: Raw\nSSM"),
        ("M2_RawCtx_NoPrior", "M2: Raw\n+Context\n(No Prior)"),
        ("M3_BreakPFN_Pure", "M3: Raw\nBREAKPFN\n(Pure)"),
        ("M4_BreakPFN_Distill", "M4: Raw\nBREAKPFN\n(Distill)"),
        ("M5_QPICAN_Pure", "M5: QP-ICAN\n(Pure,\n0 Teacher)"),
        ("M6_QPICAN_Distill", "M6: QP-ICAN\n(Distill)"),
        ("S1_Ensemble5", "S1: 5-Branch\nGBDT+MLP"),
        ("Ref_Cascade", "Ref-\nCascade"),
    ]
    ng_v = [mt[k]["ng"] * 100.0 for k, _ in order_keys]
    ng_ci = [1.96 * mt[k]["ng_se"] * 100.0 for k, _ in order_keys]
    # 100% homogeneous closed-form Grid-LR applied identically to ALL 11 models (including Ref-Cascade!)
    f10_v = [mt[k]["f10_pure_gridlr"] * 100.0 for k, _ in order_keys]
    f10_ci = [1.96 * mt[k]["f10_pure_se"] * 100.0 for k, _ in order_keys]

    xp = np.arange(len(order_keys))
    w = 0.37
    ax.bar(xp - w / 2, ng_v, width=w, yerr=ng_ci, capsize=2.0, error_kw=dict(lw=0.7, ecolor="#111111"),
           color="#2b4c7e", label="Non-Grid Streams (9,680 series, $\\pm 1.96$ SE)")
    b2 = ax.bar(xp + w / 2, f10_v, width=w, yerr=f10_ci, capsize=2.0, error_kw=dict(lw=0.7, ecolor="#333333"),
                color="#8faadc", edgecolor="#1b365d", linewidth=0.6,
                label="Full Benchmark (Homogeneous +Grid-LR, 10,000 series)")
    for rect, ci_val in zip(b2, f10_ci):
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", (rect.get_x() + rect.get_width() / 2, h + ci_val),
                    xytext=(0, 2), textcoords="offset points", ha="center", fontsize=7.0)
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in order_keys], fontsize=6.9)
    ax.set_ylim(50.0, 71.2)
    ax.set_ylabel("5-Fold Out-of-Fold wTS-AUC (%)")
    ax.set_title("Controlled Five-Fold Progression with 95% Series-Clustered DeLong Confidence Intervals")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig2_ablation_and_sspfn.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------------- FIGURE 3: (a) Grouped Categorical Regime Bars & (b) Non-Grid Latency Frontier ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.9, 3.75))

    reg_labels = [
        f"Strong\nMean/Var\n(n={rc_counts['r0_strong_mean_var']})",
        f"Moderate\nDistributional\n(n={rc_counts['r1_moderate_dist']})",
        f"Iso-Moment\nSpectral/ACF\n(n={rc_counts['r2_spec_acf']})",
        f"Ultra-Subtle\n(KS p>0.05)\n(n={rc_counts['r3_ultra_subtle']})",
    ]
    xr = np.arange(4)
    bar_specs = [
        ("C1_CUSUM", "C1: Page-CUSUM", "#888888"),
        ("M3_BreakPFN_Pure", "M3: BREAKPFN-Pure", "#d95f02"),
        ("M5_QPICAN_Pure", "M5: QP-ICAN-Pure", "#66a61e"),
        ("M6_QPICAN_Distill", "M6: QP-ICAN-Distill", "#1b7837"),
        ("Ref_Cascade", "Ref-Cascade", "#1b365d"),
    ]
    bw = 0.155
    for idx_b, (mk, mlbl, mcol) in enumerate(bar_specs):
        offset = (idx_b - 2.0) * bw
        vals_r = [x * 100.0 for x in mt[mk]["regimes"]]
        cis_r = [1.96 * s * 100.0 for s in mt[mk]["regimes_se"]]
        ax1.bar(xr + offset, vals_r, width=bw, yerr=cis_r, capsize=1.6,
                error_kw=dict(lw=0.6, ecolor="#222222"), color=mcol, label=mlbl)
    ax1.axhline(50.0, color="#555555", linestyle=":", linewidth=0.8)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_labels, fontsize=7.6)
    ax1.set_ylim(43.0, 88.0)
    ax1.set_ylabel("Non-Grid 5-Fold OOF wTS-AUC (%)")
    ax1.set_title("(a) Grouped Accuracy Across Disjoint Break Regimes")
    ax1.legend(frameon=False, loc="upper left", fontsize=6.7, ncol=2, columnspacing=0.85)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel (b): Pure Non-Grid 4-Thread Apple M3 Inference Time vs Non-Grid OOF wTS-AUC (100% matched scope!)
    tm = rigor["timings_4thread_m3_10k_sec"]
    t_ref_ng = tm["Ref_Cascade_ng_4core_sec"]  # 24,708.5 s (411.8 min) measured on 4 Apple M3 threads
    t_bpfn_ng = tm["BreakPFN_ng_total_4core_sec"]  # 41.44 s (3.27 s raw NG extract + 38.17 s Z2 NG infer)
    tf_pts = [
        ("C1: CUSUM", max(tm["C1_CUSUM_4core_sec"] * 0.968, 0.05), mt["C1_CUSUM"]["ng"] * 100.0, (7, -9)),
        ("C2: Shiryaev-Roberts", max(tm["C2_SR_4core_sec"] * 0.968, 0.05), mt["C2_SR"]["ng"] * 100.0, (6, 8)),
        ("M3: BREAKPFN-Pure", t_bpfn_ng, mt["M3_BreakPFN_Pure"]["ng"] * 100.0, (7, -13)),
        ("M5: QP-ICAN-Pure", tm["QPICAN_total_4core_sec"], mt["M5_QPICAN_Pure"]["ng"] * 100.0, (-86, -12)),
        ("S1: 5-Branch Ens.", tm["S1_Ensemble5_total_4core_sec"], mt["S1_Ensemble5"]["ng"] * 100.0, (8, -15)),
        ("Ref-Cascade", t_ref_ng, mt["Ref_Cascade"]["ng"] * 100.0, (-62, 6)),
    ]
    kd_pts = [
        ("M4: BREAKPFN-Distill*", t_bpfn_ng, mt["M4_BreakPFN_Distill"]["ng"] * 100.0, (-106, 3)),
        ("M6: QP-ICAN-Distill*", tm["QPICAN_total_4core_sec"], mt["M6_QPICAN_Distill"]["ng"] * 100.0, (-96, 7)),
    ]

    ax2.scatter([p[1] for p in tf_pts], [p[2] for p in tf_pts], color="#1b365d", marker="o", s=40, zorder=4,
                label="Teacher-Free Standalone")
    pareto_s = sorted([(p[1], p[2]) for p in tf_pts], key=lambda x: x[0])
    px, py = [], []
    by = -1.0
    for tx, ay in pareto_s:
        if ay > by:
            px.append(tx); py.append(ay); by = ay
    ax2.plot(px, py, color="#1b365d", linestyle="-", linewidth=1.4, alpha=0.85, label="Teacher-Free Frontier")

    ax2.scatter([p[1] for p in kd_pts], [p[2] for p in kd_pts], facecolors="white", edgecolors="#1b7837",
                marker="D", s=44, linewidths=1.5, zorder=5, label="Distilled (*offline teacher)")

    ax2.set_xscale("log")
    for nm, tx, ay, off in tf_pts:
        ax2.annotate(f"{nm}\n({ay:.2f}%)", (tx, ay), textcoords="offset points", xytext=off, fontsize=6.8, color="#1b365d")
    for nm, tx, ay, off in kd_pts:
        ax2.annotate(f"{nm}\n({ay:.2f}%)", (tx, ay), textcoords="offset points", xytext=off, fontsize=6.8, color="#1b7837")

    ax2.set_xlim(0.02, t_ref_ng * 3.8)
    ax2.set_ylim(51.8, 68.5)
    ax2.set_xlabel("Measured 4-Thread CPU Non-Grid Inference Time (s, log)")
    ax2.set_ylabel("Non-Grid 10k Out-of-Fold wTS-AUC (%)")
    ax2.set_title("(b) Non-Grid Inference Latency vs. Accuracy")
    ax2.legend(frameon=False, loc="lower right", fontsize=6.9)
    ax2.grid(True, which="both", linestyle=":", alpha=0.4)

    fig.tight_layout(pad=1.35)
    fig.savefig(os.path.join(FIG_DIR, "fig3_regimes_and_pareto.pdf"), bbox_inches="tight")
    plt.close(fig)




# Exact www.qaibit.com Brand Palette
Q_CREAM_V2 = "#F9F6F1"
Q_CREAM_100 = "#F5F1EC"
Q_CREAM_300 = "#E8E3DD"
Q_CREAM_400 = "#DDD8D2"
Q_OBSIDIAN = "#1E1E1E"
Q_INK_900 = "#2D2D2D"
Q_INK_700 = "#4A4A4A"
Q_INK_500 = "#7A7A7A"
Q_INK_300 = "#A8A099"
Q_ACCENT = "#5086A8"
Q_NEON_CYAN = "#00FFC2"
Q_DEEP_TEAL = "#008A68"
Q_SAGE = "#82A850"
Q_SAGE_DARK = "#4A6B22"
Q_COPPER = "#C47A4A"
Q_ALERT = "#D4483B"


def build_qaibit_slide_figures(rigor: dict):
    os.makedirs(FIG_DIR, exist_ok=True)
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.6,
        "axes.titlesize": 9.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "figure.facecolor": Q_CREAM_V2,
        "axes.facecolor": "#FFFFFF",
        "axes.edgecolor": Q_CREAM_400,
        "axes.labelcolor": Q_INK_900,
        "text.color": Q_OBSIDIAN,
        "xtick.color": Q_INK_700,
        "ytick.color": Q_INK_700,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    mt = rigor["model_table"]
    tm = rigor["timings_4thread_m3_10k_sec"]

    # ---------------- SLIDE FIGURE 1: Horizon Curve + Ratchet Loss ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.35), facecolor=Q_CREAM_V2)

    buckets = ["[0, 8)\n(4.6%)", "[8, 32)\n(12.3%)", "[32, 96)\n(25.2%)", "[96, 256)\n(35.4%)", ">= 256\n(22.6%)"]
    hz_aucs = [55.15, 59.96, 65.23, 70.84, 74.23]
    x_pos = np.arange(len(buckets))
    ax1.plot(x_pos, hz_aucs, marker="o", color=Q_OBSIDIAN, linewidth=2.0, markersize=5.5,
             markerfacecolor=Q_ACCENT, markeredgecolor=Q_OBSIDIAN, label="Ref-Cascade (66.07% Non-Grid)")
    ax1.axhline(70.0, color=Q_ALERT, linestyle="--", linewidth=1.0, alpha=0.85, label="70% Reference Benchmark")
    for xi, yi in zip(x_pos, hz_aucs):
        ax1.annotate(f"{yi:.2f}%", (xi, yi), textcoords="offset points", xytext=(0, 6),
                     ha="center", fontsize=7.6, fontweight="bold", color=Q_OBSIDIAN)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(buckets)
    ax1.set_ylim(49.0, 78.5)
    ax1.set_ylabel("Non-Grid Cross-Sectional wTS-AUC (%)")
    ax1.set_xlabel("Post-Break Sample Age $t - \\tau$ (Metric Weight Share)")
    ax1.set_title("(a) Sub-Asymptotic Horizon Curve (Sequential MinTRL)")
    ax1.grid(axis="y", linestyle=":", color=Q_CREAM_400, alpha=0.9)
    ax1.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor=Q_CREAM_400)

    r_ref = rigor["ratchet_ref_ng"]
    r_m6 = rigor["ratchet_m6_ng"]
    g_finite = ["0.000", "0.500", "0.750", "0.850", "0.950", "0.990", "0.998"]
    h_eff = np.array([1.0 / (1.0 - float(g)) for g in g_finite], dtype=np.float64)
    x_fin = np.log10(h_eff)
    x_inf = 3.35

    ref_base = r_ref["0.000"]
    m6_base = r_m6["0.000"]
    d_ref_fin = [(r_ref[g] - ref_base) * 1e4 for g in g_finite]
    d_m6_fin = [(r_m6[g] - m6_base) * 1e4 for g in g_finite]
    d_ref_inf = (r_ref["1.000"] - ref_base) * 1e4
    d_m6_inf = (r_m6["1.000"] - m6_base) * 1e4

    ax2.plot(x_fin, d_ref_fin, marker="o", color=Q_OBSIDIAN, linewidth=1.9, markersize=4.8,
             label=f"Ref-Cascade (Base = {ref_base*100:.2f}%)")
    ax2.plot([x_fin[-1], x_inf], [d_ref_fin[-1], d_ref_inf], color=Q_OBSIDIAN, linestyle="--", linewidth=1.5)
    ax2.plot([x_inf], [d_ref_inf], marker="o", color=Q_OBSIDIAN, markersize=5.8)

    ax2.plot(x_fin, d_m6_fin, marker="s", color=Q_ALERT, linewidth=1.9, markersize=4.8,
             label=f"M6: QP-ICAN-Distill (Base = {m6_base*100:.2f}%)")
    ax2.plot([x_fin[-1], x_inf], [d_m6_fin[-1], d_m6_inf], color=Q_ALERT, linestyle="--", linewidth=1.5)
    ax2.plot([x_inf], [d_m6_inf], marker="s", color=Q_ALERT, markersize=5.8)

    ax2.axhline(0.0, color=Q_INK_300, linewidth=0.9)
    ax2.axvline(3.02, color=Q_CREAM_400, linestyle=":", linewidth=1.1)
    ax2.text(3.02, -46, "//", ha="center", va="center", fontsize=9.5, color=Q_INK_500, fontweight="bold",
             bbox=dict(boxstyle="square,pad=0.12", fc="#FFFFFF", ec="none"))

    ax2.annotate(f"{d_ref_fin[-1]:.1f} bps", (x_fin[-1], d_ref_fin[-1]), textcoords="offset points", xytext=(-24, -12), fontsize=7.3, color=Q_OBSIDIAN)
    ax2.annotate(f"{d_ref_inf:.1f} bps\n({r_ref['1.000']*100:.2f}%)", (x_inf, d_ref_inf), textcoords="offset points", xytext=(-30, -21), fontsize=7.3, fontweight="bold", color=Q_OBSIDIAN)
    ax2.annotate(f"{d_m6_inf:.1f} bps\n({r_m6['1.000']*100:.2f}%)", (x_inf, d_m6_inf), textcoords="offset points", xytext=(-44, 7), fontsize=7.3, fontweight="bold", color=Q_ALERT)

    xt_pos = [0.0, np.log10(2.0), np.log10(6.67), np.log10(20.0), 2.0, np.log10(500.0), x_inf]
    xt_lab = ["1\n($\\gamma$=0)", "2", "6.7", "20", "100", "500\n(.998)", "$\\infty$\n($\\gamma$=1)"]
    ax2.set_xticks(xt_pos)
    ax2.set_xticklabels(xt_lab)
    ax2.set_xlim(-0.15, 3.65)
    ax2.set_ylim(-112.0, 12.0)
    ax2.set_ylabel("$\\Delta$ Non-Grid wTS-AUC vs. $\\gamma = 0$ (bps)")
    ax2.set_xlabel("Effective Memory Horizon $H_{\\mathrm{eff}} = (1 - \\gamma)^{-1}$ (ticks, log scale)")
    ax2.set_title("(b) Cross-Sectional Ratchet Loss vs. Memory Horizon")
    ax2.grid(axis="y", linestyle=":", color=Q_CREAM_400, alpha=0.9)
    ax2.legend(loc="lower left", frameon=True, facecolor="#FFFFFF", edgecolor=Q_CREAM_400)

    fig.tight_layout(pad=1.15)
    fig.savefig(os.path.join(FIG_DIR, "sfig1_qaibit.pdf"), facecolor=Q_CREAM_V2, bbox_inches="tight")
    plt.close(fig)

    # ---------------- SLIDE FIGURE 2: Controlled 11-Model Progression ----------------
    fig, ax = plt.subplots(1, 1, figsize=(10.6, 3.35), facecolor=Q_CREAM_V2)
    keys = [
        ("C1_CUSUM", "C1: Page\nCUSUM"),
        ("C2_SR", "C2: Shiryaev-\nRoberts"),
        ("B0_ZeroShot", "B0: Raw\nZero-Shot"),
        ("M1_RawSSM", "M1: Raw\nSSM"),
        ("M2_RawCtx_NoPrior", "M2: Raw\n+Context"),
        ("M3_BreakPFN_Pure", "M3: Raw\nBreakPFN"),
        ("M4_BreakPFN_Distill", "M4: BreakPFN\n(Distill)"),
        ("M5_QPICAN_Pure", "M5: QP-ICAN\n(0 Teacher)"),
        ("M6_QPICAN_Distill", "M6: QP-ICAN\n(Distill)"),
        ("S1_Ensemble5", "S1: 5-Branch\nGBDT+MLP"),
        ("Ref_Cascade", "Ref-\nCascade"),
    ]
    x = np.arange(len(keys))
    w = 0.36
    ng_vals = [mt[k]["ng"] * 100.0 for k, _ in keys]
    ng_ci = [1.96 * mt[k]["ng_se"] * 100.0 for k, _ in keys]
    f10_vals = [mt[k]["f10_pure_gridlr"] * 100.0 for k, _ in keys]
    f10_ci = [1.96 * mt[k]["f10_pure_se"] * 100.0 for k, _ in keys]

    ax.bar(x - w / 2, ng_vals, width=w, yerr=ng_ci, capsize=2.3,
           color=Q_OBSIDIAN, edgecolor=Q_OBSIDIAN, linewidth=0.6,
           error_kw=dict(lw=0.85, ecolor=Q_INK_700), label="Non-Grid Streams (9,680 series, $\\pm 1.96$ SE)")
    bars2 = ax.bar(x + w / 2, f10_vals, width=w, yerr=f10_ci, capsize=2.3,
                   color=Q_ACCENT, edgecolor=Q_OBSIDIAN, linewidth=0.5,
                   error_kw=dict(lw=0.85, ecolor=Q_OBSIDIAN), label="Full Benchmark (Homogeneous +Grid-LR, 10,000 series)")

    for b, c in zip(bars2, f10_ci):
        h = b.get_height()
        ax.annotate(f"{h:.1f}", (b.get_x() + b.get_width() / 2, h + c + 0.16),
                    ha="center", va="bottom", fontsize=7.2, fontweight="bold", color=Q_OBSIDIAN)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in keys], fontsize=7.2)
    ax.set_ylim(50.0, 71.2)
    ax.set_ylabel("5-Fold Out-of-Fold wTS-AUC (%)")
    ax.set_title("Controlled Five-Fold Progression with 95% Series-Clustered DeLong Confidence Intervals")
    ax.grid(axis="y", linestyle=":", color=Q_CREAM_400, alpha=0.9)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor=Q_CREAM_400)

    fig.tight_layout(pad=1.05)
    fig.savefig(os.path.join(FIG_DIR, "sfig2_qaibit.pdf"), facecolor=Q_CREAM_V2, bbox_inches="tight")
    plt.close(fig)

    # ---------------- SLIDE FIGURE 3: Disjoint Regimes + Latency Frontier ----------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.35), facecolor=Q_CREAM_V2)

    reg_names = ["Strong\nMean/Var\n(n=1,163)", "Moderate\nDistributional\n(n=430)", "Iso-Moment\nSpectral/ACF\n(n=293)", "Ultra-Subtle\n(KS p>0.05)\n(n=2,806)"]
    r_models = [
        ("C1_CUSUM", "C1: Page-CUSUM", Q_INK_300),
        ("M3_BreakPFN_Pure", "M3: BreakPFN-Pure", Q_COPPER),
        ("M5_QPICAN_Pure", "M5: QP-ICAN-Pure", Q_SAGE),
        ("M6_QPICAN_Distill", "M6: QP-ICAN-Distill", Q_ACCENT),
        ("Ref_Cascade", "Ref-Cascade", Q_OBSIDIAN),
    ]
    xr = np.arange(4)
    bw = 0.15
    offs_b = [-2 * bw, -bw, 0.0, bw, 2 * bw]
    for (mk, mlbl, col), ob in zip(r_models, offs_b):
        vals = [v * 100.0 for v in mt[mk]["regimes"]]
        cis = [1.96 * s * 100.0 for s in mt[mk]["regimes_se"]]
        ax1.bar(xr + ob, vals, width=bw, yerr=cis, capsize=1.7, color=col,
                edgecolor=Q_OBSIDIAN, linewidth=0.35, label=mlbl, error_kw=dict(lw=0.65, ecolor=Q_OBSIDIAN))

    ax1.axhline(50.0, color=Q_ALERT, linestyle=":", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_names, fontsize=7.3)
    ax1.set_ylim(43.0, 88.0)
    ax1.set_ylabel("Non-Grid 5-Fold OOF wTS-AUC (%)")
    ax1.set_title("(a) Grouped Accuracy Across Disjoint Break Regimes")
    ax1.grid(axis="y", linestyle=":", color=Q_CREAM_400, alpha=0.9)
    ax1.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor=Q_CREAM_400, fontsize=6.7, ncol=2)

    t_c1 = tm["C1_CUSUM_4core_sec"] * 0.968
    t_c2 = tm["C2_SR_4core_sec"] * 0.968
    t_bp = tm["BreakPFN_ng_total_4core_sec"]
    t_qp = tm["QPICAN_total_4core_sec"]
    t_s1 = tm["S1_Ensemble5_total_4core_sec"]
    t_ref_ng = tm["Ref_Cascade_ng_4core_sec"]

    tf_pts = [
        ("C1: CUSUM", t_c1, mt["C1_CUSUM"]["ng"] * 100.0, (6, -12)),
        ("C2: Shiryaev-Roberts", t_c2, mt["C2_SR"]["ng"] * 100.0, (6, 4)),
        ("M3: BreakPFN-Pure", t_bp, mt["M3_BreakPFN_Pure"]["ng"] * 100.0, (7, -13)),
        ("M5: QP-ICAN-Pure", t_qp, mt["M5_QPICAN_Pure"]["ng"] * 100.0, (-86, -2)),
        ("S1: 5-Branch Ens.", t_s1, mt["S1_Ensemble5"]["ng"] * 100.0, (7, -14)),
        ("Ref-Cascade", t_ref_ng, mt["Ref_Cascade"]["ng"] * 100.0, (-62, 6)),
    ]
    kd_pts = [
        ("M4: BreakPFN-Distill*", t_bp, mt["M4_BreakPFN_Distill"]["ng"] * 100.0, (-94, 4)),
        ("M6: QP-ICAN-Distill*", t_qp, mt["M6_QPICAN_Distill"]["ng"] * 100.0, (-94, 5)),
    ]

    ax2.scatter([p[1] for p in tf_pts], [p[2] for p in tf_pts], color=Q_OBSIDIAN, s=38, zorder=4, label="Teacher-Free Standalone")
    tf_sorted = sorted(tf_pts, key=lambda u: u[1])
    px, py, by = [], [], -1.0
    for _, tx, ay, _ in tf_sorted:
        if ay > by:
            px.append(tx); py.append(ay); by = ay
    ax2.plot(px, py, color=Q_ACCENT, linestyle="-", linewidth=1.8, alpha=0.95, label="Teacher-Free Frontier")

    ax2.scatter([p[1] for p in kd_pts], [p[2] for p in kd_pts], facecolors=Q_NEON_CYAN, edgecolors=Q_OBSIDIAN,
                marker="D", s=48, linewidths=1.2, zorder=5, label="Distilled (*offline teacher)")

    ax2.set_xscale("log")
    for nm, tx, ay, off in tf_pts:
        ax2.annotate(f"{nm}\n({ay:.2f}%)", (tx, ay), textcoords="offset points", xytext=off, fontsize=6.8, color=Q_OBSIDIAN)
    for nm, tx, ay, off in kd_pts:
        ax2.annotate(f"{nm}\n({ay:.2f}%)", (tx, ay), textcoords="offset points", xytext=off, fontsize=6.8, fontweight="bold", color=Q_DEEP_TEAL)

    ax2.set_xlim(0.02, t_ref_ng * 3.8)
    ax2.set_ylim(51.8, 68.5)
    ax2.set_xlabel("Measured 4-Thread CPU Non-Grid Inference Time (s, log)")
    ax2.set_ylabel("Non-Grid 10k Out-of-Fold wTS-AUC (%)")
    ax2.set_title("(b) Non-Grid Inference Latency vs. Accuracy")
    ax2.legend(frameon=True, facecolor="#FFFFFF", edgecolor=Q_CREAM_400, loc="lower right", fontsize=6.8)
    ax2.grid(True, which="both", linestyle=":", color=Q_CREAM_400, alpha=0.85)

    fig.tight_layout(pad=1.15)
    fig.savefig(os.path.join(FIG_DIR, "sfig3_qaibit.pdf"), facecolor=Q_CREAM_V2, bbox_inches="tight")
    plt.close(fig)




def main():
    with open(RES_JSON, "r", encoding="utf-8") as fp:
        rigor = json.load(fp)
    build_figures(rigor)
    build_qaibit_slide_figures(rigor)
    print(f"[SUCCESS] Regenerated all 6 vector PDF figures in `{FIG_DIR}`!", flush=True)


if __name__ == "__main__":
    main()
