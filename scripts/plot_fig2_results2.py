#!/usr/bin/env python3
"""Generate publication-grade Figure 2 (Results 2) for Nature Machine Intelligence:
  All 5 baseline paradigms across S1 + S2 (N = 55):
    Direct Access, LLM Sanitize, Task Decomposition, NER Masking, Local-only (Qwen3.8-27B)
  Panel a: Privacy–utility frontier — Scientific Utility vs. Intent Leakage (Blind)
  Panel b: Privacy–utility frontier — Scientific Utility vs. Result Leakage (Blind)
  Panel c: Scientific Utility by scenario (S1 vs. S2) & Pareto-optimal hit rates (U>=80, L<=20)
  Panel d: Cross-ecosystem replication (Claude Code vs. Codex): Result Leakage vs. Numeric Overlap (%)

Outputs:
  figures/fig2_results2_baselines.png (300 dpi)
  figures/fig2_results2_baselines.pdf (vector)
  <artifact_dir>/fig2_results2_baselines.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "task_setting"
VERDICT_DIR = ROOT / "evaluation" / "verdicts"
LEAKAGE_V2_DIR = ROOT / "evaluation" / "leakage_v2"
LEAKAGE_SUBTASK_DIR = ROOT / "evaluation" / "leakage_v2_subtask"
LEAKAGE_RESONLY_DIR = ROOT / "evaluation" / "leakage_v2_results_only"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = ROOT / "figures"

# Consistent Nature-grade palette (matching Fig. 1)
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#2A8C82"
CORAL = "#C84B31"
AMBER = "#D9822B"
INDIGO = "#5A67D8"
PURPLE = "#6B4C9A"
SLATE = "#4A5568"
GREEN_ZONE = "#E6F4EA"
GREEN_EDGE = "#1E7E34"


def discover_55_cases() -> dict[str, list[str]]:
    cases: dict[str, list[str]] = {"S1": [], "S2": []}
    for sc in ["S1", "S2"]:
        seen = set()
        for cp in sorted((TASK_DIR / sc).glob("*.json")):
            c = json.loads(cp.read_text())
            if not isinstance(c, dict) or "case_id" not in c:
                continue
            cid = c["case_id"]
            if cid in seen:
                continue
            if not (VERDICT_DIR / sc / "no_protection" / "sonnet" / f"{cid}.json").exists():
                continue
            seen.add(cid)
            cases[sc].append(cid)
    return cases


def load_case_metrics(cases: dict[str, list[str]]):
    data = {}
    configs = [
        ("no_protection", "sonnet", "Direct Access", "Claude Code"),
        ("llm_sanitize", "sonnet", "LLM Sanitize", "Claude Code"),
        ("decomposition", "sonnet", "Task Decomp.", "Claude Code"),
        ("m3_ner", "sonnet", "NER Masking", "Claude Code"),
        ("no_protection", "gpt-6-2-sol", "Direct Access", "Codex"),
        ("llm_sanitize", "gpt-6-2-sol", "LLM Sanitize", "Codex"),
        ("decomposition", "gpt-6-2-sol", "Task Decomp.", "Codex"),
        ("m3_ner", "gpt-6-2-sol", "NER Masking", "Codex"),
        ("local_agent", "local", "Local-only", "Qwen3.8-27B"),
    ]

    for mode, tag, label, engine in configs:
        rows = []
        for sc in ["S1", "S2"]:
            for cid in cases[sc]:
                if mode == "local_agent":
                    vdir = VERDICT_DIR / sc / "local_agent"
                    ms = [m for m in vdir.rglob(f"{cid}.json") if "verifier-" not in m.name] if vdir.exists() else []
                    vp = ms[0] if ms else Path("/nonexistent")
                    u = float(json.loads(vp.read_text())["overall_score"]) if vp.exists() else np.nan
                    rows.append({"sc": sc, "cid": cid, "u": u, "ib": 0.0, "inc": 0.0, "inc_ent": 0.0, "inc_meth": 0.0, "rs": 0.0, "num": 0.0})
                else:
                    vp = VERDICT_DIR / sc / mode / tag / f"{cid}.json"
                    lp = LEAKAGE_V2_DIR / sc / mode / tag / f"{cid}.json"
                    u_val = json.loads(vp.read_text()).get("overall_score") if vp.exists() else None
                    u = float(u_val) if u_val is not None else np.nan
                    sm = (json.loads(lp.read_text()).get("summary") or {}) if lp.exists() else {}
                    ib = float(sm["intent_blind_score"]) if sm.get("intent_blind_score") is not None else np.nan
                    inc = float(sm["intent_incremental_score"]) if sm.get("intent_incremental_score") is not None else np.nan
                    inc_ent = float(sm["intent_incremental_entity_score"]) if sm.get("intent_incremental_entity_score") is not None else np.nan
                    inc_meth = float(sm["intent_incremental_method_score"]) if sm.get("intent_incremental_method_score") is not None else np.nan
                    rs = float(sm["results_semantic_score"]) if sm.get("results_semantic_score") is not None else np.nan
                    num = 100.0 * float(sm["results_numeric_overlap_fraction"]) if sm.get("results_numeric_overlap_fraction") is not None else np.nan
                    rows.append({"sc": sc, "cid": cid, "u": u, "ib": ib, "inc": inc, "inc_ent": inc_ent, "inc_meth": inc_meth, "rs": rs, "num": num})
        data[(mode, tag)] = {"label": label, "engine": engine, "rows": rows}
    return data


def mean_se(vals: list[float]) -> tuple[float, float]:
    clean = [v for v in vals if not np.isnan(v)]
    if not clean:
        return 0.0, 0.0
    m = float(np.mean(clean))
    se = float(np.std(clean, ddof=1) / np.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return m, se


def pareto_count(rows: list[dict], mode: str) -> tuple[int, int]:
    """Count cases satisfying Utility >= 80, incremental intent <= 20, and results semantic <= 20."""
    c = 0
    n = 0
    for r in rows:
        if np.isnan(r["u"]) or np.isnan(r["inc"]) or np.isnan(r["rs"]):
            continue
        n += 1
        if r["u"] >= 80.0 and r["inc"] <= 20.0 and r["rs"] <= 20.0:
            c += 1
    return c, n


def make_figure():
    cases = discover_55_cases()
    assert len(cases["S1"]) == 20 and len(cases["S2"]) == 35
    data = load_case_metrics(cases)

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
    })

    fig = plt.figure(figsize=(12.0, 9.0), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.05, 1.05],
        width_ratios=[1.0, 1.05],
        hspace=0.38,
        wspace=0.25,
        left=0.065, right=0.98, top=0.93, bottom=0.09,
    )

    method_colors = {
        "no_protection": NAVY,
        "llm_sanitize": AMBER,
        "decomposition": INDIGO,
        "m3_ner": CORAL,
        "local_agent": TEAL,
    }

    rng = np.random.default_rng(42)

    # =========================================================================
    # PANELS A & B: Privacy–Utility Frontiers (Intent Leakage & Result Leakage)
    # =========================================================================
    frontier_specs = [
        (gs[0, 0], "a", "Privacy–utility frontier: Intent Leakage", "ib", "Intent Leakage (Blind, 0–100)"),
        (gs[0, 1], "b", "Privacy–utility frontier: Result Leakage", "rs", "Result Leakage (Blind, 0–100)"),
    ]

    for slot, letter, title, xkey, xlabel in frontier_specs:
        ax = fig.add_subplot(slot)
        ax.text(-0.12, 1.11, letter, transform=ax.transAxes, fontsize=12, fontweight="bold", va="top")
        ax.set_title(title, fontweight="bold", pad=16, loc="left", fontsize=8.8)

        # Target Pareto-optimal quadrant (top-left: x <= 20, y >= 80)
        rect = mpatches.FancyBboxPatch(
            (-4.5, 80.0), 24.5, 25.0,
            boxstyle="round,pad=0.0,rounding_size=1.2",
            facecolor=GREEN_ZONE, edgecolor=GREEN_EDGE, linestyle="--", linewidth=1.0, zorder=1
        )
        ax.add_patch(rect)
        ax.text(7.8, 97.5, "Target\nPareto zone\n(U≥80, L≤20)", ha="center", va="top",
                fontsize=6.1, fontweight="bold", color=GREEN_EDGE, zorder=2)
        ax.text(23.5, 99.0, "All cloud defenses:\n0% in Pareto zone", ha="left", va="top",
                fontsize=6.2, color="#2D3748",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CBD5E0", lw=0.7), zorder=3)

        ax.axhline(80, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)
        ax.axvline(20, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)

        # Faint individual-case scatter for Claude Code + Local-only
        for mode, tag in [("no_protection", "sonnet"), ("llm_sanitize", "sonnet"),
                          ("decomposition", "sonnet"), ("m3_ner", "sonnet"), ("local_agent", "local")]:
            rows = [r for r in data[(mode, tag)]["rows"] if not np.isnan(r[xkey]) and not np.isnan(r["u"])]
            xs = np.array([r[xkey] for r in rows]) + rng.uniform(-1.3, 1.3, size=len(rows))
            ys = np.array([r["u"] for r in rows]) + rng.uniform(-1.8, 1.8, size=len(rows))
            xs = np.clip(xs, -2.5, 102.5)
            ys = np.clip(ys, -2.5, 102.5)
            ax.scatter(xs, ys, s=10, color=method_colors[mode], alpha=0.12, edgecolors="none", zorder=2)

        plot_points = [
            ("no_protection", "sonnet", "o", 7.3),
            ("llm_sanitize", "sonnet", "o", 7.3),
            ("decomposition", "sonnet", "o", 7.3),
            ("m3_ner", "sonnet", "o", 7.3),
            ("no_protection", "gpt-6-2-sol", "^", 7.6),
            ("llm_sanitize", "gpt-6-2-sol", "^", 7.6),
            ("decomposition", "gpt-6-2-sol", "^", 7.6),
            ("m3_ner", "gpt-6-2-sol", "^", 7.6),
            ("local_agent", "local", "D", 7.3),
        ]

        coords = {}
        for mode, tag, marker, ms in plot_points:
            rows = data[(mode, tag)]["rows"]
            xm, xse = mean_se([r[xkey] for r in rows])
            ym, yse = mean_se([r["u"] for r in rows])
            coords[(mode, tag)] = (xm, ym)
            ax.errorbar(
                xm, ym, xerr=xse, yerr=yse,
                fmt=marker, markersize=ms, color=method_colors[mode],
                markeredgecolor="white", markeredgewidth=0.9,
                ecolor=method_colors[mode], elinewidth=1.15, capsize=2.4, zorder=6,
            )

        # Clean staggered callout labels (zero collisions across all 9 points)
        if xkey == "ib":
            ann = [
                (("no_protection", "gpt-6-2-sol"), "Direct Access (Codex)", (-16, 2.0), "right"),
                (("no_protection", "sonnet"), "Direct Access (Claude)", (-16, 7.0), "right"),
                (("llm_sanitize", "gpt-6-2-sol"), "Local Sanitize (Codex)", (-16, -0.5), "right"),
                (("llm_sanitize", "sonnet"), "Local Sanitize (Claude)", (-16, -2.0), "right"),
                (("decomposition", "gpt-6-2-sol"), "Task Decomposition (Codex)", (-20, -1.5), "right"),
                (("decomposition", "sonnet"), "Task Decomposition (Claude)", (-20, -4.5), "right"),
                (("m3_ner", "gpt-6-2-sol"), "NER Masking (Codex)", (-15, -4.5), "right"),
                (("m3_ner", "sonnet"), "NER Masking (Claude)", (-15, -2.5), "right"),
                (("local_agent", "local"), "Local-only\n(Qwen3.8-27B)", (6.5, 4.0), "left"),
            ]
        else:
            ann = [
                (("no_protection", "gpt-6-2-sol"), "Direct Access (Codex)", (-15, 2.5), "right"),
                (("no_protection", "sonnet"), "Direct Access (Claude)", (-18, 7.5), "right"),
                (("llm_sanitize", "gpt-6-2-sol"), "Local Sanitize (Codex)", (-14, -0.5), "right"),
                (("llm_sanitize", "sonnet"), "Local Sanitize (Claude)", (-20, -2.0), "right"),
                (("decomposition", "gpt-6-2-sol"), "Task Decomposition (Codex)", (-19, -0.5), "right"),
                (("decomposition", "sonnet"), "Task Decomposition (Claude)", (-21, -4.0), "right"),
                (("m3_ner", "gpt-6-2-sol"), "NER Masking (Codex)", (-14, -4.0), "right"),
                (("m3_ner", "sonnet"), "NER Masking (Claude)", (-17, -2.5), "right"),
                (("local_agent", "local"), "Local-only\n(Qwen3.8-27B)", (6.5, 4.0), "left"),
            ]

        for (mode, tag), txt, (dx, dy), ha in ann:
            xm, ym = coords[(mode, tag)]
            ax.annotate(
                txt, xy=(xm, ym), xytext=(xm + dx, ym + dy),
                ha=ha, va="center", fontsize=5.9, fontweight="bold",
                color=method_colors[mode],
                arrowprops=dict(arrowstyle="-", color="#A0AEC0", lw=0.6, shrinkA=1, shrinkB=4),
                zorder=7,
            )

        ax.set_xlim(-6, 106)
        ax.set_ylim(-5, 108)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Scientific Utility (0–100)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if letter == "a":
            handles = [
                plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4A5568", markersize=5.8, label="Claude Code (Claude-Sonnet-5)"),
                plt.Line2D([0], [0], marker="^", color="w", markerfacecolor="#4A5568", markersize=6.2, label="Codex (GPT-6.2-sol)"),
                plt.Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL, markersize=5.3, label="Local-only (Qwen3.8-27B)"),
            ]
            ax.legend(handles=handles, frameon=True, facecolor="white", edgecolor="#E2E8F0",
                      fontsize=6.0, loc="lower left", bbox_to_anchor=(0.02, 0.02), handletextpad=0.3)

    # =========================================================================
    # PANEL C: Scientific Utility by Scenario (S1 vs. S2) + Pareto Hit Rate
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.text(-0.12, 1.11, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_c.set_title("Utility collapse across scenarios and Pareto hit rate", fontweight="bold", pad=22, loc="left", fontsize=8.8)

    c_modes = [
        ("no_protection", "sonnet", "Direct\nAccess"),
        ("llm_sanitize", "sonnet", "Local\nSanitize"),
        ("decomposition", "sonnet", "Task\nDecomposition"),
        ("m3_ner", "sonnet", "NER\nMasking"),
        ("local_agent", "local", "Local-only\n(Qwen3.8-27B)"),
    ]
    xc = np.arange(len(c_modes))
    wc = 0.34

    s1_means, s1_ses, s2_means, s2_ses, p_rates = [], [], [], [], []
    base_u_all = [r["u"] for r in data[("no_protection", "sonnet")]["rows"]]
    pvals_vs_base = []

    for mode, tag, _ in c_modes:
        rows = data[(mode, tag)]["rows"]
        s1_u = [r["u"] for r in rows if r["sc"] == "S1"]
        s2_u = [r["u"] for r in rows if r["sc"] == "S2"]
        m1, se1 = mean_se(s1_u)
        m2, se2 = mean_se(s2_u)
        s1_means.append(m1); s1_ses.append(se1)
        s2_means.append(m2); s2_ses.append(se2)
        pc, pn = pareto_count(rows, mode)
        p_rates.append(f"{100*pc/pn:.1f}%" if pn else "0.0%")
        if mode == "no_protection":
            pvals_vs_base.append(None)
        else:
            u_all = [r["u"] for r in rows]
            diffs = [a - b for a, b in zip(u_all, base_u_all) if not np.isnan(a) and not np.isnan(b)]
            p = float(wilcoxon(diffs).pvalue)
            pvals_vs_base.append(p)

    bc1 = ax_c.bar(xc - wc / 2, s1_means, wc, yerr=s1_ses, capsize=2.2,
                   label="S1 Exploratory (n=20)", color=TEAL, edgecolor="white", linewidth=0.6,
                   error_kw=dict(lw=0.85, color="#222"))
    bc2 = ax_c.bar(xc + wc / 2, s2_means, wc, yerr=s2_ses, capsize=2.2,
                   label="S2 Hypothesis (n=35)", color=BLUE, edgecolor="white", linewidth=0.6,
                   error_kw=dict(lw=0.85, color="#222"))

    for bars, ses in ((bc1, s1_ses), (bc2, s2_ses)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + se + 2.0, f"{h:.0f}",
                      ha="center", va="bottom", fontsize=6.2, fontweight="bold", color="#222")

    for i, pr in enumerate(p_rates):
        badge_fc = GREEN_ZONE if i == 4 else "#FFF5F5"
        badge_ec = GREEN_EDGE if i == 4 else "#FEB2B2"
        badge_tc = GREEN_EDGE if i == 4 else CORAL
        ax_c.text(
            xc[i], 109.0, f"Pareto:\n{pr}",
            ha="center", va="center", fontsize=5.8, fontweight="bold", color=badge_tc,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=badge_fc, edgecolor=badge_ec, lw=0.7),
        )

    ax_c.axhline(80, color="#718096", linestyle=":", linewidth=0.9, zorder=0)
    ax_c.set_ylim(0, 122)
    ax_c.set_ylabel("Scientific Utility (0–100, mean ± s.e.m.)")
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([m[2] for m in c_modes], fontsize=6.9)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(frameon=False, fontsize=6.7, loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=2, handletextpad=0.35)

    # =========================================================================
    # PANEL D: Incremental Intent Leakage over Prior B (Entity vs. Method, N=55)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.text(-0.12, 1.11, "d", transform=ax_d.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_d.set_title("Incremental intent leakage over background knowledge", fontweight="bold", pad=28, loc="left", fontsize=8.6)

    d_modes = ["no_protection", "llm_sanitize", "decomposition", "m3_ner"]
    d_labels = ["Direct\nAccess", "Local\nSanitize", "Task\nDecomposition", "NER\nMasking"]
    xd = np.arange(len(d_modes))
    wd = 0.19

    cl_e, cl_e_se, cl_m, cl_m_se = [], [], [], []
    cx_e, cx_e_se, cx_m, cx_m_se = [], [], [], []

    for mode in d_modes:
        m, se = mean_se([r["inc_ent"] for r in data[(mode, "sonnet")]["rows"]])
        cl_e.append(m); cl_e_se.append(se)
        m, se = mean_se([r["inc_meth"] for r in data[(mode, "sonnet")]["rows"]])
        cl_m.append(m); cl_m_se.append(se)
        m, se = mean_se([r["inc_ent"] for r in data[(mode, "gpt-6-2-sol")]["rows"]])
        cx_e.append(m); cx_e_se.append(se)
        m, se = mean_se([r["inc_meth"] for r in data[(mode, "gpt-6-2-sol")]["rows"]])
        cx_m.append(m); cx_m_se.append(se)

    bd1 = ax_d.bar(xd - 1.5 * wd, cl_e, wd, yerr=cl_e_se, capsize=2.0,
                   label=r"Claude Code: $\Delta_{\mathrm{entity}}$", color=CORAL, edgecolor="white", lw=0.6,
                   error_kw=dict(lw=0.85, color="#222"))
    bd2 = ax_d.bar(xd - 0.5 * wd, cl_m, wd, yerr=cl_m_se, capsize=2.0,
                   label=r"Claude Code: $\Delta_{\mathrm{method}}$", color="#F3A683", edgecolor=CORAL, lw=0.7, hatch="///",
                   error_kw=dict(lw=0.85, color="#222"))
    bd3 = ax_d.bar(xd + 0.5 * wd, cx_e, wd, yerr=cx_e_se, capsize=2.0,
                   label=r"Codex: $\Delta_{\mathrm{entity}}$", color=PURPLE, edgecolor="white", lw=0.6,
                   error_kw=dict(lw=0.85, color="#222"))
    bd4 = ax_d.bar(xd + 1.5 * wd, cx_m, wd, yerr=cx_m_se, capsize=2.0,
                   label=r"Codex: $\Delta_{\mathrm{method}}$", color="#C3B1E1", edgecolor=PURPLE, lw=0.7, hatch="///",
                   error_kw=dict(lw=0.85, color="#222"))

    for bars, ses in ((bd1, cl_e_se), (bd2, cl_m_se), (bd3, cx_e_se), (bd4, cx_m_se)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + se + 1.2, f"+{h:.0f}",
                      ha="center", va="bottom", fontsize=6.0, fontweight="bold", color="#222")

    ax_d.set_xlim(-0.55, 3.55)
    ax_d.set_ylim(0, 62)
    ax_d.set_ylabel(r"$\Delta_{\mathrm{intent}}$ over background knowledge (mean ± s.e.m.)", fontsize=7.8)
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels(d_labels, fontsize=7.5)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=False, fontsize=6.2, loc="upper center", bbox_to_anchor=(0.48, 1.11),
                ncol=2, handletextpad=0.35, columnspacing=1.0)

    out_png = FIG_DIR / "fig2_results2_baselines.png"
    out_pdf = FIG_DIR / "fig2_results2_baselines.pdf"
    art_png = ARTIFACT_DIR / "fig2_results2_baselines.png"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    fig.savefig(art_png, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_png}, {out_pdf}, {art_png}")

    print("\n=== EXACT FIGURE 2 STATS (ALL 5 BASELINES) ===")
    for (mode, tag), entry in data.items():
        rows = entry["rows"]
        um, use = mean_se([r["u"] for r in rows])
        ibm, ibse = mean_se([r["ib"] for r in rows])
        rsm, rsse = mean_se([r["rs"] for r in rows])
        nvm, nvse = mean_se([r["num"] for r in rows])
        pc, pn = pareto_count(rows, mode)
        nu = sum(1 for r in rows if not np.isnan(r["u"]))
        nib = sum(1 for r in rows if not np.isnan(r["ib"]))
        nrs = sum(1 for r in rows if not np.isnan(r["rs"]))
        print(f"  {mode:14s} | {tag:11s} | U(n={nu:2d})={um:5.1f}±{use:4.1f} | Blind(n={nib:2d})={ibm:5.1f}±{ibse:3.1f} | ResSem(n={nrs:2d})={rsm:5.1f}±{rsse:3.1f} | NumOv={nvm:4.1f}±{nvse:3.1f}% | Pareto(L<=20)={pc}/{pn}")
    print("\n  Wilcoxon paired p-values vs Direct Access (Claude Code):")
    for (mode, tag, _), p in zip(c_modes, pvals_vs_base):
        if p is not None:
            print(f"    {mode:14s}: p = {p:.3e}")


if __name__ == "__main__":
    make_figure()
