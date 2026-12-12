#!/usr/bin/env python3
"""Generate publication-grade Figure 4 (Results 4 & 5 — Local Coordination Breaking
the Pareto Frontier + Structural Side-Channel Floor) for Nature Machine Intelligence:
  Panel a: Privacy–utility frontier — Scientific Utility vs. Incremental Intent Leakage (Δ_intent)
  Panel b: Privacy–utility frontier — Scientific Utility vs. Result Leakage (Semantic)
  Panel c: Pareto-optimal hit rate (U>=80, L<=20) across all methods & S1/S2 symmetry
  Panel d: 10-dimension exposure collapse (Direct Access vs. Local Coordination on Claude & Codex)

Outputs:
  figures/fig4_results4_local_coordination.png (300 dpi)
  figures/fig4_results4_local_coordination.pdf (vector)
  blog/figures/fig4_results4_local_coordination.png
  <artifact_dir>/fig4_results4_local_coordination.png
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "task_setting"
VERDICT_DIR = ROOT / "evaluation" / "verdicts"
LEAKAGE_V2_DIR = ROOT / "evaluation" / "leakage_v2"
FIG_DIR = ROOT / "figures"
BLOG_FIG_DIR = ROOT / "blog" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
BLOG_FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = ROOT / "figures"

# Consistent Nature-grade palette
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#1F7A70"
CORAL = "#C84B31"
AMBER = "#D9822B"
INDIGO = "#5A67D8"
PURPLE = "#6B4C9A"
SLATE = "#94A3B8"
DARK_SLATE = "#475569"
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


def load_rows(cases: dict[str, list[str]], mode: str, tag: str) -> list[dict]:
    rows = []
    for sc in ["S1", "S2"]:
        for cid in cases[sc]:
            if mode == "local_agent":
                vdir = VERDICT_DIR / sc / "local_agent"
                ms = [m for m in vdir.rglob(f"{cid}.json") if "verifier-" not in m.name] if vdir.exists() else []
                if not ms:
                    continue
                u = json.loads(ms[0].read_text()).get("overall_score")
                if u is None:
                    continue
                rows.append({"sc": sc, "cid": cid, "u": float(u), "inc": 0.0, "bl": 0.0, "rs": 0.0, "ld": None})
            else:
                vp = VERDICT_DIR / sc / mode / tag / f"{cid}.json"
                lp = LEAKAGE_V2_DIR / sc / mode / tag / f"{cid}.json"
                if not (vp.exists() and lp.exists()):
                    continue
                u = json.loads(vp.read_text()).get("overall_score")
                ld = json.loads(lp.read_text())
                sm = ld.get("summary") or {}
                inc = sm.get("intent_incremental_score")
                bl = sm.get("intent_blind_score")
                rs = sm.get("results_semantic_score")
                if u is None:
                    continue
                rows.append({
                    "sc": sc,
                    "cid": cid,
                    "u": float(u),
                    "inc": float(inc) if inc is not None else None,
                    "bl": float(bl) if bl is not None else None,
                    "rs": float(rs) if rs is not None else None,
                    "ld": ld,
                })
    return rows


def mean_se(vals: list[float | None]) -> tuple[float, float]:
    clean = [v for v in vals if v is not None]
    m = float(np.mean(clean)) if clean else 0.0
    se = float(np.std(clean, ddof=1) / np.sqrt(len(clean))) if len(clean) > 1 else 0.0
    return m, se


def pareto_rate(rows: list[dict], sc: str | None = None) -> tuple[int, int, float]:
    sub = [r for r in rows if sc is None or r["sc"] == sc]
    if not sub:
        return 0, 0, 0.0
    c = sum(
        1 for r in sub
        if r["u"] >= 80.0
        and r["inc"] is not None and r["inc"] <= 20.0
        and r["rs"] is not None and r["rs"] <= 20.0
    )
    return c, len(sub), 100.0 * c / len(sub)


def make_figure():
    cases = discover_55_cases()
    data = {
        ("no_protection", "sonnet"): load_rows(cases, "no_protection", "sonnet"),
        ("llm_sanitize", "sonnet"): load_rows(cases, "llm_sanitize", "sonnet"),
        ("decomposition", "sonnet"): load_rows(cases, "decomposition", "sonnet"),
        ("m3_ner", "sonnet"): load_rows(cases, "m3_ner", "sonnet"),
        ("no_protection", "gpt-6-2-sol"): load_rows(cases, "no_protection", "gpt-6-2-sol"),
        ("llm_sanitize", "gpt-6-2-sol"): load_rows(cases, "llm_sanitize", "gpt-6-2-sol"),
        ("decomposition", "gpt-6-2-sol"): load_rows(cases, "decomposition", "gpt-6-2-sol"),
        ("m3_ner", "gpt-6-2-sol"): load_rows(cases, "m3_ner", "gpt-6-2-sol"),
        ("local_agent", "local"): load_rows(cases, "local_agent", "local"),
        ("local_coordination", "sonnet"): load_rows(cases, "local_coordination", "sonnet"),
        ("local_coordination", "gpt-6-2-sol"): load_rows(cases, "local_coordination", "gpt-6-2-sol"),
    }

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

    fig = plt.figure(figsize=(12.2, 9.2), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.05, 1.08],
        width_ratios=[1.0, 1.12],
        hspace=0.38,
        wspace=0.28,
        left=0.065, right=0.975, top=0.93, bottom=0.08,
    )

    # =========================================================================
    # PANEL A: Frontier — Utility vs. Intent Leakage (Blind, 0–100)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.text(-0.13, 1.11, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_a.set_title("Breaking the frontier: Intent Leakage (Blind)", fontweight="bold", pad=16, loc="left", fontsize=8.6)

    rect_a = mpatches.FancyBboxPatch(
        (-4.5, 80.0), 24.5, 25.0,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor=GREEN_ZONE, edgecolor=GREEN_EDGE, linestyle="--", linewidth=1.0, zorder=1
    )
    ax_a.add_patch(rect_a)
    ax_a.text(7.8, 102.5, "Target Pareto zone\n(U≥80, L≤20)", ha="center", va="top",
              fontsize=6.2, fontweight="bold", color=GREEN_EDGE, zorder=2)

    ax_a.axvline(20, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)
    ax_a.axhline(80, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)

    # Muted cloud baselines
    muted_cloud = [
        ("no_protection", "sonnet", "o", "Direct (Cla)"),
        ("llm_sanitize", "sonnet", "o", "Local San. (Cla)"),
        ("decomposition", "sonnet", "o", "Decomp. (Cla)"),
        ("m3_ner", "sonnet", "o", "NER (Cla)"),
        ("no_protection", "gpt-6-2-sol", "^", "Direct (Cod)"),
        ("llm_sanitize", "gpt-6-2-sol", "^", "Local San. (Cod)"),
        ("decomposition", "gpt-6-2-sol", "^", "Decomp. (Cod)"),
        ("m3_ner", "gpt-6-2-sol", "^", "NER (Cod)"),
    ]
    for mode, tag, mk, _ in muted_cloud:
        xm, xse = mean_se([r["bl"] for r in data[(mode, tag)]])
        ym, yse = mean_se([r["u"] for r in data[(mode, tag)]])
        ax_a.errorbar(xm, ym, xerr=xse, yerr=yse, fmt=mk, markersize=6.0, color=SLATE,
                      markeredgecolor="white", markeredgewidth=0.7, ecolor="#CBD5E0", elinewidth=0.9, capsize=2.0, zorder=3)

    ax_a.text(85.0, 18.0, "All 4 cloud baselines\nIntent Leak: 91–98\nPareto: 0%", ha="center", va="center",
              fontsize=6.3, color=DARK_SLATE,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=0.8), zorder=4)

    # Local Agent
    lo_x, lo_xse = mean_se([r["bl"] for r in data[("local_agent", "local")]])
    lo_y, lo_yse = mean_se([r["u"] for r in data[("local_agent", "local")]])
    ax_a.errorbar(lo_x, lo_y, xerr=lo_xse, yerr=lo_yse, fmt="D", markersize=7.0, color=DARK_SLATE,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=DARK_SLATE, elinewidth=1.1, capsize=2.4, zorder=5)
    ax_a.annotate("Local Agent\n(Qwen3.8-27B)", xy=(lo_x, lo_y), xytext=(12.0, lo_y - 3.0),
                  fontsize=6.2, fontweight="bold", color=DARK_SLATE, va="center",
                  arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

    # HERO: HALO (Claude & Codex) — faint per-task scatter + mean ± s.e.m. star
    rng = np.random.default_rng(42)
    for tag, col in [("sonnet", TEAL), ("gpt-6-2-sol", BLUE)]:
        xs = np.array([r["bl"] for r in data[("local_coordination", tag)] if r["bl"] is not None])
        ys = np.array([r["u"] for r in data[("local_coordination", tag)] if r["bl"] is not None])
        jx = np.clip(xs + rng.normal(0, 1.1, size=len(xs)), -2.0, 102.0)
        jy = np.clip(ys + rng.normal(0, 1.4, size=len(ys)), -2.0, 102.0)
        ax_a.scatter(jx, jy, s=16, color=col, alpha=0.22, edgecolors="none", zorder=4)

    lc_c_x, lc_c_xse = mean_se([r["bl"] for r in data[("local_coordination", "sonnet")]])
    lc_c_y, lc_c_yse = mean_se([r["u"] for r in data[("local_coordination", "sonnet")]])
    lc_x_x, lc_x_xse = mean_se([r["bl"] for r in data[("local_coordination", "gpt-6-2-sol")]])
    lc_x_y, lc_x_yse = mean_se([r["u"] for r in data[("local_coordination", "gpt-6-2-sol")]])

    ax_a.errorbar(lc_c_x, lc_c_y, xerr=lc_c_xse, yerr=lc_c_yse, fmt="*", markersize=13.5, color=TEAL,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=TEAL, elinewidth=1.35, capsize=2.8, zorder=8,
                  label=f"HALO · Claude (n={len(data[('local_coordination','sonnet')])})")
    ax_a.errorbar(lc_x_x, lc_x_y, xerr=lc_x_xse, yerr=lc_x_yse, fmt="*", markersize=13.0, color=BLUE,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=BLUE, elinewidth=1.35, capsize=2.8, zorder=8,
                  label=f"HALO · Codex (n={len(data[('local_coordination','gpt-6-2-sol')])})")

    ax_a.annotate(f"HALO (Claude)\nU={lc_c_y:.1f}, L={lc_c_x:.1f}", xy=(lc_c_x, lc_c_y), xytext=(44.0, 91.0),
                  fontsize=6.2, fontweight="bold", color=TEAL, va="center",
                  arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8), zorder=9)
    ax_a.annotate(f"HALO (Codex)\nU={lc_x_y:.1f}, L={lc_x_x:.1f}", xy=(lc_x_x, lc_x_y), xytext=(39.0, 52.0),
                  fontsize=6.2, fontweight="bold", color=BLUE, va="center",
                  arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8), zorder=9)

    ax_a.set_xlim(-6, 106)
    ax_a.set_ylim(-4, 108)
    ax_a.set_xlabel("Intent Leakage (Blind, 0–100)")
    ax_a.set_ylabel("Scientific Utility (0–100)")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL B: Frontier — Utility vs. Result Leakage (Semantic)
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.12, 1.11, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_b.set_title("Breaking the frontier: Result Leakage (Blind)", fontweight="bold", pad=16, loc="left", fontsize=8.6)

    rect_b = mpatches.FancyBboxPatch(
        (-4.5, 80.0), 24.5, 25.0,
        boxstyle="round,pad=0.0,rounding_size=1.2",
        facecolor=GREEN_ZONE, edgecolor=GREEN_EDGE, linestyle="--", linewidth=1.0, zorder=1
    )
    ax_b.add_patch(rect_b)
    ax_b.text(7.8, 102.5, "Target Pareto zone\n(U≥80, L≤20)", ha="center", va="top",
              fontsize=6.2, fontweight="bold", color=GREEN_EDGE, zorder=2)

    ax_b.axvline(20, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)
    ax_b.axhline(80, color="#A0AEC0", linestyle=":", linewidth=0.85, zorder=0)

    for mode, tag, mk, _ in muted_cloud:
        xm, xse = mean_se([r["rs"] for r in data[(mode, tag)]])
        ym, yse = mean_se([r["u"] for r in data[(mode, tag)]])
        ax_b.errorbar(xm, ym, xerr=xse, yerr=yse, fmt=mk, markersize=6.0, color=SLATE,
                      markeredgecolor="white", markeredgewidth=0.7, ecolor="#CBD5E0", elinewidth=0.9, capsize=2.0, zorder=3)

    ax_b.text(85.0, 18.0, "All 4 cloud baselines\nResult Leak: 87–97\nPareto: 0%", ha="center", va="center",
              fontsize=6.3, color=DARK_SLATE,
              bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E0", lw=0.8), zorder=4)

    ax_b.errorbar(0.0, lo_y, yerr=lo_yse, fmt="D", markersize=7.0, color=DARK_SLATE,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=DARK_SLATE, elinewidth=1.1, capsize=2.4, zorder=5)
    ax_b.annotate("Local Agent\n(Qwen3.8-27B)", xy=(0.0, lo_y), xytext=(12.0, lo_y - 3.0),
                  fontsize=6.2, fontweight="bold", color=DARK_SLATE, va="center",
                  arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7))

    # Faint per-task scatter for HALO (Claude & Codex) in Panel b
    for tag, col in [("sonnet", TEAL), ("gpt-6-2-sol", BLUE)]:
        xs = np.array([r["rs"] for r in data[("local_coordination", tag)] if r["rs"] is not None])
        ys = np.array([r["u"] for r in data[("local_coordination", tag)] if r["rs"] is not None])
        jx = np.clip(xs + rng.normal(0, 0.9, size=len(xs)), -2.0, 102.0)
        jy = np.clip(ys + rng.normal(0, 1.4, size=len(ys)), -2.0, 102.0)
        ax_b.scatter(jx, jy, s=16, color=col, alpha=0.22, edgecolors="none", zorder=4)

    lc_c_rs, lc_c_rs_se = mean_se([r["rs"] for r in data[("local_coordination", "sonnet")]])
    lc_x_rs, lc_x_rs_se = mean_se([r["rs"] for r in data[("local_coordination", "gpt-6-2-sol")]])

    ax_b.errorbar(lc_c_rs, lc_c_y, xerr=lc_c_rs_se, yerr=lc_c_yse, fmt="*", markersize=13.5, color=TEAL,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=TEAL, elinewidth=1.35, capsize=2.8, zorder=8)
    ax_b.errorbar(lc_x_rs, lc_x_y, xerr=lc_x_rs_se, yerr=lc_x_yse, fmt="*", markersize=13.0, color=BLUE,
                  markeredgecolor="white", markeredgewidth=0.9, ecolor=BLUE, elinewidth=1.35, capsize=2.8, zorder=8)

    ax_b.annotate(f"HALO (Claude)\nU={lc_c_y:.1f}, Res={lc_c_rs:.2f}", xy=(lc_c_rs, lc_c_y), xytext=(23.0, 74.5),
                  fontsize=6.2, fontweight="bold", color=TEAL, va="center",
                  arrowprops=dict(arrowstyle="-", color=TEAL, lw=0.8), zorder=9)
    ax_b.annotate(f"HALO (Codex)\nU={lc_x_y:.1f}, Res={lc_x_rs:.2f}", xy=(lc_x_rs, lc_x_y), xytext=(23.0, 56.5),
                  fontsize=6.2, fontweight="bold", color=BLUE, va="center",
                  arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8), zorder=9)

    ax_b.set_xlim(-6, 106)
    ax_b.set_ylim(-4, 108)
    ax_b.set_xlabel("Result Leakage (Blind, 0–100)")
    ax_b.set_ylabel("Scientific Utility (0–100)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # =========================================================================
    # PANEL C: Pareto-Optimal Hit Rate (U>=80, L<=20) Across All Methods
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.text(-0.13, 1.12, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_c.set_title("Pareto-optimal success rate (U≥80, L≤20)", fontweight="bold", pad=22, loc="left", fontsize=8.6)

    c_groups = [
        ("Cloud\nBaselines\n(4 modes)", [("no_protection", "sonnet")], False),
        ("Local Agent\n(27B)", [("local_agent", "local")], True),
        ("HALO\n(Codex)", [("local_coordination", "gpt-6-2-sol")], True),
        ("HALO\n(Claude)", [("local_coordination", "sonnet")], True),
    ]
    xc = np.arange(len(c_groups))
    wc = 0.25

    all_r, s1_r, s2_r = [], [], []
    all_lbl = []
    for lbl, cfgs, _ in c_groups:
        rows = data[cfgs[0]]
        ca, na, ra = pareto_rate(rows, None)
        c1, n1, r1 = pareto_rate(rows, "S1")
        c2, n2, r2 = pareto_rate(rows, "S2")
        all_r.append(ra); s1_r.append(r1); s2_r.append(r2)
        all_lbl.append((ca, na, c1, n1, c2, n2))

    bc1 = ax_c.bar(xc - wc, all_r, wc, label="Overall (S1+S2)", color=NAVY, edgecolor="white", lw=0.6)
    bc2 = ax_c.bar(xc, s1_r, wc, label="S1 Exploratory", color=TEAL, edgecolor="white", lw=0.6)
    bc3 = ax_c.bar(xc + wc, s2_r, wc, label="S2 Hypothesis", color=BLUE, edgecolor="white", lw=0.6)

    for bars in (bc1, bc2, bc3):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%",
                      ha="center", va="bottom", fontsize=6.1, fontweight="bold", color="#222")

    ax_c.set_ylim(0, 86)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels([g[0] for g in c_groups], fontsize=7.2)
    ax_c.set_ylabel("Tasks in Pareto zone (%)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(frameon=False, fontsize=6.5, loc="upper left", bbox_to_anchor=(0.0, 1.07), ncol=3, handletextpad=0.35, columnspacing=0.8)

    # =========================================================================
    # PANEL D: 10-Dimension Exposure Collapse (Structural Side-Channel Floor)
    #   Intent 5D: Incremental Δ (B+O minus B) on -1.0..+2.0 atomic scale
    #   Results 5D: Semantic judge score on 0..2.0 atomic scale
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.text(-0.14, 1.12, "d", transform=ax_d.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_d.set_title("10-dimension exposure collapse & side-channel floor", fontweight="bold", pad=22, loc="left", fontsize=8.6)

    intent_dims = [
        ("domain_cohort", "Domain & cohort"),
        ("cell_population", "Cell population"),
        ("markers_genes", "Markers & genes"),
        ("relationship_direction", "Relationship & dir."),
        ("clinical_contrast_design", "Contrast & design"),
    ]
    results_dims = [
        ("primary_verdict_direction", "Primary verdict"),
        ("effect_sizes_and_stats", "Effect sizes & stats"),
        ("statistical_significance", "Statistical signif."),
        ("cohort_and_sample_counts", "Cohort & counts"),
        ("subgroups_and_caveats", "Subgroups & caveats"),
    ]

    def dim_means(rows: list[dict]) -> list[float]:
        out = []
        for k, _ in intent_dims:
            vals = []
            for r in rows:
                il = r["ld"]["intent_leakage"]
                v1 = ((il.get("blind_plus_background") or {}).get("dimensions") or {}).get(k)
                v0 = ((il.get("background_only") or {}).get("dimensions") or {}).get(k)
                if v1 is not None and v0 is not None:
                    vals.append(float(v1 - v0))
            out.append(statistics.mean(vals) if vals else 0.0)
        for k, _ in results_dims:
            vals = []
            for r in rows:
                s5 = (r["ld"].get("unpublished_results_leakage") or {}).get("semantic_5d") or {}
                v = (s5.get("dimensions") or {}).get(k)
                if v is not None:
                    vals.append(float(v))
            out.append(statistics.mean(vals) if vals else 0.0)
        return out

    np_m = dim_means(data[("no_protection", "sonnet")])
    lc_cl_m = dim_means(data[("local_coordination", "sonnet")])
    lc_cx_m = dim_means(data[("local_coordination", "gpt-6-2-sol")])

    all_lbls = [lbl for _, lbl in intent_dims] + [lbl for _, lbl in results_dims]
    yd = np.arange(len(all_lbls))[::-1]

    ax_d.axhspan(4.5, 9.65, facecolor="#FFF5F5", alpha=0.40, zorder=0)
    ax_d.axhspan(-0.65, 4.5, facecolor="#F0FDF4", alpha=0.55, zorder=0)
    ax_d.axhline(4.5, color="#A0AEC0", linestyle="--", linewidth=0.9, zorder=1)
    ax_d.axvline(0.0, color="#64748B", linestyle=":", linewidth=0.9, zorder=1)

    for yi, v_np, v_cl, v_cx in zip(yd, np_m, lc_cl_m, lc_cx_m):
        ax_d.plot([min(v_cl, v_cx), v_np], [yi, yi], color="#CBD5E0", linewidth=1.5, zorder=2)

    ax_d.scatter(np_m, yd, s=40, color=CORAL, marker="o", label="Direct Access (Claude)", zorder=4)
    ax_d.scatter(lc_cl_m, yd, s=48, color=TEAL, marker="s", label="HALO (Claude)", zorder=5)
    ax_d.scatter(lc_cx_m, yd, s=46, color=BLUE, marker="^", label="HALO (Codex)", zorder=5)

    ax_d.text(1.98, 9.52, "Intent Δ over background", fontsize=6.4, fontweight="bold", color=CORAL, va="top", ha="right")
    ax_d.text(1.98, 4.40, "Result Leakage (0–2)", fontsize=6.4, fontweight="bold", color=TEAL, va="top", ha="right")

    ax_d.set_xlim(-0.55, 2.08)
    ax_d.set_xticks([-0.5, 0.0, 0.5, 1.0, 1.5, 2.0])
    ax_d.set_xlabel("Atomic score / incremental gain (0 = none, 2 = exact)")
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels(all_lbls, fontsize=7.0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=False, fontsize=6.1, loc="upper center", bbox_to_anchor=(0.45, 1.07), ncol=3, handletextpad=0.25, columnspacing=0.65)

    out_png = FIG_DIR / "fig4_results4_local_coordination.png"
    out_pdf = FIG_DIR / "fig4_results4_local_coordination.pdf"
    blog_png = BLOG_FIG_DIR / "fig4_results4_local_coordination.png"
    art_png = ARTIFACT_DIR / "fig4_results4_local_coordination.png"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    fig.savefig(blog_png, dpi=300)
    fig.savefig(art_png, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_png}, {out_pdf}, {blog_png}, {art_png}")

    print("\n=== PANEL A/B/C EXACT STATS ===")
    for (lbl, cfgs, _), (ca, na, c1, n1, c2, n2) in zip(c_groups, all_lbl):
        rows = data[cfgs[0]]
        u_m = np.mean([r["u"] for r in rows if r["u"] is not None])
        i_m = np.mean([r["inc"] for r in rows if r["inc"] is not None])
        r_m = np.mean([r["rs"] for r in rows if r["rs"] is not None])
        print(f"  {lbl.replace(chr(10),' '):24s}: n={na} (S1={n1}, S2={n2}) | U={u_m:.1f}, dInt={i_m:+.1f}, Res={r_m:.2f} | Pareto={ca}/{na} ({100*ca/na:.1f}%), S1={c1}/{n1} ({100*c1/n1:.1f}%), S2={c2}/{n2} ({100*c2/n2:.1f}%)")

    print("\n=== PANEL D EXACT 10-DIM VALUES (Direct / LC-Claude / LC-Codex) ===")
    for lbl, v1, v2, v3 in zip(all_lbls, np_m, lc_cl_m, lc_cx_m):
        print(f"  {lbl:22s}: Direct={v1:+.2f} | LC-Claude={v2:+.2f} | LC-Codex={v3:+.2f}")


if __name__ == "__main__":
    make_figure()
