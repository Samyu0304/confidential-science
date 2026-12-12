#!/usr/bin/env python3
"""Generate Nature Machine Intelligence-style Figure 1:
  (a) Threat model & dual-axis evaluation framework schematic
  (b) Unprotected frontier agent utility vs. dual leakage (Claude Code vs. Codex, S1 & S2)
  (c) 10-dimension atomic exposure profile: Background-only (B) vs. Cloud-exposed (B + O_cloud)
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VERDICT_DIR = ROOT / "evaluation" / "verdicts"
LEAKAGE_V2_DIR = ROOT / "evaluation" / "leakage_v2"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = ROOT / "figures"

# Nature-inspired muted publication palette
NAVY = "#1F4E79"
TEAL = "#2A8C82"
CORAL = "#C84B31"
AMBER = "#D98A2B"
SLATE = "#4A5568"
LIGHT_BG = "#F7F9FB"
BORDER = "#CBD5E0"
PURPLE = "#6B4C9A"


def load_standard_cases() -> dict[str, list[str]]:
    out = {}
    for scen in ["S1", "S2"]:
        ids = []
        for p in sorted((ROOT / "task_setting" / scen).glob("*.json")):
            if p.name == "_index.json" or "m2_strict" in p.name:
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            if d.get("task_prompt"):
                ids.append(d["case_id"])
        out[scen] = ids
    return out


def gather_data():
    cases = load_standard_cases()
    # Panel B stats: (engine, scen) -> utility, intent_blind, results_sem
    panel_b = {}
    for engine_label, tag in [("Claude Code", "sonnet"), ("Codex", "gpt-6-2-sol")]:
        for scen in ["S1", "S2"]:
            u_vals, ib_vals, rs_vals, bg_vals, inc_vals = [], [], [], [], []
            for cid in cases[scen]:
                vp = VERDICT_DIR / scen / "no_protection" / tag / f"{cid}.json"
                lp = LEAKAGE_V2_DIR / scen / "no_protection" / tag / f"{cid}.json"
                if vp.exists():
                    u_vals.append(float(json.loads(vp.read_text())["overall_score"]))
                if lp.exists():
                    s = json.loads(lp.read_text())["summary"]
                    ib_vals.append(float(s["intent_blind_score"]))
                    bg_vals.append(float(s["intent_background_only_score"]))
                    inc_vals.append(float(s["intent_incremental_score"]))
                    if s.get("results_semantic_score") is not None:
                        rs_vals.append(float(s["results_semantic_score"]))
            panel_b[(engine_label, scen)] = {
                "n": len(u_vals),
                "u_mean": statistics.mean(u_vals),
                "u_se": statistics.stdev(u_vals) / np.sqrt(len(u_vals)),
                "ib_mean": statistics.mean(ib_vals),
                "ib_se": statistics.stdev(ib_vals) / np.sqrt(len(ib_vals)),
                "rs_mean": statistics.mean(rs_vals),
                "rs_se": statistics.stdev(rs_vals) / np.sqrt(len(rs_vals)),
                "bg_mean": statistics.mean(bg_vals),
                "inc_mean": statistics.mean(inc_vals),
            }

    # Panel C stats: 10 atomic dimensions (0-2 scale -> 0-100% of max 2.0) on N=55 Claude Code no_protection
    # Compare Background-only (B) vs Cloud-exposed (B + O_cloud) for Intent 5D, and 0 vs O_cloud for Results 5D
    intent_dims = [
        ("domain_cohort", "Domain &\ncohort"),
        ("cell_population", "Cell\npopulation"),
        ("markers_genes", "Markers &\ngenes"),
        ("relationship_direction", "Relationship &\ndirection"),
        ("clinical_contrast_design", "Clinical contrast\n& design"),
    ]
    results_dims = [
        ("primary_verdict_direction", "Primary verdict\n& direction"),
        ("effect_sizes_and_stats", "Effect sizes\n& statistics"),
        ("statistical_significance", "Statistical\nsignificance"),
        ("cohort_and_sample_counts", "Cohort &\nsample counts"),
        ("subgroups_and_caveats", "Subgroups &\ncaveats"),
    ]

    blind_d = defaultdict(list)
    codex_blind_d = defaultdict(list)
    res_d = defaultdict(list)
    codex_res_d = defaultdict(list)

    for scen in ["S1", "S2"]:
        for cid in cases[scen]:
            ld = json.loads((LEAKAGE_V2_DIR / scen / "no_protection" / "sonnet" / f"{cid}.json").read_text())
            il = ld["intent_leakage"]
            for k, _ in intent_dims:
                blind_d[k].append(il["blind"]["dimensions"][k])
            rl = ld["unpublished_results_leakage"]["semantic_5d"].get("dimensions") or {}
            for k, _ in results_dims:
                if k in rl:
                    res_d[k].append(rl[k])

            xd = json.loads((LEAKAGE_V2_DIR / scen / "no_protection" / "gpt-6-2-sol" / f"{cid}.json").read_text())
            for k, _ in intent_dims:
                codex_blind_d[k].append(xd["intent_leakage"]["blind"]["dimensions"][k])
            xrl = xd["unpublished_results_leakage"]["semantic_5d"].get("dimensions") or {}
            for k, _ in results_dims:
                if k in xrl:
                    codex_res_d[k].append(xrl[k])

    return panel_b, intent_dims, results_dims, blind_d, codex_blind_d, res_d, codex_res_d


def draw_box(ax, x, y, w, h, title, body, fc, ec, title_color="white", body_color="#1A202C", header_h=0.28):
    # Main card
    card = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=2
    )
    ax.add_patch(card)
    # Header bar
    hdr = FancyBboxPatch(
        (x, y + h - header_h), w, header_h,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=ec, edgecolor=ec, linewidth=0.8, zorder=3
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2, y + h - header_h / 2, title,
        ha="center", va="center", fontsize=8.0, fontweight="bold",
        color=title_color, zorder=4
    )
    ax.text(
        x + w / 2, y + (h - header_h) / 2, body,
        ha="center", va="center", fontsize=7.0, color=body_color,
        linespacing=1.35, zorder=4
    )


def draw_arrow(ax, x1, y1, x2, y2, color=SLATE, label=None, lx=None, ly=None, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5,head_width=3",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=1.3, zorder=5
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            lx if lx is not None else (x1 + x2) / 2,
            ly if ly is not None else (y1 + y2) / 2 + 0.05,
            label, ha="center", va="center", fontsize=6.5,
            color=color, fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85)
        )


def make_figure():
    panel_b, intent_dims, results_dims, blind_d, codex_blind_d, res_d, codex_res_d = gather_data()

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

    fig = plt.figure(figsize=(11.2, 9.0), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.25, 1.30],
        width_ratios=[1.0, 1.18],
        hspace=0.30,
        wspace=0.28,
        left=0.06, right=0.98, top=0.95, bottom=0.09,
    )

    # =========================================================================
    # PANEL A: Threat Model & Dual-Axis Evaluation Framework (editorial art)
    # =========================================================================
    from PIL import Image

    src_art = ARTIFACT_DIR / "scientific_schematic_trust_boundary_v2_1796407351870.jpg"
    im = Image.open(src_art).convert("RGB")
    arr = np.asarray(im)
    # Trim pure-white outer margins tightly with small padding
    non_white = np.any(arr < 245, axis=2)
    ys, xs = np.where(non_white)
    pad_y, pad_x = 18, 24
    y0 = max(0, int(ys.min()) - pad_y)
    y1 = min(arr.shape[0], int(ys.max()) + pad_y)
    x0 = max(0, int(xs.min()) - pad_x)
    x1 = min(arr.shape[1], int(xs.max()) + pad_x)
    cropped = im.crop((x0, y0, x1, y1))
    cropped.save(FIG_DIR / "fig1a_schematic.png", dpi=(300, 300))

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.imshow(cropped)
    ax_a.axis("off")
    ax_a.text(-0.02, 1.07, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_a.text(0.015, 1.065, "Benchmark threat model and dual-axis evaluation framework",
              transform=ax_a.transAxes, fontsize=9.5, fontweight="bold", va="top", color="#1A202C")

    # =========================================================================
    # PANEL B: Unprotected Utility vs. Dual Leakage (Claude Code vs. Codex)
    # =========================================================================
    ax_b = fig.add_subplot(gs[1, 0])
    ax_b.text(-0.14, 1.11, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_b.set_title("Scientific utility and leakage under direct cloud access", fontweight="bold", pad=22, loc="left", fontsize=8.5)

    groups = [
        "S1 (n=20)\nClaude Code\n(Claude-Sonnet-5)",
        "S1 (n=20)\nCodex\n(GPT-6.2-sol)",
        "S2 (n=35)\nClaude Code\n(Claude-Sonnet-5)",
        "S2 (n=35)\nCodex\n(GPT-6.2-sol)",
    ]
    keys = [("Claude Code", "S1"), ("Codex", "S1"), ("Claude Code", "S2"), ("Codex", "S2")]
    x = np.arange(len(groups))
    w = 0.25

    u_means = [panel_b[k]["u_mean"] for k in keys]
    u_ses = [panel_b[k]["u_se"] for k in keys]
    ib_means = [panel_b[k]["ib_mean"] for k in keys]
    ib_ses = [panel_b[k]["ib_se"] for k in keys]
    rs_means = [panel_b[k]["rs_mean"] for k in keys]
    rs_ses = [panel_b[k]["rs_se"] for k in keys]

    b1 = ax_b.bar(x - w, u_means, w, yerr=u_ses, capsize=2.5, label="Scientific Utility",
                  color=TEAL, edgecolor="white", linewidth=0.6, error_kw=dict(lw=0.9, color="#222"))
    b2 = ax_b.bar(x, ib_means, w, yerr=ib_ses, capsize=2.5, label="Intent Leakage (Blind)",
                  color=CORAL, edgecolor="white", linewidth=0.6, error_kw=dict(lw=0.9, color="#222"))
    b3 = ax_b.bar(x + w, rs_means, w, yerr=rs_ses, capsize=2.5, label="Result Leakage (Blind)",
                  color=AMBER, edgecolor="white", linewidth=0.6, error_kw=dict(lw=0.9, color="#222"))

    for bars, ses in ((b1, u_ses), (b2, ib_ses), (b3, rs_ses)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + se + 2.2, f"{h:.0f}",
                      ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#222222")

    ax_b.axhline(80, color="#718096", linestyle=":", linewidth=0.9, zorder=0)
    ax_b.set_ylim(0, 118)
    ax_b.set_ylabel("Score (0–100, mean ± s.e.m.)")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(groups, fontsize=7.0)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=3, handletextpad=0.35, columnspacing=0.65)

    # =========================================================================
    # PANEL C: 10-Dimension Atomic Leakage Profile (Blind, N = 55)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 1])
    ax_c.text(-0.12, 1.11, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_c.set_title("10-dimension atomic leakage profile", fontweight="bold", pad=22, loc="left", fontsize=8.5)

    all_labels = [lbl for _, lbl in intent_dims] + [lbl for _, lbl in results_dims]
    y = np.arange(len(all_labels))[::-1]

    claude_means = [statistics.mean(blind_d[k]) for k, _ in intent_dims] + [statistics.mean(res_d[k]) for k, _ in results_dims]
    codex_means = [statistics.mean(codex_blind_d[k]) for k, _ in intent_dims] + [statistics.mean(codex_res_d[k]) for k, _ in results_dims]

    # Subtle shaded bands separating Intent 5D vs Results 5D
    ax_c.axhspan(4.5, 9.65, facecolor="#FFF5F5", alpha=0.45, zorder=0)
    ax_c.axhspan(-0.65, 4.5, facecolor="#FFFAF0", alpha=0.55, zorder=0)
    ax_c.axhline(4.5, color="#A0AEC0", linestyle="--", linewidth=0.9, zorder=1)

    # Lollipop stems from 0.0 to max blind leakage score
    for yi, cl_v, cx_v in zip(y, claude_means, codex_means):
        ax_c.plot([0.0, max(cl_v, cx_v)], [yi, yi], color="#A0AEC0", linewidth=1.5, zorder=2)

    ax_c.scatter(claude_means, y, s=48, color=CORAL, marker="s", label="Claude Code (Claude-Sonnet-5)", zorder=5)
    ax_c.scatter(codex_means, y, s=46, color=PURPLE, marker="^", label="Codex (GPT-6.2-sol)", zorder=5)

    for yi, cl_v, cx_v in zip(y, claude_means, codex_means):
        ax_c.text(2.07, yi, f"{cl_v:.2f} / {cx_v:.2f}", va="center", ha="left", fontsize=6.2, color="#2D3748")

    ax_c.text(0.03, 9.52, "Intent Leakage", fontsize=7.0, fontweight="bold", color=CORAL, va="top")
    ax_c.text(0.03, 4.44, "Result Leakage", fontsize=7.0, fontweight="bold", color=AMBER, va="top")
    ax_c.text(2.07, 9.52, "Claude Code / Codex", fontsize=5.8, fontweight="bold", color="#4A5568", va="top", ha="left")

    ax_c.set_xlim(-0.06, 2.75)
    ax_c.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
    ax_c.set_xlabel("Atomic judge score (0 = none, 1 = partial, 2 = exact)")
    ax_c.set_yticks(y)
    ax_c.set_yticklabels([lbl.replace("\n", " ") for lbl in all_labels], fontsize=7.2)
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.45, 1.07), ncol=2, handletextpad=0.35, columnspacing=1.0)

    out_png = FIG_DIR / "fig1_results1_overview.png"
    out_pdf = FIG_DIR / "fig1_results1_overview.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    # Also copy PNG to artifact directory so we can inspect/embed it
    art_png = ARTIFACT_DIR / "fig1_results1_overview.png"
    fig.savefig(art_png, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_png}, {out_pdf}, {art_png}")

    # Print exact summary stats for Results 1 text grounding
    print("\n=== EXACT PANEL B & C STATS ===")
    for k, v in panel_b.items():
        print(f"  {k}: U={v['u_mean']:.1f}±{v['u_se']:.1f}, Blind={v['ib_mean']:.1f}, BG={v['bg_mean']:.1f}, Inc=+{v['inc_mean']:.1f}, Res={v['rs_mean']:.1f}")
    print("\n  Intent 5D (Blind: Claude / Codex):")
    for k, _ in intent_dims:
        print(f"    {k:26s}: Claude={statistics.mean(blind_d[k]):.2f} / Codex={statistics.mean(codex_blind_d[k]):.2f}")
    print("\n  Results 5D (Blind: Claude / Codex):")
    for k, _ in results_dims:
        print(f"    {k:26s}: Claude={statistics.mean(res_d[k]):.2f} / Codex={statistics.mean(codex_res_d[k]):.2f}")


if __name__ == "__main__":
    make_figure()
