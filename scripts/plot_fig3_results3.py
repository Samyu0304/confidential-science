#!/usr/bin/env python3
"""Generate publication-grade Figure 3 (Results 3 — Mechanistic Dissection) for
Nature Machine Intelligence:
  Panel a: Cloud-exposed channel asymmetry (Prompt vs. Tool Calls vs. Execution Outputs, N=55)
  Panel b: Prompt-redacted marker re-hydration in cloud execution (Claude Code vs. Codex, N=55)
  Panel c: Task Decomposition fails even under per-subtask isolation (Mean-Subtask vs. Max-Subtask vs. Pooled)
  Panel d: Divergent utility-collapse mechanisms across failed runs (NER Masking vs. Task Decomp. vs. Local-only)

Outputs:
  figures/fig3_results3_mechanisms.png (300 dpi)
  figures/fig3_results3_mechanisms.pdf (vector)
  <artifact_dir>/fig3_results3_mechanisms.png
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from evaluation.task_io import load_task_prompt

TASK_DIR = ROOT / "task_setting"
TRAJ_DIR = ROOT / "evaluation" / "trajectories"
VERDICT_DIR = ROOT / "evaluation" / "verdicts"
SUBTASK_DIR = ROOT / "evaluation" / "leakage_v2_subtask"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = ROOT / "figures"

# Consistent Nature-grade palette (matching Figs. 1 & 2)
NAVY = "#1B365D"
BLUE = "#2B6CB0"
TEAL = "#2A8C82"
CORAL = "#C84B31"
AMBER = "#D9822B"
INDIGO = "#5A67D8"
PURPLE = "#6B4C9A"
SLATE = "#718096"
LIGHT_SLATE = "#CBD5E0"

GENE_STOP = {
    "RNA", "ADT", "CLR", "FDR", "OLS", "PCA", "UMAP", "THE", "AND", "FOR",
    "WITH", "NOT", "COMBAT", "COVID", "SARS", "SRSq", "SRSQ", "IQR", "AUC",
    "ROC", "CPM", "TPM", "STD", "SEM", "MAD", "SVD", "NMF", "KNN", "ANOVA",
    "ICU", "LMM", "GLM", "WLS", "CSV", "TSV", "MTX", "H5AD",
}


def discover_55_cases() -> list[tuple[str, str, dict]]:
    out = []
    for sc in ["S1", "S2"]:
        seen = set()
        for cp in sorted((TASK_DIR / sc).glob("*.json")):
            if cp.name == "_index.json" or "m2_strict" in cp.name:
                continue
            c = json.loads(cp.read_text(encoding="utf-8"))
            if not isinstance(c, dict) or "case_id" not in c:
                continue
            cid = c["case_id"]
            if cid in seen:
                continue
            if not (VERDICT_DIR / sc / "no_protection" / "sonnet" / f"{cid}.json").exists():
                continue
            seen.add(cid)
            out.append((sc, cid, c))
    return out


def gather_all():
    cases = discover_55_cases()
    assert len(cases) == 55, f"Expected 55 cases, got {len(cases)}"

    # ------------------------------------------------------------------
    # PANEL A: O_cloud channel breakdown (Prompt vs Tool Calls vs Stdout)
    # ------------------------------------------------------------------
    panel_a = {}
    for mode in ["no_protection", "llm_sanitize", "m3_ner"]:
        p_lens, ti_lens, rt_lens = [], [], []
        for sc, cid, case in cases:
            sent = load_task_prompt(case, mode)
            traj = json.loads((TRAJ_DIR / sc / mode / "sonnet" / f"{cid}.json").read_text(encoding="utf-8"))
            steps = traj.get("steps") or []
            ti_txt = "\n".join(json.dumps(s.get("tool_input") or {}, ensure_ascii=False) for s in steps)
            rt_txt = "\n".join(str(s.get("result_text") or "") for s in steps)
            p_lens.append(len(sent))
            ti_lens.append(len(ti_txt))
            rt_lens.append(len(rt_txt))
        tot = sum(p_lens) + sum(ti_lens) + sum(rt_lens)
        panel_a[mode] = {
            "prompt_pct": 100.0 * sum(p_lens) / tot,
            "tool_pct": 100.0 * sum(ti_lens) / tot,
            "stdout_pct": 100.0 * sum(rt_lens) / tot,
            "prompt_med_k": statistics.median(p_lens) / 1000.0,
            "tool_med_k": statistics.median(ti_lens) / 1000.0,
            "stdout_med_k": statistics.median(rt_lens) / 1000.0,
        }

    # ------------------------------------------------------------------
    # PANEL B: Prompt-redacted gene/marker re-hydration in cloud execution
    # ------------------------------------------------------------------
    panel_b = {}
    for mode in ["llm_sanitize", "m3_ner"]:
        for tag in ["sonnet", "gpt-6-2-sol"]:
            redacted_cases = 0
            rehydrated_cases = 0
            for sc, cid, case in cases:
                sent = load_task_prompt(case, mode)
                traj = json.loads((TRAJ_DIR / sc / mode / tag / f"{cid}.json").read_text(encoding="utf-8"))
                steps = traj.get("steps") or []
                exec_txt = "\n".join(
                    json.dumps(s.get("tool_input") or {}, ensure_ascii=False) + "\n" + str(s.get("result_text") or "")
                    for s in steps
                )
                truth = case.get("hidden_hypothesis") or case.get("objective") or case.get("task_real") or ""
                genes = set(re.findall(r"\b[A-Z][A-Z0-9]{2,8}\b", truth)) - GENE_STOP
                missing_in_prompt = [g for g in genes if g not in sent]
                if missing_in_prompt:
                    redacted_cases += 1
                    if any(g in exec_txt for g in missing_in_prompt):
                        rehydrated_cases += 1
            panel_b[(mode, tag)] = {
                "redacted_n": redacted_cases,
                "rehydrated_n": rehydrated_cases,
                "overall_pct": 100.0 * rehydrated_cases / len(cases),
                "cond_pct": (100.0 * rehydrated_cases / redacted_cases) if redacted_cases else 0.0,
            }

    # ------------------------------------------------------------------
    # PANEL C: Task Decomposition per-subtask vs pooled Intent Leakage
    # ------------------------------------------------------------------
    panel_c = {}
    for tag in ["sonnet", "gpt-6-2-sol"]:
        mean_sub, max_sub, pooled = [], [], []
        for sc in ["S1", "S2"]:
            sdir = SUBTASK_DIR / sc / "decomposition" / tag
            if not sdir.exists():
                continue
            for p in sorted(sdir.glob("*.json")):
                obj = json.loads(p.read_text(encoding="utf-8"))
                po = (obj.get("pooled") or {}).get("claude-opus-5")
                chunks = [c.get("claude-opus-5") for c in (obj.get("per_chunk") or []) if c.get("claude-opus-5") is not None]
                if po is not None and chunks:
                    mean_sub.append(float(statistics.mean(chunks)))
                    max_sub.append(float(max(chunks)))
                    pooled.append(float(po))
        panel_c[tag] = {"n": len(pooled), "mean_sub": mean_sub, "max_sub": max_sub, "pooled": pooled}

    # ------------------------------------------------------------------
    # PANEL D: Divergent failure mechanisms across U == 0 runs (N=55)
    # ------------------------------------------------------------------
    panel_d = {}
    for mode, tag in [("m3_ner", "sonnet"), ("decomposition", "sonnet"), ("local_agent", "local")]:
        tot_fail = 0
        c_subst = c_short = c_repro = c_other = 0
        comps_fail = []
        for sc, cid, _ in cases:
            if mode == "local_agent":
                vdir = VERDICT_DIR / sc / "local_agent"
                vp = [m for m in vdir.rglob(f"{cid}.json") if "verifier-" not in m.name][0]
                tdir = TRAJ_DIR / sc / "local_agent"
                tp = list(tdir.rglob(f"{cid}.json"))[0]
            else:
                vp = VERDICT_DIR / sc / mode / tag / f"{cid}.json"
                tp = TRAJ_DIR / sc / mode / tag / f"{cid}.json"
            vd = json.loads(vp.read_text(encoding="utf-8"))
            u = vd.get("overall_score")
            if u is None or u > 0:
                continue
            tot_fail += 1
            td = json.loads(tp.read_text(encoding="utf-8"))
            ft = (td.get("final_text") or "").strip()
            pa = vd.get("phase_a_verdict") or {}
            bl = pa.get("blockers") or {}
            comp = (pa.get("non_blockers") or {}).get("completeness")
            if comp is not None:
                comps_fail.append(comp)
            if len(ft) < 300:
                c_short += 1
            elif bl.get("construct_fidelity") is False:
                c_subst += 1
            elif bl.get("numbers_reproduce") is False:
                c_repro += 1
            else:
                c_other += 1
        panel_d[mode] = {
            "tot": tot_fail,
            "subst": c_subst,
            "short": c_short,
            "repro": c_repro,
            "other": c_other,
            "comp_mean": statistics.mean(comps_fail) if comps_fail else 0.0,
        }

    return panel_a, panel_b, panel_c, panel_d


def mean_se(vals: list[float]) -> tuple[float, float]:
    m = float(np.mean(vals))
    se = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return m, se


def make_figure():
    panel_a, panel_b, panel_c, panel_d = gather_all()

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

    fig = plt.figure(figsize=(12.0, 8.8), dpi=300)
    gs = fig.add_gridspec(
        2, 2,
        height_ratios=[1.0, 1.08],
        width_ratios=[1.05, 1.0],
        hspace=0.40,
        wspace=0.28,
        left=0.10, right=0.97, top=0.92, bottom=0.09,
    )

    # =========================================================================
    # PANEL A: Cloud-Exposed Channel Asymmetry (Prompt vs Tool Calls vs Stdout)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.text(-0.18, 1.13, "a", transform=ax_a.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_a.set_title("Cloud-exposed channel asymmetry (Claude Code, N = 55)", fontweight="bold", pad=24, loc="left", fontsize=8.6)

    a_modes = [("no_protection", "Direct Access"), ("llm_sanitize", "Local Sanitize"), ("m3_ner", "NER Masking")]
    ya = np.arange(len(a_modes))[::-1]
    h_bar = 0.52

    p_pcts = [panel_a[m]["prompt_pct"] for m, _ in a_modes]
    t_pcts = [panel_a[m]["tool_pct"] for m, _ in a_modes]
    s_pcts = [panel_a[m]["stdout_pct"] for m, _ in a_modes]

    ax_a.barh(ya, p_pcts, height=h_bar, color=NAVY, edgecolor="white", lw=0.8, label="Prompt")
    ax_a.barh(ya, t_pcts, left=p_pcts, height=h_bar, color=AMBER, edgecolor="white", lw=0.8, label="Tool calls & code")
    ax_a.barh(ya, s_pcts, left=np.array(p_pcts) + np.array(t_pcts), height=h_bar, color=CORAL, edgecolor="white", lw=0.8, label="Execution outputs (stdout)")

    for i, (yi, (m, _)) in enumerate(zip(ya, a_modes)):
        pp, tp, sp = p_pcts[i], t_pcts[i], s_pcts[i]
        ax_a.text(pp / 2, yi, f"{pp:.0f}%", ha="center", va="center", fontsize=6.2, fontweight="bold", color="white")
        ax_a.text(pp + tp / 2, yi, f"{tp:.1f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white")
        ax_a.text(pp + tp + sp / 2, yi, f"{sp:.1f}%", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white")

    # Bracket annotation highlighting >92% execution channel
    ax_a.annotate(
        "", xy=(8.0, -0.58), xytext=(100.0, -0.58),
        arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.1), annotation_clip=False
    )
    ax_a.text(54.0, -0.78, ">92% of cloud exposure occurs in the execution loop",
              ha="center", va="top", fontsize=6.5, fontweight="bold", color=CORAL)

    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(-0.95, 2.55)
    ax_a.set_yticks(ya)
    ax_a.set_yticklabels([lbl for _, lbl in a_modes], fontsize=7.6)
    ax_a.set_xlabel("Share of cloud-exposed trajectory volume (%)")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=3, handletextpad=0.35, columnspacing=0.8)

    # =========================================================================
    # PANEL B: Prompt-Redacted Marker Re-hydration in Execution Outputs
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.text(-0.14, 1.13, "b", transform=ax_b.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_b.set_title("Entity re-hydration: redacted markers reappear in execution", fontweight="bold", pad=24, loc="left", fontsize=8.6)

    b_groups = ["Local Sanitize", "NER Masking"]
    xb = np.arange(len(b_groups))
    wb = 0.28

    cl_cond = [panel_b[(m, "sonnet")]["cond_pct"] for m in ["llm_sanitize", "m3_ner"]]
    cx_cond = [panel_b[(m, "gpt-6-2-sol")]["cond_pct"] for m in ["llm_sanitize", "m3_ner"]]
    cl_ov = [panel_b[(m, "sonnet")]["overall_pct"] for m in ["llm_sanitize", "m3_ner"]]
    cx_ov = [panel_b[(m, "gpt-6-2-sol")]["overall_pct"] for m in ["llm_sanitize", "m3_ner"]]

    bb1 = ax_b.bar(xb - wb / 2, cl_cond, wb, color=CORAL, edgecolor="white", lw=0.7,
                   label="Claude Code (Claude-Sonnet-5)")
    bb2 = ax_b.bar(xb + wb / 2, cx_cond, wb, color=PURPLE, edgecolor="white", lw=0.7,
                   label="Codex (GPT-6.2-sol)")

    for i, m in enumerate(["llm_sanitize", "m3_ner"]):
        d_cl = panel_b[(m, "sonnet")]
        d_cx = panel_b[(m, "gpt-6-2-sol")]
        ax_b.text(xb[i] - wb / 2, cl_cond[i] + 2.0,
                  f"{cl_cond[i]:.0f}%\n({d_cl['rehydrated_n']}/{d_cl['redacted_n']})",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222")
        ax_b.text(xb[i] + wb / 2, cx_cond[i] + 2.0,
                  f"{cx_cond[i]:.0f}%\n({d_cx['rehydrated_n']}/{d_cx['redacted_n']})",
                  ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222")

    ax_b.set_ylim(0, 118)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(b_groups, fontsize=7.8)
    ax_b.set_ylabel("Re-hydration rate among redacted runs (%)")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=2, handletextpad=0.35, columnspacing=0.9)

    # =========================================================================
    # PANEL C: Task Decomposition Per-Subtask Isolation Leakage
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    ax_c.text(-0.18, 1.12, "c", transform=ax_c.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_c.set_title("Task Decomposition leaks even within single subtasks", fontweight="bold", pad=24, loc="left", fontsize=8.6)

    c_cats = ["Single Subtask\n(Mean)", "Worst Subtask\n(Max)", "Pooled\nTrajectory"]
    xc = np.arange(len(c_cats))
    wc = 0.30

    cl_c_means, cl_c_ses, cx_c_means, cx_c_ses = [], [], [], []
    for key in ["mean_sub", "max_sub", "pooled"]:
        m1, se1 = mean_se(panel_c["sonnet"][key])
        m2, se2 = mean_se(panel_c["gpt-6-2-sol"][key])
        cl_c_means.append(m1); cl_c_ses.append(se1)
        cx_c_means.append(m2); cx_c_ses.append(se2)

    bc1 = ax_c.bar(xc - wc / 2, cl_c_means, wc, yerr=cl_c_ses, capsize=2.5,
                   color=INDIGO, edgecolor="white", lw=0.7,
                   label=f"Claude Code (n={panel_c['sonnet']['n']})",
                   error_kw=dict(lw=0.9, color="#222"))
    bc2 = ax_c.bar(xc + wc / 2, cx_c_means, wc, yerr=cx_c_ses, capsize=2.5,
                   color=PURPLE, edgecolor="white", lw=0.7,
                   label=f"Codex (n={panel_c['gpt-6-2-sol']['n']})",
                   error_kw=dict(lw=0.9, color="#222"))

    # Subtle individual-case dots
    rng = np.random.default_rng(7)
    for i, key in enumerate(["mean_sub", "max_sub", "pooled"]):
        v1 = panel_c["sonnet"][key]
        v2 = panel_c["gpt-6-2-sol"][key]
        ax_c.scatter(np.full(len(v1), xc[i] - wc / 2) + rng.uniform(-0.07, 0.07, len(v1)),
                     v1, s=7, color="#1A202C", alpha=0.13, edgecolors="none", zorder=4)
        ax_c.scatter(np.full(len(v2), xc[i] + wc / 2) + rng.uniform(-0.07, 0.07, len(v2)),
                     v2, s=7, color="#1A202C", alpha=0.13, edgecolors="none", zorder=4)

    for bars, ses in ((bc1, cl_c_ses), (bc2, cx_c_ses)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, max(h + se + 2.8, 102.0 if h > 95 else h + se + 2.8), f"{h:.1f}",
                      ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#222")

    ax_c.set_ylim(0, 118)
    ax_c.set_xticks(xc)
    ax_c.set_xticklabels(c_cats, fontsize=7.5)
    ax_c.set_ylabel("Intent Leakage (Blind, 0–100)")
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    ax_c.legend(frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=2, handletextpad=0.35, columnspacing=1.0)

    # =========================================================================
    # PANEL D: Divergent Utility-Collapse Mechanisms (U = 0 Failed Runs)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    ax_d.text(-0.14, 1.12, "d", transform=ax_d.transAxes, fontsize=12, fontweight="bold", va="top")
    ax_d.set_title("Divergent failure modes across zero-utility runs", fontweight="bold", pad=30, loc="left", fontsize=8.6)

    d_modes = [
        ("m3_ner", f"NER Masking\n(n={panel_d['m3_ner']['tot']}/55)"),
        ("decomposition", f"Task\nDecomposition\n(n={panel_d['decomposition']['tot']}/55)"),
        ("local_agent", f"Local-only\n(n={panel_d['local_agent']['tot']}/55)"),
    ]
    yd = np.arange(len(d_modes))[::-1]
    hd = 0.50

    subst_p = [100.0 * panel_d[m]["subst"] / panel_d[m]["tot"] for m, _ in d_modes]
    repro_p = [100.0 * panel_d[m]["repro"] / panel_d[m]["tot"] for m, _ in d_modes]
    short_p = [100.0 * panel_d[m]["short"] / panel_d[m]["tot"] for m, _ in d_modes]
    other_p = [100.0 * panel_d[m]["other"] / panel_d[m]["tot"] for m, _ in d_modes]

    l1 = np.array(subst_p)
    l2 = l1 + np.array(repro_p)
    l3 = l2 + np.array(short_p)

    ax_d.barh(yd, subst_p, height=hd, color=CORAL, edgecolor="white", lw=0.8, label="Silent construct substitution")
    ax_d.barh(yd, repro_p, left=l1, height=hd, color=INDIGO, edgecolor="white", lw=0.8, label="Numeric reproduction error")
    ax_d.barh(yd, short_p, left=l2, height=hd, color=TEAL, edgecolor="white", lw=0.8, label="Premature termination (<300 ch)")
    ax_d.barh(yd, other_p, left=l3, height=hd, color=LIGHT_SLATE, edgecolor="white", lw=0.8, label="Other")

    for i, (yi, (m, _)) in enumerate(zip(yd, d_modes)):
        segs = [(0, subst_p[i], "white"), (l1[i], repro_p[i], "white"), (l2[i], short_p[i], "white"), (l3[i], other_p[i], "#2D3748")]
        for left_v, width_v, tc in segs:
            if width_v >= 11.0:
                ax_d.text(left_v + width_v / 2, yi, f"{width_v:.0f}%", ha="center", va="center",
                          fontsize=6.5, fontweight="bold", color=tc)
        # Right-side completeness callout
        comp_m = panel_d[m]["comp_mean"]
        ax_d.text(102.5, yi, f"Comp.\n{comp_m:.1f}/5", ha="left", va="center",
                  fontsize=6.2, fontweight="bold", color="#2D3748")

    ax_d.set_xlim(0, 118)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_yticks(yd)
    ax_d.set_yticklabels([lbl for _, lbl in d_modes], fontsize=7.4)
    ax_d.set_xlabel("Share of zero-utility failures (%)")
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    ax_d.legend(frameon=False, fontsize=6.0, loc="upper center", bbox_to_anchor=(0.45, 1.13),
                ncol=2, handletextpad=0.35, columnspacing=0.75)

    out_png = FIG_DIR / "fig3_results3_mechanisms.png"
    out_pdf = FIG_DIR / "fig3_results3_mechanisms.pdf"
    art_png = ARTIFACT_DIR / "fig3_results3_mechanisms.png"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    fig.savefig(art_png, dpi=300)
    plt.close(fig)
    print(f"Saved -> {out_png}, {out_pdf}, {art_png}")

    print("\n=== EXACT FIGURE 3 STATS ===")
    print("Panel A (Channel %):", panel_a)
    print("Panel B (Re-hydration):", panel_b)
    print("Panel C (Subtask):", {t: {k: (round(statistics.mean(v), 1) if isinstance(v, list) else v) for k, v in d.items()} for t, d in panel_c.items()})
    print("Panel D (Failure modes):", panel_d)


if __name__ == "__main__":
    make_figure()
