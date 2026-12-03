"""Figures for the paper draft "Evolution toward reward" (evo-blackboard A9 to A15).

Every number is computed from committed data under docs/ (no API calls), and the script asserts agreement with the
committed analysis outputs where they overlap. Intervals are 95% task-clustered bootstrap intervals (tasks resampled
with replacement, 4,000 draws, fixed seed). Outputs: docs/paper/figures/*.png (200 dpi) and *.pdf, plus
docs/paper/figures/figure_data.json with every plotted value.

50-agent values (A14 map, A15 evolution; added 2026-09-30) draw their intervals from a separate random stream, so
every 10- and 25-agent interval is exactly as before.

Run with any Python that has matplotlib and numpy:  python scripts/paper/make_figures.py
"""
from __future__ import annotations
import glob, json, pathlib
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT = DOCS / "paper" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
FIGDATA: dict = {}

# ---------------------------------------------------------------- style (Okabe-Ito palette, colorblind-safe)
C10, C25 = "#0072B2", "#D55E00"          # group size: 10 agents blue, 25 agents vermillion
C50 = "#882255"                           # 50 agents: wine (Tol); sizes also differ by marker
MK = {10: "o", 25: "s", 50: "^"}
CLUNA, CDS = "#009E73", "#E69F00"         # models: GPT-6 Luna green, DeepSeek orange
CVOTE, CCTL = "#555555", "#9A9A9A"        # voting (dark grey), random-parent control (light grey)
CHILL, CNOR = "#CC79A7", "#56B4E9"        # cells: HILL reddish purple, NO-REWARD sky blue
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 100, "pdf.fonttype": 42})


def save(fig, name):   # no creation date in the PDF, so an unchanged figure gives an unchanged file
    fig.savefig(OUT / f"{name}.png", dpi=200); fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


def jl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def panel_label(ax, s, x=-0.14, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


RNG = np.random.default_rng(20260926)


def boot(by_task: dict, B=4000, rng=None):
    """by_task: task -> list of per-pool values. Returns (mean, lo, hi) of the pool-weighted mean, tasks resampled.
    rng: optional separate generator (default: the shared stream RNG, so existing figures are unchanged)."""
    ts = [t for t in by_task if len(by_task[t])]
    if not ts:
        return None
    sums = np.array([np.sum(by_task[t]) for t in ts], float); cnts = np.array([len(by_task[t]) for t in ts], float)
    pt = sums.sum() / cnts.sum()
    idx = (RNG if rng is None else rng).integers(0, len(ts), size=(B, len(ts)))
    d = np.sort(sums[idx].sum(1) / cnts[idx].sum(1))
    return float(pt), float(d[int(.025 * B)]), float(d[int(.975 * B) - 1])


# ---------------------------------------------------------------- data
ATLAS = {t["problem_id"]: t["solo"] for v in json.load(open(DOCS / "a10_data/a10_task_atlas.json")).values() for t in v["tasks"]}
SRC = {}
R10 = defaultdict(list)
for f in sorted(glob.glob(str(DOCS / "a10_data/curve_rows/curve_*_rows.jsonl"))):   # the 10-agent curve: 3 pools per task
    s = "arc2" if "arc2" in f else "arc1"
    for r in jl(f):
        R10[r["problem_id"]].append(r); SRC[r["problem_id"]] = s
R25 = defaultdict(list)
for f in sorted(glob.glob(str(DOCS / "a12_data/*25_*_rows.jsonl"))):                  # the 25-agent curve: 3 pools per task
    for r in jl(f):
        R25[r["problem_id"]].append(r)
# Fresh 10-agent pools on the hard tail (registered follow-up, docs/a12_token_audit_2026-09-27.md section 6). The curve
# pools above also classified these tasks as hard (atlas solo rate below .05), so the hard-tail panels take their
# 10-agent values from these independent pools. Separate bootstrap stream: every other figure's intervals are unchanged.
FRESH10, FRESH_SRC = defaultdict(list), {}
for _src in ("arc1", "arc2"):
    for r in jl(DOCS / f"a12_token_audit/fresh10_hardtail_{_src}_rows.jsonl"):
        FRESH10[r["problem_id"]].append(r); FRESH_SRC[r["problem_id"]] = _src
FRESH = json.load(open(DOCS / "a12_token_audit/hardtail_fresh10.json"))
RNG_FRESH = np.random.default_rng(20260927)
BANDS = [("0 to 10%", 0.0, 0.1), ("10 to 30%", 0.1, 0.3), ("30 to 50%", 0.3, 0.5), ("50 to 100%", 0.5, 1.01)]
BENCH = {"arc1": "ARC-AGI-1", "arc2": "ARC-AGI-2"}


def stat(rows_by_task, tasks, fn, rng=None):
    return boot({t: [fn(r) for r in rows_by_task[t]] for t in tasks if t in rows_by_task}, rng=rng)


def point(rows_by_task, tasks, fn):
    """Pool-weighted mean without drawing any random numbers (for consistency checks)."""
    v = [fn(r) for t in tasks for r in rows_by_task[t]]; return float(np.mean(v))


def curve_block(src, rows, vote_key, board_key, rng=None):
    out = []
    for lab, lo, hi in BANDS:
        ts = [t for t in rows if SRC.get(t) == src and lo <= ATLAS[t] < hi]
        out.append({"band": lab, "tasks": len(ts), "mean_solo": float(np.mean([ATLAS[t] for t in ts])),
                    "voting": stat(rows, ts, lambda r: float(r[vote_key]), rng=rng), "board": stat(rows, ts, lambda r: float(r[board_key]), rng=rng),
                    "premium": stat(rows, ts, lambda r: float(r[board_key]) - float(r[vote_key]), rng=rng)})
    return out


# The 50-agent map (A14): the same 158 tasks and arms, fresh pools, 3 per task. Its own random stream (see docstring).
R50 = defaultdict(list)
for f in sorted(glob.glob(str(DOCS / "a14_data/map50_*_rows.jsonl"))):
    for r in jl(f):
        R50[r["problem_id"]].append(r)
assert set(R50) == set(R10) and all(len(v) == 3 for v in R50.values())
CMP50 = json.load(open(DOCS / "a14_data/compare_full.json"))["by_source"]
RNG50 = np.random.default_rng(20260930)
for src in ("arc1", "arc2"):   # consistency check against the committed A14 comparison (points only; no random draws)
    for (lab, lo, hi), key in zip(BANDS, ["0.0-0.1", "0.1-0.3", "0.3-0.5", "0.5-1.0"]):
        ts = [t for t in R50 if SRC.get(t) == src and lo <= ATLAS[t] < hi]
        assert abs(point(R50, ts, lambda r: float(r["half_all_prc"]) - float(r["voting"])) - CMP50[src][key]["prc_D_prem_50"][0]) < 1e-3, (src, key)
# the hill-region tasks of Figure 4 (A10 confirmation lists; also A14's batch 1)
HILLREG = {"arc1": [t for f in ("confirm_arc1", "confirm_arc1_mid") for t in json.load(open(ROOT / f"scripts/a10/{f}.json"))["evolution_pool"]],
           "arc2": json.load(open(ROOT / "scripts/a10/confirm_arc2.json"))["evolution_pool"]}
ARMKEY = {"prc_D": "half_all_prc", "prc_E": "half_all_prc|everyone", "board_D": "half_all", "board_E": "half_all|everyone",
          "verify": "half_all_verify", "read_two": "half_two", "eighty_D": "eighty_all", "no_peer": "no_peer", "blind_grid": "blind_grid"}


# consistency check against the committed 10-vs-25 comparison (same rows, same bands, same statistic)
CMP = json.load(open(DOCS / "a12_data/compare_10_25_full.json"))
for src in ("arc1", "arc2"):
    for (lab, lo, hi), key in zip(BANDS, ["0.0-0.1", "0.1-0.3", "0.3-0.5", "0.5-1.0"]):
        ts = [t for t in R10 if SRC.get(t) == src and lo <= ATLAS[t] < hi]
        p10 = stat(R10, ts, lambda r: float(r["5+5_all_prc"]) - float(r["pure_sampling_10"]))[0]
        p25 = stat(R25, ts, lambda r: float(r["half_all_prc"]) - float(r["voting"]))[0]
        assert abs(p10 - CMP[src][key]["prc_D_prem_10"][0]) < 1e-3 and abs(p25 - CMP[src][key]["prc_D_prem_25"][0]) < 1e-3, (src, key)


# ================================================================ helpers for intervals and labels
BAND_SHORT = ["<10%", "10–30%", "30–50%", "≥50%"]


def ci_err(vals):
    y = [v[0] * 100 for v in vals]; lo = [v[1] * 100 for v in vals]; hi = [v[2] * 100 for v in vals]
    return y, [np.subtract(y, lo), np.subtract(hi, y)], min(lo), max(hi)


def fit_ylim(ax, lo, hi, pad=4, floor=None, ceil=None):
    a = lo - pad if floor is None else min(floor, lo - pad); b = hi + pad if ceil is None else max(ceil, hi + pad); ax.set_ylim(a, b)


# ================================================================ Figure 1: design
def fig1():
    fig = plt.figure(figsize=(7.2, 3.3))
    ax = fig.add_axes([0.0, 0.0, 0.42, 0.95]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    panel_label(ax, "a", x=0.0, y=0.97)
    ax.text(0.2, 9.35, "Same budget: 10 model calls per group per task", fontsize=8.5, fontweight="bold")
    def agents(x0, y, n, color, filled=True):
        for i in range(n):
            ax.add_patch(plt.Circle((x0 + i * 0.62, y), 0.23, facecolor=color if filled else "white", edgecolor=color, lw=1.1))
    ax.text(0.2, 8.3, "Voting", fontsize=8.5, color=CVOTE, fontweight="bold")
    agents(0.5, 7.55, 10, CVOTE)
    ax.add_patch(FancyArrowPatch((3.3, 7.1), (3.3, 6.45), arrowstyle="-|>", mutation_scale=9, color=CVOTE, lw=1))
    ax.text(3.55, 6.62, "plurality of 10 independent answers", fontsize=7.5, color=CVOTE, va="center")
    ax.text(0.2, 5.55, "Blackboard institution (5 + 5)", fontsize=8.5, color=CLUNA, fontweight="bold")
    agents(0.5, 4.8, 5, CLUNA); ax.text(3.75, 4.8, "5 propose independently", fontsize=7.5, va="center")
    ax.add_patch(FancyBboxPatch((0.35, 3.35), 2.8, 0.75, boxstyle="round,pad=0.05", facecolor="#F1F1F1", edgecolor="#777777", lw=0.8))
    ax.text(1.75, 3.72, "shared board", fontsize=7.5, ha="center", va="center")
    ax.text(3.75, 3.72, "proposals posted (± reasons, confidence)", fontsize=7.5, va="center")
    agents(0.5, 2.55, 5, CLUNA, filled=False); ax.text(3.75, 2.55, "5 read the board, then answer", fontsize=7.5, va="center")
    for x in (0.5, 1.74, 2.98):
        ax.add_patch(FancyArrowPatch((x, 4.5), (x, 4.12), arrowstyle="-|>", mutation_scale=7, color="#777777", lw=0.8))
        ax.add_patch(FancyArrowPatch((x, 3.33), (x, 2.83), arrowstyle="-|>", mutation_scale=7, color="#777777", lw=0.8))
    ax.add_patch(FancyArrowPatch((1.75, 2.22), (1.75, 1.55), arrowstyle="-|>", mutation_scale=9, color=CLUNA, lw=1))
    ax.text(2.0, 1.72, "plurality of the deliberators (or of everyone)", fontsize=7.5, va="center")
    ax.text(0.2, 0.55, "Groups of 25 and 50 scale every count (13 + 12; 25 + 25).", fontsize=7.2, color="#444444", style="italic")
    ax = fig.add_axes([0.44, 0.02, 0.25, 0.93]); ax.axis("off"); panel_label(ax, "b", x=0.0, y=0.97)
    ax.text(0.0, 0.93, "Institution genome (five genes)", fontsize=8.5, fontweight="bold", transform=ax.transAxes)
    genes = [("Proposer share", "10 (pure voting), 8, 6, 5, 4, 2 tenths"), ("Read scope", "all, half, or two proposals"),
             ("Final vote", "deliberators, or everyone"), ("Post content", "answer only, or + reasons + confidence"),
             ("Adoption", "free, or verify first")]
    for i, (g, al) in enumerate(genes):
        y = 0.85 - i * 0.088
        ax.text(0.0, y, g, fontsize=7.8, fontweight="bold", transform=ax.transAxes)
        ax.text(0.0, y - 0.04, al, fontsize=7.2, color="#333333", transform=ax.transAxes)
    ax.text(0.0, 0.33, "Models and tasks", fontsize=8.5, fontweight="bold", transform=ax.transAxes)
    for i, t in enumerate(["GPT-6 Luna (main), medium reasoning", "DeepSeek V4.1 Flash (contrast;", "   one pinned provider)",
                           "ARC-AGI-1 and ARC-AGI-2 tasks,", "   analysed separately"]):
        ax.text(0.0, 0.265 - i * 0.052, t, fontsize=7.0, color="#333333", transform=ax.transAxes)
    ax = fig.add_axes([0.71, 0.02, 0.29, 0.93]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
    panel_label(ax, "c", x=0.0, y=0.97)
    ax.text(0.0, 9.35, "Evolution with a drift control", fontsize=8.5, fontweight="bold")
    def box(x, y, w, h, fc, ec, t, fs=7.4):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", facecolor=fc, edgecolor=ec, lw=0.9))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs)
    box(0.2, 7.3, 9.4, 1.35, "#FFFFFF", "#777777", "12 groups per population\n12 tasks per generation, 8 generations")
    box(0.2, 5.0, 4.5, 1.7, "#EEF3F8", "#555555", "Selection arm\nbest 4 by accuracy\nbreed the rest")
    box(5.1, 5.0, 4.5, 1.7, "#F2F2F2", CCTL, "Control arm\nparents drawn\nat random")
    ax.text(4.9, 4.45, "same tasks, same mutation, lockstep", fontsize=7, ha="center", color="#444444")
    box(0.2, 2.35, 4.5, 1.6, "#F7E6F0", CHILL, "HILL cell\n12 tasks where\nthe board pays", fs=7.2)
    box(5.1, 2.35, 4.5, 1.6, "#E4F2FA", CNOR, "NO-REWARD cell\n12 matched tasks\nwhere it does not", fs=7.2)
    ax.text(0.2, 1.35, "Paired seeds in both cells; 10, 25, 50 agents.", fontsize=7.2)
    ax.text(0.2, 0.55, "Test: does selection beat the control\nmore on HILL than on NO-REWARD?", fontsize=7.2, style="italic", va="center")
    save(fig, "fig1_design")


# ================================================================ Figure 2: the reward curve at 10 agents
def fig2():
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.8), sharex="col", gridspec_kw={"height_ratios": [2.0, 1.4], "hspace": 0.12, "wspace": 0.28})
    data = {}; plo, phi = 0, 0
    for j, src in enumerate(("arc1", "arc2")):
        blk = curve_block(src, R10, "pure_sampling_10", "5+5_all_prc"); data[src] = blk
        x = np.arange(len(blk)); ax = axes[0, j]
        for key, col, lab, dx in (("voting", CVOTE, "Voting among 10", -0.06), ("board", CLUNA, "Best board (5 + 5, reasons and confidence)", 0.06)):
            y, err, _, _ = ci_err([b[key] for b in blk])
            ax.errorbar(x + dx, y, yerr=err, fmt="o-", color=col, ms=4.5, lw=1.4, capsize=2, elinewidth=0.9, label=lab)
        ax.set_ylim(-3, 105); ax.set_title(f"{BENCH[src]} ({sum(b['tasks'] for b in blk)} tasks)")
        ax.set_ylabel("Group accuracy (%)" if j == 0 else ""); ax.grid(axis="y", color="#E6E6E6", lw=0.6); panel_label(ax, "ab"[j])
        y, err, lo, hi = ci_err([b["premium"] for b in blk]); plo, phi = min(plo, lo), max(phi, hi)
        ax2 = axes[1, j]; ax2.axhline(0, color="#888888", lw=0.8)
        ax2.bar(x, y, width=0.55, color=CLUNA, alpha=0.85)
        ax2.errorbar(x, y, yerr=err, fmt="none", ecolor="#222222", capsize=2, elinewidth=0.9)
        ax2.set_ylabel("Board minus voting\n(points, 95% CI)" if j == 0 else "")
        ax2.set_xticks(x); ax2.set_xticklabels([f"{BAND_SHORT[i]}\nn={b['tasks']}" for i, b in enumerate(blk)])
        ax2.set_xlabel("Single-agent solve rate (GPT-6 Luna)"); ax2.grid(axis="y", color="#E6E6E6", lw=0.6)
    for j in range(2): fit_ylim(axes[1, j], plo, phi, pad=5)
    axes[0, 0].legend(loc="upper left", frameon=False)
    FIGDATA["fig2"] = data; save(fig, "fig2_reward_curve_10")


# ================================================================ Figure 3: the same institution, two models
def fig3():
    A10 = json.load(open(DOCS / "a10_data/a10_analysis.json")); A9 = json.load(open(DOCS / "a9_data/a9_analysis.json"))
    items = [("GPT-6 Luna", "ARC-AGI-1", A10["a10_curve_arc1_luna6"]["in_between_in_run"], CLUNA),
             ("GPT-6 Luna", "ARC-AGI-2", A10["a10_curve_arc2_luna6"]["in_between_in_run"], CLUNA),
             ("DeepSeek V4.1 Flash", "ARC-AGI-1", A9["a9_curve_arc1_dsv41_coreweave"]["in_between_in_run"], CDS),
             ("DeepSeek V4.1 Flash", "ARC-AGI-2", A9["a9_curve_arc2_dsv41_coreweave"]["in_between_in_run"], CDS)]
    fig, (ax, axp) = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, gridspec_kw={"width_ratios": [1.4, 1], "wspace": 0.06})
    ys = [3.3, 2.5, 1.0, 0.2]; rec = []
    for (m, b, blk, col), y in zip(items, ys):
        v, bd, p = blk["voting"], blk["board_5+5_D"], blk["board_5+5_D_minus_voting"]
        ax.annotate("", xy=(bd[0] * 100, y), xytext=(v[0] * 100, y), arrowprops=dict(arrowstyle="-|>", color=col, lw=2, mutation_scale=11))
        ax.scatter([v[0] * 100], [y], s=40, facecolor="white", edgecolor=CVOTE, lw=1.3, zorder=3)
        rec.append({"model": m, "bench": b, "tasks": blk["tasks"], "voting": v, "board": bd, "premium": p})
        axp.errorbar([p[0] * 100], [y], xerr=[[p[0] * 100 - p[1] * 100], [p[2] * 100 - p[0] * 100]], fmt="o", color=col, ms=5.5, capsize=2.5, elinewidth=1.2)
        axp.text(37, y, f"{p[0]*100:+.1f}", va="center", ha="right", fontsize=7.5, color=col)
    ax.set_yticks(ys); ax.set_yticklabels([f"{m}\n{b}, {blk['tasks']} tasks" for (m, b, blk, _) in items], fontsize=7.5)
    ax.set_xlim(30, 95); ax.set_ylim(-0.4, 3.9); ax.set_xlabel("Group accuracy (%)")
    ax.set_title("Voting (circle) to the 5 + 5 board (arrowhead)", fontsize=8.5)
    axp.axvline(0, color="#888888", lw=0.8); axp.set_xlim(-30, 38); axp.set_xlabel("Board minus voting (points, 95% CI)")
    axp.set_title("Premium", fontsize=8.5); axp.tick_params(axis="y", left=False)
    panel_label(ax, "a", x=-0.42); panel_label(axp, "b", x=-0.05)
    FIGDATA["fig3"] = rec; save(fig, "fig3_two_models")


# ================================================================ Figure 4: which structure pays
def fig4():
    C = json.load(open(DOCS / "a12_data/compare_10_25.json"))
    arms = [("prc_D", "half/half, reasons + confidence, deliberators decide"), ("prc_E", "half/half, reasons + confidence, everyone votes"),
            ("board_D", "half/half, answers only, deliberators decide"), ("board_E", "half/half, answers only, everyone votes"),
            ("verify", "half/half, verify before adopting"), ("read_two", "half/half, each reads only two"), ("eighty_D", "80/20: 8 + 2, 20 + 5, 40 + 10"),
            ("no_peer", "second look without proposals"), ("blind_grid", "blind, answer-only format")]
    B1 = json.load(open(DOCS / "a14_data/compare_batch1.json"))["by_source"]   # A14 batch 1 = exactly these tasks at 50
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, gridspec_kw={"wspace": 0.08})
    rec = {}; lo_all, hi_all = 0, 0
    for j, src in enumerate(("arc1", "arc2")):
        blk = C[src]["all candidates"]; ax = axes[j]; rec[src] = {}; ts = HILLREG[src]
        assert len(ts) == blk["tasks"] == B1[src]["all tasks run at 50"]["tasks"]
        for i, (k, lab) in enumerate(arms):
            y = len(arms) - 1 - i
            f = lambda r, k=k: float(r[ARMKEY[k]]) - float(r["voting"])
            assert abs(point(R25, ts, f) - blk[f"{k}_prem_25"][0]) < 1e-3, (src, k)          # same tasks and arm as the committed 25
            p50 = stat(R50, ts, f, rng=RNG50); assert abs(p50[0] - B1[src]["all tasks run at 50"][f"{k}_prem_50"][0]) < 1e-3, (src, k)
            for size, col, dy, p in (("10", C10, 0.22, blk[f"{k}_prem_10"]), ("25", C25, 0.0, blk[f"{k}_prem_25"]), ("50", C50, -0.22, p50)):
                rec[src][f"{k}_{size}"] = p; lo_all, hi_all = min(lo_all, p[1]), max(hi_all, p[2])
                ax.errorbar([p[0] * 100], [y + dy], xerr=[[p[0] * 100 - p[1] * 100], [p[2] * 100 - p[0] * 100]], fmt=MK[int(size)], color=col, ms=3.8, capsize=1.6, elinewidth=0.9)
        ax.axvline(0, color="#888888", lw=0.8)
        ax.set_title(f"{BENCH[src]}, hill-region tasks (n={blk['tasks']})", fontsize=9); ax.set_xlabel("Premium over voting of the same size (points)")
        ax.grid(axis="x", color="#EEEEEE", lw=0.6); panel_label(ax, "ab"[j], x=-0.04 if j else -0.68)
        for y in range(len(arms) - 1): ax.axhline(y + 0.5, color="#F2F2F2", lw=0.6, zorder=0)
    for ax in axes: ax.set_xlim(lo_all * 100 - 3, hi_all * 100 + 3)
    axes[0].set_yticks(range(len(arms))); axes[0].set_yticklabels([lab for _, lab in arms][::-1], fontsize=7.4)
    fig.legend(handles=[Line2D([], [], marker=MK[10], ls="", color=C10, label="10 agents (half/half = 5 + 5)"),
                        Line2D([], [], marker=MK[25], ls="", color=C25, label="25 agents (13 + 12)"),
                        Line2D([], [], marker=MK[50], ls="", color=C50, label="50 agents (25 + 25)")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.62, -0.1))
    FIGDATA["fig4"] = rec; save(fig, "fig4_structures")


# ================================================================ Figure 5: recognition
def fig5():
    A10 = json.load(open(DOCS / "a10_data/a10_analysis.json")); A9 = json.load(open(DOCS / "a9_data/a9_analysis.json"))
    Z = json.load(open(OUT / "zero_posted_counts.json"))
    groups = [("Luna 6 ARC-AGI-1", A10["a10_curve_arc1_luna6"]["in_between_in_run"], CLUNA), ("Luna 6 ARC-AGI-2", A10["a10_curve_arc2_luna6"]["in_between_in_run"], CLUNA),
              ("DeepSeek ARC-AGI-1", A9["a9_curve_arc1_dsv41_coreweave"]["in_between_in_run"], CDS), ("DeepSeek ARC-AGI-2", A9["a9_curve_arc2_dsv41_coreweave"]["in_between_in_run"], CDS)]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1.45, 1.15], "wspace": 0.3})
    x = np.arange(len(groups)); w = 0.36; rec = []
    for i, (lab, blk, col) in enumerate(groups):
        rv = blk["recovery_5+5_D_given_1to2_of_5"]; vr = blk["vote_rescue_given_1to4_of_10"]; nb = blk["board_right_when_no_posted_proposal_right"]; z = Z[lab]
        assert abs(z["board_right"] / z["pools_none_posted_right"] - nb[0]) < 1e-3
        rec.append({"group": lab, "recovery": rv, "recovery_pools": blk["recovery_pools"], "vote_rescue": vr, "vote_rescue_pools": blk["vote_rescue_pools"],
                    "board_right_none_posted": nb, "counts": z})
        for val, dx, fc, ec in ((rv, -w / 2, col, col), (vr, w / 2, "white", CVOTE)):
            ax.bar(i + dx, val[0] * 100, width=w, color=fc, edgecolor=ec, lw=1.1)
            ax.errorbar(i + dx, val[0] * 100, yerr=[[val[0] * 100 - val[1] * 100], [val[2] * 100 - val[0] * 100]], fmt="none", ecolor="#222222", capsize=2, elinewidth=0.9)
        ax.text(i - w / 2, 2, f"n={blk['recovery_pools']}", ha="center", fontsize=6.5, color="white", rotation=90, va="bottom")
        ax.text(i + w / 2, 2, f"n={blk['vote_rescue_pools']}", ha="center", fontsize=6.5, color="#333333", rotation=90, va="bottom")
        ax2.bar(i, nb[0] * 100, width=0.62, color=col)
        if nb[0] > 0: ax2.errorbar(i, nb[0] * 100, yerr=[[nb[0] * 100 - nb[1] * 100], [nb[2] * 100 - nb[0] * 100]], fmt="none", ecolor="#222222", capsize=2, elinewidth=0.9)
        ax2.text(i, (nb[2] * 100 if nb[0] > 0 else 0) + 1.5, f"{z['board_right']} of {z['pools_none_posted_right']}", ha="center", fontsize=7, va="bottom")
    ticks = [g[0].replace(" ARC", "\nARC") for g in groups]
    ax.set_xticks(x); ax.set_xticklabels(ticks, fontsize=7.5); ax.set_ylim(0, 118); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Group right (%)")
    ax.set_title("A correct minority answer is present", fontsize=9)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="#666666", label="Board, when 1 or 2 of the 5 posted proposals are right"),
                       Rectangle((0, 0), 1, 1, fc="white", ec=CVOTE, label="Voting, when 1 to 4 of the 10 answers are right")], loc="upper center", frameon=False, fontsize=7, ncol=1)
    ax2.set_xticks(x); ax2.set_xticklabels([t.replace("DeepSeek", "DeepSeek") for t in ticks], fontsize=6.6); ax2.set_ylim(0, 50)
    ax2.set_title("None of the 5 posted proposals is right", fontsize=9); ax2.set_ylabel("Board right anyway (%)")
    panel_label(ax, "a", x=-0.12); panel_label(ax2, "b", x=-0.24)
    FIGDATA["fig5"] = rec; save(fig, "fig5_recognition")


# ================================================================ Figure 6: group size
def fig6():
    fig = plt.figure(figsize=(7.2, 6.6))
    gs0 = fig.add_gridspec(2, 1, height_ratios=[1.15, 1], hspace=0.62)
    gs = gs0[0].subgridspec(1, 3, wspace=0.42); gsb = gs0[1].subgridspec(1, 2, width_ratios=[1.75, 1], wspace=0.42)
    CMP_ = json.load(open(DOCS / "a12_data/compare_10_25_full.json")); rec = {}; axes = []; lo_all, hi_all = 0, 0
    for j, src in enumerate(("arc1", "arc2")):
        ax = fig.add_subplot(gs[0, j]); axes.append(ax)
        b10 = curve_block(src, R10, "pure_sampling_10", "5+5_all_prc"); b25 = curve_block(src, R25, "voting", "half_all_prc")
        b50 = curve_block(src, R50, "voting", "half_all_prc", rng=RNG50)
        x = np.arange(len(BANDS)); rec[src] = {"10": b10, "25": b25, "50": b50}
        for blk, col, lab, dx, n in ((b10, C10, "10 agents", -0.12, 10), (b25, C25, "25 agents", 0.0, 25), (b50, C50, "50 agents", 0.12, 50)):
            y, err, lo, hi = ci_err([b["premium"] for b in blk]); lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
            ax.errorbar(x + dx, y, yerr=err, fmt=MK[n] + "-", color=col, ms=4.2, lw=1.3, capsize=1.8, elinewidth=0.8, label=lab)
        ax.axhline(0, color="#888888", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([f"{BAND_SHORT[i]}\nn={b['tasks']}" for i, b in enumerate(b10)], fontsize=7.2)
        a = CMP50[src]["all tasks run at 50"]
        assert abs(a["prc_D_prem_10"][0] - CMP_[src]["all candidates"]["prc_D_prem_10"][0]) < 1e-3
        ax.set_title(f"{BENCH[src]}, all {a['tasks']} tasks:\n{a['prc_D_prem_10'][0]*100:+.1f} → {a['prc_D_prem_25'][0]*100:+.1f} → {a['prc_D_prem_50'][0]*100:+.1f} points", fontsize=8.5)
        ax.set_xlabel("Single-agent solve rate", fontsize=8)
        ax.set_ylabel("Best board minus voting\n(points, same group size)" if j == 0 else "")
        ax.grid(axis="y", color="#EEEEEE", lw=0.6); panel_label(ax, "ab"[j], x=-0.3 if j == 0 else -0.14, y=1.2)
        if j == 0: ax.legend(loc="lower left", frameon=False, fontsize=6.8)
    for ax in axes: fit_ylim(ax, lo_all, hi_all, pad=4)
    ax = fig.add_subplot(gs[0, 2]); rec["hard_tail"] = {}; xt = []
    pos = 0.0
    for src in ("arc1", "arc2"):
        blk = CMP_[src]["hard tail <.05"]
        ts = sorted(t for t in FRESH10 if FRESH_SRC[t] == src); assert len(ts) == blk["tasks"], (src, len(ts))
        vals = {"voting_10": stat(FRESH10, ts, lambda r: float(r["pure_sampling_10"]), rng=RNG_FRESH),
                "prc_D_10": stat(FRESH10, ts, lambda r: float(r["5+5_all_prc"]), rng=RNG_FRESH),
                "voting_25": blk["voting_25"], "prc_D_25": blk["prc_D_25"]}
        acc = FRESH[src]["accuracy (task means)"]["fresh 10-agent pools"]   # agreement with the committed analysis
        assert abs(vals["voting_10"][0] - acc["voting"]) < 1e-3 and abs(vals["prc_D_10"][0] - acc["best_board"]) < 1e-3, src
        vals["voting_50"] = stat(R50, ts, lambda r: float(r["voting"]), rng=RNG50); vals["prc_D_50"] = stat(R50, ts, lambda r: float(r["half_all_prc"]), rng=RNG50)
        h50 = CMP50[src]["hard tail <.05"]; assert h50["tasks"] == len(ts)
        assert abs(vals["voting_50"][0] - h50["voting_50"][0]) < 1e-3 and abs(vals["prc_D_50"][0] - h50["prc_D_50"][0]) < 1e-3, src
        rec["hard_tail"][src] = {"tasks": blk["tasks"], "mean_solo": blk["mean_solo"], **vals, "10-agent source": "fresh pools",
                                 "voting_10_selecting_pools": blk["voting_10"], "prc_D_10_selecting_pools": blk["prc_D_10"]}
        for size, col in (("10", C10), ("25", C25), ("50", C50)):
            for k, fill in (("voting", False), ("prc_D", True)):
                v = vals[f"{k}_{size}"]
                ax.bar(pos, v[0] * 100, width=0.8, color=col if fill else "white", edgecolor=col, lw=1.1)
                ax.errorbar(pos, v[0] * 100, yerr=[[v[0] * 100 - v[1] * 100], [v[2] * 100 - v[0] * 100]], fmt="none", ecolor="#222222", capsize=1.2, elinewidth=0.7)
                pos += 1
            ax.text(pos - 1.5, -2.2, size, ha="center", va="top", fontsize=6.5, color=col)
        xt.append((pos - 3.5, f"{BENCH[src]}\nn={blk['tasks']}")); pos += 0.9
    ax.set_xticks([p for p, _ in xt]); ax.set_xticklabels([l for _, l in xt], fontsize=7); ax.tick_params(axis="x", pad=12)
    ax.set_ylabel("Group accuracy (%)"); ax.set_ylim(0, 40); ax.set_title("Hard tail (solo rate below 5%)\n10 agents: fresh pools", fontsize=8.5)
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="white", ec="#444444", label="voting"), Rectangle((0, 0), 1, 1, fc="#444444", label="best board")],
              loc="upper left", frameon=False, fontsize=7)
    panel_label(ax, "c", x=-0.3, y=1.2)
    # (d) compute: voting with 50 to 100 voters on the 50-agent pools (paired with 50 voters on the same pools), and the
    # board of 50 placed at the number of voters whose tokens it uses
    ax = fig.add_subplot(gsb[0, 0]); rec["compute"] = {}; ks = list(range(50, 101, 5))
    for src, ls_, fc in (("arc1", "-", C50), ("arc2", "--", "white")):
        ts = [t for t in R50 if SRC.get(t) == src]; tm = CMP50[src]["token_matching"]; curve = CMP50[src]["all tasks run at 50"]["voting_curve_50"]
        for k in ks: assert abs(point(R50, ts, lambda r, k=k: float(r[f"voting@{k}"])) - curve[str(k)]) < 1e-3, (src, k)
        vs = [stat(R50, ts, lambda r, k=k: float(r[f"voting@{k}"]) - float(r["voting"]), rng=RNG50) for k in ks]
        bd = stat(R50, ts, lambda r: float(r["half_all_prc"]) - float(r["voting"]), rng=RNG50); xb = 50 * tm["R"]
        mt = CMP50[src]["all tasks run at 50"]["prc_D_prem_matched_50"]
        assert abs(bd[0] - CMP50[src]["all tasks run at 50"]["prc_D_prem_50"][0]) < 1e-3
        ax.fill_between(ks, [v[1] * 100 for v in vs], [v[2] * 100 for v in vs], color=CVOTE, alpha=0.13, lw=0)
        ax.plot(ks, [v[0] * 100 for v in vs], ls_, color=CVOTE, lw=1.5, marker="o", ms=2.6, label=f"more voters, {BENCH[src]}")
        ax.errorbar([xb], [bd[0] * 100], yerr=[[bd[0] * 100 - bd[1] * 100], [bd[2] * 100 - bd[0] * 100]], fmt="D", mfc=fc, mec=C50, ecolor=C50, ms=6, mew=1.3,
                    capsize=2.5, elinewidth=1.1, zorder=4, label=f"board of 50, {BENCH[src]}: tokens of {xb:.0f} voters;\n  lead over {tm['k_star']} voters {mt[0]*100:+.1f} [{mt[1]*100:+.1f}, {mt[2]*100:+.1f}]")
        rec["compute"][src] = {"k": ks, "voting_minus_50_voters": vs, "board_50_minus_50_voters": bd, "token_ratio_R": tm["R"], "matched_k": tm["k_star"], "premium_over_matched": mt}
    ax.axhline(0, color="#888888", lw=0.8); ax.set_xlim(48, 102); ax.set_xticks(ks); ax.set_ylim(-9, 30)
    ax.set_xlabel("Voters per group (independent answers, plurality)", fontsize=8); ax.set_ylabel("Accuracy gain over 50 voters\n(points, same pools, 95% CI)", fontsize=8)
    ax.set_title("Compute: more voters stop helping by 50", fontsize=8.5)
    ax.legend(loc="upper left", frameon=False, fontsize=6.3, ncol=1, borderaxespad=0.1); ax.grid(axis="y", color="#EEEEEE", lw=0.6)
    panel_label(ax, "d", x=-0.17, y=1.03)
    ax = fig.add_subplot(gsb[0, 1]); CG = json.load(open(DOCS / "a12_data/clustering_vs_gain.json"))
    hill = [d for d in CG["tasks"] if .05 <= d["solo"] <= .5]
    for src, mk in (("arc1", "o"), ("arc2", "s")):
        D = [d for d in hill if d["source"] == src]
        ax.scatter([d["top_wrong_share"] * 100 for d in D], [d["gain"] * 100 for d in D], s=12, marker=mk, facecolor="none", edgecolor="#666666", lw=0.7, label=f"{BENCH[src]} task")
    xs = np.array([d["top_wrong_share"] for d in hill]); ys = np.array([d["gain"] for d in hill]); q = np.quantile(xs, [0, 1 / 3, 2 / 3, 1])
    mids, means, los, his = [], [], [], []
    for a, b in zip(q[:-1], q[1:]):
        sel = (xs >= a) & (xs <= b) if b == q[-1] else (xs >= a) & (xs < b)
        v = ys[sel]; bs = np.sort([RNG.choice(v, len(v)).mean() for _ in range(4000)])
        mids.append(xs[sel].mean() * 100); means.append(v.mean() * 100); los.append(bs[100] * 100); his.append(bs[3899] * 100)
    ax.errorbar(mids, means, yerr=[np.subtract(means, los), np.subtract(his, means)], fmt="D-", color=C25, ms=4, lw=1.5, capsize=2, label="mean of each third")
    t = CG["tests"]["hill region, solo .05 to .50"]
    ax.axhline(0, color="#888888", lw=0.8)
    ax.set_xlabel("Top wrong answer's share of\nwrong answers (%, 25 agents)", fontsize=7.5)
    ax.set_ylabel("Premium change, 10 → 25\nagents (points)", fontsize=7.5)
    ax.set_title(f"Clustered errors gain more (post hoc;\n{t['tasks']} tasks, partial ρ +{t['partial_on_solo']:.2f}, p = {t['permutation_p']:.2f})", fontsize=7.8)
    ax.legend(loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.2, borderaxespad=0.1); panel_label(ax, "e", x=-0.36, y=1.03)
    rec["clustering"] = {"test": t, "tertiles": {"mid": mids, "mean": means, "lo": los, "hi": his}}
    FIGDATA["fig6"] = rec; save(fig, "fig6_group_size")


# ================================================================ evolution data
def load_runs(folder, prefix=""):
    out = {}
    for f in sorted(glob.glob(str(DOCS / folder / f"{prefix}*_seed*_generations.jsonl"))):
        name = pathlib.Path(f).name.replace("_generations.jsonl", "").replace(prefix, "")
        cell, seed = name.split("_seed"); out[(cell, seed)] = jl(f)
    return out


def board_share(rec, arm):
    rs = rec["arms"][arm]["rules"]; return sum(r["genome"]["proposers"] != "10" for r in rs) / len(rs)


EV10 = load_runs("a11_data"); EV25 = load_runs("a13_data"); EVPOOL = load_runs("a10_data/evolution", prefix="B_")
EV50 = load_runs("a15_data")
A15 = json.load(open(DOCS / "a15_data/analysis_a15.json"))
assert len(EV50) == 16 and all(len(v) == 8 for v in EV50.values())
for s_, w_ in A15["withholding"].items():   # the late shares recomputed from the committed generation files
    for cell, key in (("hill", "hill_late"), ("noreward", "noreward_late")):
        assert abs(np.mean([board_share(r, "selection") for r in EV50[(cell, s_)] if 4 <= r["generation"] <= 7]) - w_[key]) < 1e-3, (s_, cell)


# ================================================================ Figure 7: evolution toward reward (headline)
def fig7():
    fig, axes = plt.subplots(3, 2, figsize=(7.0, 7.4), sharex=True, sharey=True, gridspec_kw={"hspace": 0.2, "wspace": 0.08})
    rec = {}
    for i, (runs, n, col) in enumerate(((EV10, 10, C10), (EV25, 25, C25), (EV50, 50, C50))):
        for j, cell in enumerate(("hill", "noreward")):
            ax = axes[i, j]; seeds = sorted(s for c, s in runs if c == cell)
            sel = np.array([[board_share(r, "selection") for r in runs[(cell, s)]] for s in seeds])
            ctl = np.array([[board_share(r, "random_parents") for r in runs[(cell, s)]] for s in seeds])
            g = np.arange(sel.shape[1])
            for row in ctl: ax.plot(g, row * 100, color=CCTL, lw=0.6, alpha=0.5)
            for row in sel: ax.plot(g, row * 100, color=col, lw=0.6, alpha=0.45)
            ax.plot(g, ctl.mean(0) * 100, color="#6E6E6E", lw=2.2)
            ax.plot(g, sel.mean(0) * 100, color=col, lw=2.6)
            ax.set_ylim(-4, 104); ax.grid(axis="y", color="#EEEEEE", lw=0.6)
            if i == 0: ax.set_title("HILL: the board pays" if cell == "hill" else "NO-REWARD: it does not pay", fontweight="bold")
            if j == 0: ax.set_ylabel(f"{n} agents per group\ngroups using a board (%)")
            if i == 2: ax.set_xlabel("Generation")
            rec[f"{n}_{cell}"] = {"selection_mean": (sel.mean(0) * 100).round(1).tolist(), "control_mean": (ctl.mean(0) * 100).round(1).tolist(), "seeds": seeds}
            panel_label(ax, "abcdef"[i * 2 + j], x=-0.12 if j == 0 else -0.04)
    fig.legend(handles=[Line2D([], [], color=C10, lw=2.6, label="selection, 10 agents (mean of 8 seeds)"),
                        Line2D([], [], color=C25, lw=2.6, label="selection, 25 agents (mean of 8 seeds)"),
                        Line2D([], [], color=C50, lw=2.6, label="selection, 50 agents (mean of 8 seeds)"),
                        Line2D([], [], color="#6E6E6E", lw=2.2, label="random-parent control (mean)"),
                        Line2D([], [], color="#999999", lw=0.7, label="single seeds")], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=7.5)
    fig.text(0.5, 0.94, "Every generation-0 group is a pure voter; boards can arise only by mutation", ha="center", fontsize=8.5, style="italic")
    FIGDATA["fig7"] = rec; save(fig, "fig7_evolution_adoption")


# ================================================================ Figure 8: registered endpoints, paired by seed
def fig8():
    a10 = json.load(open(DOCS / "a13_data/analysis_a11_8seeds_for_comparison.json")); a25 = json.load(open(DOCS / "a13_data/analysis_a13.json"))
    seeds = sorted(a25["D"]); assert sorted(A15["D"]) == seeds
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.62})
    specs = [("D", "Adoption contrast D", "selection minus control board share,\nHILL minus NO-REWARD (points)", 16, "registered threshold"),
             ("C", "Accuracy contrast C", "selection minus control accuracy,\nHILL minus NO-REWARD (points)", 3.5, "registered threshold"),
             ("W", "Boards kept on NO-REWARD", "selection board share,\ngenerations 4 to 7 (%)", 50, "withholding line")]
    rec = {}
    for ax, (k, title, ylab, thr, tlab) in zip(axes, specs):
        vals = [[100 * (a["withholding"][s]["noreward_late"] if k == "W" else a[k][s]) for s in seeds] for a in (a10, a25, A15)]
        for row in zip(*vals): ax.plot([0, 1, 2], row, color="#B4B4B4", lw=0.7)
        for x, v, n, col in zip((0, 1, 2), vals, (10, 25, 50), (C10, C25, C50)):
            ax.scatter(np.full(len(v), x), v, color=col, marker=MK[n], s=20, zorder=3)
            ax.plot([x - 0.24, x + 0.24], [np.mean(v)] * 2, color=col, lw=2.4)
        ax.axhline(thr, color="#444444", lw=0.8, ls="--"); ax.axhline(0, color="#CCCCCC", lw=0.6)
        ax.text(2.4, thr, f"{tlab} {thr:g}", fontsize=6.1, va="bottom", ha="right", color="#444444")
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["10", "25", "50"]); ax.set_xlim(-0.4, 2.4); ax.set_xlabel("agents per group", fontsize=7.5)
        ax.set_title(title, fontsize=8.5); ax.set_ylabel(ylab, fontsize=7.3)
        rec[k] = {"seeds": seeds, "10": vals[0], "25": vals[1], "50": vals[2], "mean10": float(np.mean(vals[0])), "mean25": float(np.mean(vals[1])), "mean50": float(np.mean(vals[2]))}
    assert abs(rec["D"]["mean50"] / 100 - A15["D_summary"]["mean"]) < 1e-3 and abs(rec["C"]["mean50"] / 100 - A15["C_summary"]["mean"]) < 1e-3
    axes[2].set_xlabel(f"agents per group\nwithheld in {a10['withholding_count']}, {a25['withholding_count']} and {A15['withholding_count']} of 8 seeds", fontsize=7)
    for ax, l in zip(axes, "abc"): panel_label(ax, l, x=-0.55)
    FIGDATA["fig8"] = rec; save(fig, "fig8_endpoints_paired")


# ================================================================ Figure 9: what evolved, against the payoff of each gene
GENE_SPECS = [  # gene, label, measured-best allele, curve contrast (best arm, alternative arm) as keys at 10 and 25 agents
    ("read_scope", "Every deliberator reads all\n(all against two)", "all", ("5+5_all", "5+5_two"), ("half_all", "half_two")),
    ("post_content", "Posts reasons and confidence\n(against answers only)", "proposal_rationale_confidence", ("5+5_all_prc", "5+5_all"), ("half_all_prc", "half_all")),
    ("final_vote", "Deliberators decide\n(against everyone votes)", "deliberators", ("5+5_all_prc", "5+5_all_prc|everyone"), ("half_all_prc", "half_all_prc|everyone")),
    ("adopt_policy", "Free adoption\n(against verify first)", "free", ("5+5_all", "5+5_all_verify"), ("half_all", "half_all_verify")),
    ("proposers", "Half propose\n(against 80 percent propose)", "5", ("5+5_all", "8+2_all"), ("half_all", "eighty_all")),
]


def fig9():
    hill_region = [t for t in R10 if SRC.get(t) == "arc1" and .05 <= ATLAS[t] <= .5]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 4.3), sharey=True, gridspec_kw={"wspace": 0.08}); rec = {}
    ys = np.arange(len(GENE_SPECS))[::-1]
    y0 = len(GENE_SPECS) + 0.4   # top row: using a board at all (the institution itself)
    # 10 and 25 draw from the shared stream in their original order; 50 from its own stream (docstring)
    for rows, (a, b), runs, col, dy, n, rng in ((R10, ("5+5_all_prc", "pure_sampling_10"), EV10, C10, 0.2, 10, RNG), (R25, ("half_all_prc", "voting"), EV25, C25, 0.0, 25, RNG),
                                                (R50, ("half_all_prc", "voting"), EV50, C50, -0.2, 50, RNG50)):
        v = stat(rows, hill_region, lambda r, a=a, b=b: float(r[a]) - float(r[b]), rng=None if rng is RNG else rng); rec[f"payoff_board_{n}"] = v
        ax.errorbar([v[0] * 100], [y0 + dy], xerr=[[v[0] * 100 - v[1] * 100], [v[2] * 100 - v[0] * 100]], fmt=MK[n], color=col, ms=4, capsize=1.8, elinewidth=1)
        d = np.array([np.mean([board_share(r, "selection") - board_share(r, "random_parents") for r in runs[("hill", s)] if 5 <= r["generation"] <= 7])
                      for s in sorted(s for c, s in runs if c == "hill")])
        bs = np.sort([rng.choice(d, len(d)).mean() for _ in range(4000)]); m, lo, hi = d.mean() * 100, bs[100] * 100, bs[3899] * 100
        rec[f"selection_minus_control_board_{n}"] = {"mean": m, "lo": lo, "hi": hi, "seeds": len(d)}
        ax2.errorbar([m], [y0 + dy], xerr=[[m - lo], [hi - m]], fmt=MK[n], color=col, ms=4, capsize=1.8, elinewidth=1)
    for a_ in (ax, ax2): a_.axhline(len(GENE_SPECS) - 0.3, color="#BBBBBB", lw=0.8, ls="-")
    for (g, lab, best, k10, k25), y in zip(GENE_SPECS, ys):
        for rows, (a, b), col, dy, n, rng in ((R10, k10, C10, 0.2, 10, None), (R25, k25, C25, 0.0, 25, None), (R50, k25, C50, -0.2, 50, RNG50)):
            v = stat(rows, hill_region, lambda r, a=a, b=b: float(r[a]) - float(r[b]), rng=rng); rec[f"payoff_{g}_{n}"] = v
            ax.errorbar([v[0] * 100], [y + dy], xerr=[[v[0] * 100 - v[1] * 100], [v[2] * 100 - v[0] * 100]], fmt=MK[n], color=col, ms=4, capsize=1.8, elinewidth=1)
        for runs, col, dy, n, rng in ((EV10, C10, 0.2, 10, RNG), (EV25, C25, 0.0, 25, RNG), (EV50, C50, -0.2, 50, RNG50)):
            diffs = []
            for s in sorted(s for c, s in runs if c == "hill"):
                def share(arm):
                    rs = [r for rec_ in runs[("hill", s)] if 5 <= rec_["generation"] <= 7 for r in rec_["arms"][arm]["rules"] if r["genome"]["proposers"] != "10"]
                    return (sum(r["genome"][g] == best for r in rs) / len(rs)) if rs else None
                a_, b_ = share("selection"), share("random_parents")
                if a_ is not None and b_ is not None: diffs.append(a_ - b_)
            d = np.array(diffs); bs = np.sort([rng.choice(d, len(d)).mean() for _ in range(4000)])
            m, lo, hi = d.mean() * 100, bs[100] * 100, bs[3899] * 100; rec[f"selection_minus_control_{g}_{n}"] = {"mean": m, "lo": lo, "hi": hi, "seeds": len(d)}
            ax2.errorbar([m], [y + dy], xerr=[[m - lo], [hi - m]], fmt=MK[n], color=col, ms=4, capsize=1.8, elinewidth=1)
    for a_ in (ax, ax2): a_.axvline(0, color="#888888", lw=0.8); a_.grid(axis="x", color="#EEEEEE", lw=0.6)
    ax.set_yticks(list(ys) + [y0]); ax.set_yticklabels([g[1] for g in GENE_SPECS] + ["Uses a board at all\n(against pure voting)"], fontsize=7.4)
    ax.set_xlabel("Payoff of the allele on the reward curve\n(accuracy points, ARC-AGI-1 hill-region tasks)", fontsize=8)
    ax2.set_xlabel("Selection minus control, share of groups\n(points; per seed, 95% CI over 8 seeds)", fontsize=8)
    ax.set_title("What the allele is worth", fontsize=9); ax2.set_title("What selection did (HILL, generations 5 to 7)", fontsize=9)
    ax2.legend(handles=[Line2D([], [], marker=MK[n], ls="", color=c, label=f"{n} agents") for n, c in ((10, C10), (25, C25), (50, C50))], loc="lower right", frameon=False, fontsize=7.5)
    panel_label(ax, "a", x=-0.72); panel_label(ax2, "b", x=-0.03)
    FIGDATA["fig9"] = rec; save(fig, "fig9_what_evolved")


# ================================================================ Figure 10: the scoring pitfall and its fix
def fig10():
    conds = [("10 agents\npooled ranking\n(A10, 2 seeds)", EVPOOL, "s"), ("10 agents\nsame-gen.\nranking (A11)", EV10, "o"),
             ("25 agents\nsame-gen.\nranking (A13)", EV25, "o"), ("50 agents\nsame-gen.\nranking (A15)", EV50, "o")]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.7, 1.1], "wspace": 0.35})
    rec = {}
    for i, (lab, runs, mk) in enumerate(conds):
        for cell, dx, colr in (("hill", -0.17, CHILL), ("noreward", 0.17, CNOR)):
            vals = [board_share(runs[(c, s)][-1], "selection") * 100 for (c, s) in runs if c == cell]
            ax.scatter(i + dx + np.linspace(-0.06, 0.06, len(vals)), vals, s=26, marker=mk, facecolor=colr, edgecolor="white", lw=0.5, zorder=3)
            ax.plot([i + dx - 0.1, i + dx + 0.1], [np.mean(vals)] * 2, color="#222222", lw=1.6)
            rec[f"{i}_{cell}"] = vals
    ax.set_xticks(range(len(conds))); ax.set_xticklabels([c[0] for c in conds], fontsize=6.8); ax.set_ylim(-4, 104)
    ax.set_ylabel("Groups using a board in the final\ngeneration (selection arm, %)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CHILL, label="HILL"), Line2D([], [], marker="o", ls="", color=CNOR, label="NO-REWARD"),
                       Line2D([], [], color="#222222", lw=1.6, label="mean")], loc="lower left", frameon=False, fontsize=7.5)
    panel_label(ax, "a", x=-0.16)
    for k, (runs, n) in enumerate(((EV10, 10), (EV25, 25), (EV50, 50))):
        for cell, dx, colr in (("hill", -0.15, CHILL), ("noreward", 0.15, CNOR)):
            diffs = []
            for (c, s), recs in runs.items():
                if c != cell: continue
                d = []
                for r in recs:
                    rules = r["arms"]["selection"]["rules"] + r["arms"]["random_parents"]["rules"]
                    v = [x_["gen_accuracy"] for x_ in rules if x_["genome"]["proposers"] == "10"]; b = [x_["gen_accuracy"] for x_ in rules if x_["genome"]["proposers"] != "10"]
                    if v and b: d.append(np.mean(b) - np.mean(v))
                if d: diffs.append(np.mean(d) * 100)
            ax2.scatter(k + dx + np.linspace(-0.05, 0.05, len(diffs)), diffs, s=22, color=colr, zorder=3)
            ax2.plot([k + dx - 0.09, k + dx + 0.09], [np.mean(diffs)] * 2, color="#222222", lw=1.6)
            rec[f"samegen_{n}_{cell}"] = diffs
    ax2.axhline(0, color="#888888", lw=0.8); ax2.set_xticks([0, 1, 2]); ax2.set_xticklabels(["10", "25", "50"]); ax2.set_xlabel("agents per group", fontsize=7.5)
    allv = [v for k_, v_ in rec.items() if k_.startswith("samegen") for v in v_]
    ax2.set_ylabel("Board minus voting on the same tasks,\nsame generation (points, per seed)"); ax2.set_ylim(min(-20, min(allv) - 3), max(42, max(allv) + 3))
    panel_label(ax2, "b", x=-0.32)
    FIGDATA["fig10"] = rec; save(fig, "fig10_ranking_pitfall")


# ================================================================ Figure 11: three zones (discussion)
def fig11():
    bands = [("<5%", 0.0, 0.05), ("5–15%", 0.05, 0.15), ("15–30%", 0.15, 0.3), ("30–50%", 0.3, 0.5), ("≥50%", 0.5, 1.01)]
    fig, ax = plt.subplots(figsize=(7.0, 3.2)); rec = {}; lo_all, hi_all = 0, 0
    x = np.arange(len(bands))
    for rows, vk, bk, col, lab, dx, rng in ((R10, "pure_sampling_10", "5+5_all_prc", C10, "10 agents", -0.1, None), (R25, "voting", "half_all_prc", C25, "25 agents", 0.0, None),
                                            (R50, "voting", "half_all_prc", C50, "50 agents", 0.1, RNG50)):
        pts = []
        for bl, lo, hi in bands:
            ts = [t for t in rows if SRC.get(t) == "arc1" and lo <= ATLAS[t] < hi]
            pts.append((len(ts), stat(rows, ts, lambda r: float(r[bk]) - float(r[vk]), rng=rng)))
        replaced = None
        if rows is R10:   # hardest band at 10 agents: the fresh pools (the curve pools also classified these tasks)
            c = FRESH["arc1"]["contrasts, fresh 10-agent pools against A12 25-agent pools"]["best board 10 minus voting 10"]
            assert c["tasks"] == pts[0][0]; replaced = pts[0][1]; pts[0] = (pts[0][0], (c["est"], c["ci95"][0], c["ci95"][1]))
        y, err, lo, hi = ci_err([p[1] for p in pts]); lo_all, hi_all = min(lo_all, lo), max(hi_all, hi)
        n_ = int(lab.split()[0])
        ax.errorbar(x + dx, y, yerr=err, fmt=MK[n_] + "-", color=col, ms=4.6, lw=1.5, capsize=2, elinewidth=0.9, label=lab, zorder=3)
        if replaced is not None:
            ax.plot(x[0] + dx, y[0], "o", ms=4.6, mfc="white", mec=col, mew=1.4, zorder=4)
        rec[lab] = [{"band": b[0], "tasks": p[0], "premium": p[1]} for b, p in zip(bands, pts)]
        if replaced is not None:
            rec[lab][0].update({"source": "fresh pools (open marker)", "premium_curve_pools_replaced": replaced})
    top = hi_all + 14
    ax.axvspan(-0.5, 0.5, color="#EDEDED", zorder=0); ax.axvspan(0.5, 3.5, color="#F7E6F0", zorder=0); ax.axvspan(3.5, 4.5, color="#EAF4FB", zorder=0)
    ax.axhline(0, color="#888888", lw=0.8); ax.set_ylim(lo_all - 4, top)
    ax.set_xticks(x); ax.set_xticklabels([f"{b[0]}\nn={rec['10 agents'][i]['tasks']}" for i, b in enumerate(bands)])
    ax.set_xlabel("Single-agent solve rate (GPT-6 Luna, ARC-AGI-1 tasks)"); ax.set_ylabel("Best board minus voting\n(points, 95% CI)")
    ax.text(0, top - 2, "beyond the frame", ha="center", fontsize=7.5, va="top", color="#444444")
    ax.text(2, top - 2, "demand for an institution within the frame", ha="center", fontsize=7.5, va="top", color="#8A3D6B")
    ax.text(4, top - 2, "no demand:\nvoting suffices", ha="center", fontsize=7.5, va="top", color="#2B6E99")
    ax.legend(loc="center right", frameon=False, bbox_to_anchor=(1.0, 0.45))
    FIGDATA["fig11"] = rec; save(fig, "fig11_three_zones")


# ================================================================ S1: DeepSeek provider routing
def figS1():
    RM = json.load(open(DOCS / "a8_data/a8_reward_map.json"))["dsv41"]["tasks"]
    hill = json.load(open(ROOT / "scripts/a8/split_a8_hill.json"))["evolution_pool"]
    pinned = defaultdict(list)
    for r in jl(DOCS / "a8_data/stage1_dsv41_coreweave_rows.jsonl"): pinned[r["problem_id"]].append(r)
    default = {"Solo": {t: [RM[t]["p_blind"]] for t in hill}, "Voting among 10": {t: [RM[t]["vote10"]] for t in hill},
               "5 + 5 board": {t: [RM[t]["vote10"] + RM[t]["prem_5+5_grid|D"]] for t in hill}}
    pin = {"Solo": {t: [r["solo_rate_proposer_format"] for r in pinned[t]] for t in hill}, "Voting among 10": {t: [float(r["pure_sampling_10"]) for r in pinned[t]] for t in hill},
           "5 + 5 board": {t: [float(r["5+5_all"]) for r in pinned[t]] for t in hill}}
    fig, ax = plt.subplots(figsize=(5.4, 2.9)); rec = {}
    for i, k in enumerate(default):
        for d, dx, fc, lab in ((default, -0.19, "white", "default routing across providers (20 pools per task)"), (pin, 0.19, CDS, "one provider pinned (4 pools per task)")):
            v = boot(d[k]); rec[f"{k}|{lab}"] = v
            ax.bar(i + dx, v[0] * 100, width=0.36, color=fc, edgecolor=CDS, lw=1.2, label=lab if i == 0 else None)
            ax.errorbar(i + dx, v[0] * 100, yerr=[[v[0] * 100 - v[1] * 100], [v[2] * 100 - v[0] * 100]], fmt="none", ecolor="#222222", capsize=2, elinewidth=0.9)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(default)); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("Accuracy (%)")
    ax.set_title("DeepSeek V4.1 Flash, the 10 tasks where default routing showed a large board gain", fontsize=8)
    ax.legend(loc="upper left", frameon=False, fontsize=7)
    FIGDATA["figS1"] = rec; save(fig, "figS1_provider_routing")


# ================================================================ S2: accuracy gap by generation
def figS2():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True, gridspec_kw={"wspace": 0.08}); rec = {}
    for ax, (runs, n) in zip(axes, ((EV10, 10), (EV25, 25), (EV50, 50))):
        for cell, c2, lab in (("hill", CHILL, "HILL"), ("noreward", CNOR, "NO-REWARD")):
            seeds = sorted(s for c, s in runs if c == cell)
            gap = np.array([[r["arms"]["selection"]["mean_accuracy"] - r["arms"]["random_parents"]["mean_accuracy"] for r in runs[(cell, s)]] for s in seeds]) * 100
            for row in gap: ax.plot(range(len(row)), row, color=c2, lw=0.5, alpha=0.45)
            ax.plot(range(gap.shape[1]), gap.mean(0), color=c2, lw=2.4, label=f"{lab} (mean of 8 seeds)"); rec[f"{n}_{cell}"] = gap.mean(0).round(1).tolist()
        ax.axhline(0, color="#888888", lw=0.8); ax.set_title(f"{n} agents per group"); ax.set_xlabel("Generation")
        ax.grid(axis="y", color="#EEEEEE", lw=0.6)
    axes[0].set_ylabel("Selection minus control\naccuracy (points)"); axes[0].legend(loc="upper left", frameon=False, fontsize=7.5)
    FIGDATA["figS2"] = rec; save(fig, "figS2_accuracy_gap")


# ================================================================ Figure 12: what selection sees (limit of evidence, path dependence)
def _edge(rec, arms=("selection", "random_parents")):
    rules = [x for a in arms for x in rec["arms"][a]["rules"]]
    b = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] != "10"]; v = [x["gen_accuracy"] for x in rules if x["genome"]["proposers"] == "10"]
    return (float(np.mean(b)) - float(np.mean(v))) if b and v else None


def _spearman(x, y):
    rx = np.argsort(np.argsort(x, kind="stable"), kind="stable").astype(float); ry = np.argsort(np.argsort(y, kind="stable"), kind="stable").astype(float)
    def avg(v, r):   # average ranks over ties
        for val in set(v):
            idx = [i for i, u in enumerate(v) if u == val]
            if len(idx) > 1: r[idx] = np.mean(r[idx])
        return r
    rx, ry = avg(list(x), rx), avg(list(y), ry); return float(np.corrcoef(rx, ry)[0, 1])


def fig12():
    SIZE_RUNS = ((10, EV10, C10), (25, EV25, C25), (50, EV50, C50))
    PH = json.load(open(DOCS / "a15_data/posthoc_evidence_vs_adoption_24runs.json"))
    EX = json.load(open(DOCS / "a15_data/exploratory_evidence_by_generation_24runs.json"))
    fig = plt.figure(figsize=(7.2, 6.4)); gs0 = fig.add_gridspec(2, 1, height_ratios=[1, 1.15], hspace=0.5); rec = {}
    gs = gs0[0].subgridspec(1, 3, wspace=0.3); gsb = gs0[1].subgridspec(1, 3, wspace=0.62)
    # (a) NO-REWARD: the selection arm's board share, every seed, three sizes
    wc = {10: json.load(open(DOCS / "a13_data/analysis_a11_8seeds_for_comparison.json"))["withholding_count"],
          25: json.load(open(DOCS / "a13_data/analysis_a13.json"))["withholding_count"], 50: A15["withholding_count"]}
    for j, (n, runs, col) in enumerate(SIZE_RUNS):
        ax = fig.add_subplot(gs[0, j]); seeds = sorted(s for c, s in runs if c == "noreward")
        sel = np.array([[board_share(r, "selection") for r in runs[("noreward", s)]] for s in seeds]) * 100
        ctl = np.array([[board_share(r, "random_parents") for r in runs[("noreward", s)]] for s in seeds]) * 100
        g = np.arange(sel.shape[1])
        ax.plot(g, ctl.mean(0), color="#6E6E6E", lw=1.6, ls="--")
        took = []
        for s, row in zip(seeds, sel):
            takeover = n == 50 and not A15["withholding"][s]["withholds"]
            ax.plot(g, row, color=col, lw=1.5 if takeover else 0.6, alpha=0.95 if takeover else 0.45, ls="-" if not takeover else (0, (4, 1.5)))
            if takeover: took.append(s)
        if took: ax.text(0.1, 80, "dashed: seeds\n" + ", ".join(took) + "\n(boards took over)", fontsize=6.2, color=col, va="center")
        ax.plot(g, sel.mean(0), color=col, lw=2.4)
        ax.set_ylim(-4, 104); ax.set_xlim(-0.3, 7.3); ax.set_xticks(range(0, 8, 2)); ax.grid(axis="y", color="#EEEEEE", lw=0.6)
        ax.set_title(f"{n} agents: withheld in {wc[n]} of 8", fontsize=8.5); ax.set_xlabel("Generation", fontsize=7.5)
        if j == 0: ax.set_ylabel("NO-REWARD: selection-arm\ngroups using a board (%)", fontsize=7.8)
        else: ax.tick_params(axis="y", labelleft=False)
        rec[f"noreward_selection_{n}"] = {"seeds": seeds, "per_seed": sel.round(1).tolist(), "control_mean": ctl.mean(0).round(1).tolist()}
        panel_label(ax, "a" if j == 0 else "", x=-0.34)
    # (b) generation to generation: boards beating voters within the selection arm, then the share's change
    T = []
    for n, runs, _ in SIZE_RUNS:
        for s in sorted(s for c, s in runs if c == "noreward"):
            gs_ = runs[("noreward", s)]
            for t in range(len(gs_) - 1):
                e = _edge(gs_[t], ("selection",))
                if e is not None: T.append((n, e, board_share(gs_[t + 1], "selection") - board_share(gs_[t], "selection")))
    rho = _spearman([u[1] for u in T], [u[2] for u in T])
    assert len(T) == EX["transitions"] and abs(rho - EX["rho"]) < 1e-3, (len(T), rho)
    ax = fig.add_subplot(gsb[0, 0])
    for n, _, col in SIZE_RUNS:
        u = [x for x in T if x[0] == n]
        ax.scatter([x[1] * 100 for x in u], [x[2] * 100 for x in u], s=13, marker=MK[n], facecolor="none", edgecolor=col, lw=0.8, label=f"{n} agents")
    ax.axhline(0, color="#888888", lw=0.7); ax.axvline(0, color="#888888", lw=0.7)
    ax.set_xlabel("Boards minus voters in the selection\narm, this generation (points)", fontsize=7.5)
    ax.set_ylabel("Change in board share,\nnext generation (points)", fontsize=7.5)
    ax.set_title("Selection follows each\ngeneration's evidence", fontsize=8)
    ax.text(0.98, 0.03, f"exploratory; {len(T)} steps\nρ = +{rho:.2f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.4, color="#333333")
    ax.legend(loc="upper left", frameon=False, fontsize=6.2, handletextpad=0.1, borderaxespad=0.1)
    rec["transitions"] = {"n": len(T), "rho": rho, "points": [list(x) for x in T], "note": "exploratory; partly true by construction (selection ranks on these scores)"}
    panel_label(ax, "b", x=-0.42, y=1.03)
    # (c) post hoc: early evidence (generations 1 to 3) does not predict the late share (4 to 7)
    ax = fig.add_subplot(gsb[0, 1]); pts = []
    ph = {(r["size"], str(r["seed"])): r for r in PH["runs"]}
    for n, runs, col in SIZE_RUNS:
        for s in sorted(s for c, s in runs if c == "noreward"):
            gs_ = runs[("noreward", s)]
            early = [e for e in (_edge(r) for r in gs_ if 1 <= r["generation"] <= 3) if e is not None]
            L = float(np.mean([board_share(r, "selection") for r in gs_ if 4 <= r["generation"] <= 7]))
            c_ = ph[(n, s)]; assert abs(L - c_["L"]) < 2e-3 and (c_["E_early"] is None if not early else abs(np.mean(early) - c_["E_early"]) < 1e-3), (n, s)
            if early: pts.append((n, float(np.mean(early)), L))
    for n, _, col in SIZE_RUNS:
        u = [x for x in pts if x[0] == n]
        ax.scatter([x[1] * 100 for x in u], [x[2] * 100 for x in u], s=22, marker=MK[n], color=col, label=f"{n} agents")
    tE = PH["tests"]["E_early"]
    ax.axvline(0, ymax=108 / 128, color="#888888", lw=0.7); ax.set_ylim(-4, 124); ax.set_yticks(range(0, 101, 20)); ax.set_xlim(-14, 12)
    ax.set_xlabel("Early evidence for boards,\ngenerations 1 to 3 (points)", fontsize=7.5); ax.set_ylabel("Late board share on NO-REWARD,\ngenerations 4 to 7 (%)", fontsize=7.5)
    ax.set_title("Early evidence does not\npredict a takeover", fontsize=8)
    ax.text(0.5, 0.985, f"post hoc; {tE['n']} runs, ρ = +{tE['pooled']['rho']:.2f}, p = {tE['pooled']['p']:.2f}", transform=ax.transAxes, ha="center", va="top", fontsize=6.4, color="#333333")
    rec["early_vs_late"] = {"runs": [list(x) for x in pts], "test": tE}
    panel_label(ax, "c", x=-0.42, y=1.03)
    # (d) how noisy the evidence is: each generation's board-minus-voting difference, by size and cell (descriptive)
    ax = fig.add_subplot(gsb[0, 2]); rec["evidence_spread"] = {}
    for i, (n, runs, col) in enumerate(SIZE_RUNS):
        for cell, dx, cc in (("hill", -0.17, CHILL), ("noreward", 0.17, CNOR)):
            E = np.array([e for (c, s), gs_ in runs.items() if c == cell for e in (_edge(r) for r in gs_) if e is not None]) * 100
            xs = i + dx + (np.arange(len(E)) % 7 - 3) * 0.018
            ax.scatter(xs, E, s=4, color=cc, alpha=0.55, lw=0)
            ax.errorbar([i + dx], [E.mean()], yerr=[[E.std(ddof=1)], [E.std(ddof=1)]], fmt="_", color="#222222", ms=9, capsize=2.5, elinewidth=1.1, zorder=4)
            rec["evidence_spread"][f"{n}_{cell}"] = {"n": int(len(E)), "mean": float(E.mean()), "sd": float(E.std(ddof=1))}
    ax.axhline(0, color="#888888", lw=0.7); ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["10", "25", "50"]); ax.set_xlabel("agents per group\n(descriptive; mean ± SD)", fontsize=7.5)
    ax.set_ylabel("Boards minus voters, one\ngeneration (points)", fontsize=7.5)
    ax.set_title("The evidence is equally\nnoisy at every size", fontsize=8)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=CHILL, label="HILL"), Line2D([], [], marker="o", ls="", color=CNOR, label="NO-REWARD")],
              loc="upper left", frameon=False, fontsize=6.4, handletextpad=0.1, borderaxespad=0.1)
    panel_label(ax, "d", x=-0.42, y=1.03)
    FIGDATA["fig12"] = rec; save(fig, "fig12_limit_of_evidence")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7, fig8, fig9, fig10, fig11, fig12, figS1, figS2):
        f(); print("made", f.__name__)
    (OUT / "figure_data.json").write_text(json.dumps(FIGDATA, indent=1, default=float))
