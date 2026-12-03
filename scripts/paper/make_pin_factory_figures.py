"""Figures 13 to 18, the artificial pin factory (A18 to A28), from committed data only. Same style and palette as
scripts/paper/make_figures.py (Okabe-Ito; the two palettes used here were run through the data-viz validator: they pass
the color-blind separation checks, and their light-surface contrast is relieved by direct labels and distinct markers).
Every plotted number goes to docs/paper/figures/pin_factory_figure_data.json (the table view).
  13  refutation's value as a function of consensus (A22's analysis: A18 refuters, A19 tool coders, A22 advocate)
  14  the devil's advocate's break-even (A22, A23 bank, A23 live, A24 live)
  15  evolution tracks the break-even (A23's bank replay, with A23's live populations)
  16  evolution adopts the devil's advocate where consensus is often wrong (A24, registered)
  17  evolution adopts the devil's advocate on natural boards where Luna's errors herd (A27, registered)
  18  from pure voters, evolution assembles the three roles in order where they pay (A28, registered); its three
      institution colors (voting, board, advocate board) were run through the same validator
Usage: make_pin_factory_figures.py [13 14 15 16 17 18]   (no arguments: all; with arguments, only those figures are redrawn
and their entries are merged into the existing pin_factory_figure_data.json)"""
from __future__ import annotations

import json
import pathlib
import random
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT = DOCS / "paper" / "figures"
DATA: dict = {}

CREF, CTOOL, CADV = "#E69F00", "#56B4E9", "#009E73"   # A18 refuters orange, A19 tool coders sky blue, A22 advocate green
CHI, CLO, CCTL, CNULL = "#CC79A7", "#56B4E9", "#9A9A9A", "#BBBBBB"   # often-wrong env (pays), never/rarely wrong, control
plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "figure.dpi": 100, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=200); fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None}); plt.close(fig)


def panel_label(ax, s, x=-0.14, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")


def load(p):
    return json.loads((DOCS / p).read_text())


def jl(p):
    return [json.loads(l) for l in open(DOCS / p) if l.strip()]


def seed_boot(xs, B=10000, seed=20261004):
    rng = random.Random(seed)
    bs = sorted(st.mean(rng.choice(xs) for _ in xs) for _ in range(B))
    return [st.mean(xs), bs[int(0.025 * B)], bs[int(0.975 * B)]]


def live_payoff(evals_files):
    """Advocate minus plain board on the same board in the same generation, by whether the leader is wrong."""
    pair: dict = {}
    for f in evals_files:
        for r in jl(f):
            pair.setdefault((f, r["env"], r["seed"], r["gen"], r["version"], r["problem_id"], r["k"], r["board"]), {})[r["genotype"]] = r
    d = {True: [], False: []}
    for x in pair.values():
        if 0 in x and 1 in x:
            d[x[0]["lead_wrong"]].append(x[1]["correct"] - x[0]["correct"])
    return {"gain_if_wrong": st.mean(d[True]), "cost_if_right": -st.mean(d[False]),
            "pairs_wrong": len(d[True]), "pairs_right": len(d[False])}


# ------------------------------------------------------------------------------------------------------ figure 13
def fig13():
    bc = load("a22_data/analysis.json")["planted"]["arc1"]["by_consensus"]
    bands = ["1-2 of 5", "3 of 5", "4 of 5", "5 of 5"]
    series = [("S0-G0", "Refuters, by eye (A18)", CREF, "^", -0.2), ("S1-G0", "Coders with the tool (A19)", CTOOL, "s", 0.0),
              ("DA-G0", "Devil's advocate (A22)", CADV, "o", 0.2)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    rec = {}
    for ax, right, lab, title in ((axes[0], True, "a", "The leading answer is right"), (axes[1], False, "b", "The leading answer is wrong")):
        ax.axhline(0, color="#777777", lw=0.8)
        for key, name, c, mk, off in series:
            pts = [bc[f"leader {'right' if right else 'wrong'}, {b}"][key] for b in bands]
            xs = [i + off for i in range(len(bands))]
            ax.errorbar(xs, [100 * p[0] for p in pts], yerr=[[100 * (p[0] - p[1]) for p in pts], [100 * (p[2] - p[0]) for p in pts]],
                        fmt=mk, color=c, ms=5, lw=1.0, capsize=0, markeredgecolor="white", markeredgewidth=0.6, label=name)
            rec[f"{'right' if right else 'wrong'}/{key}"] = {b: [round(100 * v, 1) for v in p] for b, p in zip(bands, pts)}
        ax.set_xticks(range(len(bands))); ax.set_xticklabels(bands)
        ax.set_xlabel("Posted answers that give the leading answer"); ax.set_title(title, loc="left")
        panel_label(ax, lab)
    axes[0].set_ylabel("Board accuracy minus the plain board\n(percentage points)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), frameon=False, handletextpad=0.3)
    DATA["fig13"] = rec; save(fig, "fig13_refutation_by_consensus")


# ------------------------------------------------------------------------------------------------------ figure 14
def fig14():
    a22 = load("a22_data/analysis.json")
    be = a22["planted"]["arc1"]["break_even"]
    bank = load("a23_data/analysis.json")["part1_bank_replay"]["bank_payoff"]
    a23live = live_payoff(["a23_data/evolve_evals.jsonl", "a23_data/evolve_ext_evals.jsonl"])
    a24 = load("a24_data/analysis.json")["live_payoff"]
    meas = [("A22, single draw per board", be["gain_DA-G0_if_wrong"][0], be["cost_G0-DA_if_right"][0], CADV, "-", 1.6),
            ("A23 outcome bank, three draws", bank["gain_if_wrong"], bank["cost_if_right"], "#555555", "--", 1.0),
            ("A23 live evolution, 16 seeds", a23live["gain_if_wrong"], a23live["cost_if_right"], "#555555", ":", 1.0),
            ("A24 live evolution, 24 seeds", a24["gain_if_wrong"], a24["cost_if_right"], "#555555", "-.", 1.0)]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    ax.axhline(0, color="#777777", lw=0.8)
    rec = {}
    for name, g, c, col, ls, lw in meas:
        ps = [i / 100 for i in range(101)]
        ax.plot(ps, [100 * (p * g - (1 - p) * c) for p in ps], color=col, ls=ls, lw=lw, label=name)
        pstar = c / (c + g)
        ax.plot([pstar], [0], "o", color=col, ms=5, markeredgecolor="white", markeredgewidth=0.6, zorder=5)
        rec[name] = {"gain_points": round(100 * g, 2), "cost_points": round(100 * c, 2), "break_even": round(pstar, 3)}
    lo, hi = be["p_star"][1], be["p_star"][2]
    ax.plot([lo, hi], [-11.5, -11.5], color=CADV, lw=3, solid_capstyle="butt")
    ax.text(hi + 0.01, -11.5, f"A22 break-even, 95% interval {lo:.2f} to {hi:.2f}", fontsize=7, va="center", color="#333333")
    nat = [(a22["curve"]["arc1"]["wrong_consensus_share"]["3+ of 5 agree"]["share_wrong"], "Luna, ARC-AGI-1"),
           (a22["curve"]["arc2"]["wrong_consensus_share"]["3+ of 5 agree"]["share_wrong"], "Luna, ARC-AGI-2")]
    for x, lab in nat:
        ax.axvline(x, color=CCTL, lw=0.8, ls="--")
        ax.text(x + 0.008, -6.2, f"{lab}\n(natural pools): {x:.2f}", fontsize=6.8, color="#444444", va="top")
    ax.set_xlim(0, 1); ax.set_ylim(-13, 11)
    ax.set_xlabel("Share of 3-of-5 consensuses whose leading answer is wrong")
    ax.set_ylabel("Advocate minus plain board\n(points per consensus board)")
    ax.legend(loc="upper left", frameon=False, fontsize=7.2)
    rec["natural_shares"] = {lab: x for x, lab in nat}; rec["a23_live_pairs"] = [a23live["pairs_wrong"], a23live["pairs_right"]]
    DATA["fig14"] = rec; save(fig, "fig14_advocate_break_even")


# ------------------------------------------------------------------------------------------------------ figure 15
def fig15():
    a23 = load("a23_data/analysis.json")["part1_bank_replay"]
    envs = [("p0.11", 4 / 36), ("p0.25", 9 / 36), ("p0.50", 18 / 36), ("p0.75", 27 / 36)]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    rep = [a23["replay"][e]["final_selection_share"] for e, _ in envs]
    nul = [a23["null"][e]["final_selection_share"] for e, _ in envs]
    xs = [p for _, p in envs]
    ax.plot(xs, nul, color=CNULL, lw=1.2, ls="--", marker="o", ms=4, label="Replay, no advocate advantage (null)")
    ax.plot(xs, rep, color=CADV, lw=2, marker="o", ms=6, markeredgecolor="white", markeredgewidth=0.6, label="Replay on the outcome bank")
    pstar = a23["bank_payoff"]["break_even_p"]
    ax.axvline(pstar, color="#555555", lw=0.8, ls=":")
    ax.text(pstar + 0.01, 0.94, f"break-even {pstar:.2f}", fontsize=7, color="#444444")
    live = {}
    pops = {}
    for f in ("a23_data/evolve_summary.json", "a23_data/evolve_ext_summary.json"):
        for p in load(f)["populations"]:
            pops[(p["env"], p["seed"])] = p["final_share"]["selection"]
    for env, x in (("Lo", 4 / 36), ("Hi", 27 / 36)):
        vals = [v for (e, _), v in pops.items() if e == env]
        m = seed_boot(vals)
        ax.errorbar([x + 0.012], [m[0]], yerr=[[m[0] - m[1]], [m[2] - m[0]]], fmt="D", mfc="white", color="#333333", ms=5, lw=1.0, capsize=0)
        live[env] = [round(v, 3) for v in m] + [len(vals)]
    ax.plot([], [], "D", mfc="white", color="#333333", ms=5, label="A23 live, 16 seeds (seed 95% interval)")
    ax.set_xlim(0, 0.85); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.11, 0.25, 0.5, 0.75]); ax.set_xticklabels(["0", ".11", ".25", ".50", ".75"])
    ax.set_xlabel("Share of each generation's boards with a wrong consensus")
    ax.set_ylabel("Advocate share of the selection arm,\nfinal generation")
    ax.legend(loc="lower right", frameon=False, fontsize=7.2)
    DATA["fig15"] = {"replay_final_share": dict(zip([e for e, _ in envs], rep)), "null_final_share": dict(zip([e for e, _ in envs], nul)),
                     "break_even": pstar, "a23_live_final_share_mean_lo_hi_n": live}
    save(fig, "fig15_evolution_tracks_break_even")


# ------------------------------------------------------------------------------------------------------ figure 16
def fig16():
    s = load("a24_data/evolve_summary.json")
    a = load("a24_data/analysis.json")
    pops = {(p["env"], p["seed"]): p for p in s["populations"]}
    seeds = sorted({sd for _, sd in pops})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.45})
    gens = list(range(8))
    rec = {}
    for env, c, name in (("Hi", CHI, "Consensus wrong on 27 of 36 boards"), ("Lo0", CLO, "Consensus never wrong")):
        sel = [seed_boot([pops[(env, sd)]["history_share"][g]["selection"] for sd in seeds], B=4000) for g in gens]
        ctl = [st.mean(pops[(env, sd)]["history_share"][g]["random_parents"] for sd in seeds) for g in gens]
        ax1.fill_between(gens, [x[1] for x in sel], [x[2] for x in sel], color=c, alpha=0.18, lw=0)
        ax1.plot(gens, [x[0] for x in sel], color=c, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.5, label=f"{name}: selection")
        ax1.plot(gens, ctl, color=c, lw=1, ls="--", label=f"{name}: random-parent control")
        ax1.text(7.15, sel[-1][0], f"{sel[-1][0]:.2f}", color="#333333", fontsize=7.5, va="center")
        finals = [pops[(env, sd)]["history_share"][-1]["selection"] for sd in seeds]
        x0 = 0 if env == "Hi" else 1
        rng = random.Random(7 + x0)
        ax2.scatter([x0 + rng.uniform(-0.18, 0.18) for _ in finals], finals, s=14, color=c, edgecolor="white", linewidth=0.4, zorder=3)
        ax2.plot([x0 - 0.25, x0 + 0.25], [st.mean(finals)] * 2, color="#333333", lw=1.2)
        rec[env] = {"selection_mean_by_generation": [round(x[0], 3) for x in sel], "selection_95_by_generation": [[round(x[1], 3), round(x[2], 3)] for x in sel],
                    "control_mean_by_generation": [round(x, 3) for x in ctl], "final_shares": finals}
    ax1.set_xlabel("Generation"); ax1.set_ylabel("Share of groups with the advocate"); ax1.set_ylim(0, 1); ax1.set_xlim(-0.2, 7.8)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7)
    panel_label(ax1, "a")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["wrong on\n27 of 36", "never\nwrong"]); ax2.set_xlim(-0.5, 1.5); ax2.set_ylim(-0.03, 1.03)
    ax2.set_ylabel("Final share, selection arm\n(one dot per seed)")
    panel_label(ax2, "b")
    rec["primary"] = a["primary"]
    DATA["fig16"] = rec; save(fig, "fig16_advocate_evolution")


# ------------------------------------------------------------------------------------------------------ figure 17
def fig17():
    s = load("a27_data/evolve/summary.json")
    a = load("a27_data/analysis.json")
    pops = {(p["env"], p["seed"]): p for p in s["populations"]}
    seeds = sorted({sd for _, sd in pops})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.45})
    gens = list(range(8))
    rec = {}
    for env, c, name in (("Trap", CHI, "Trap tasks (Luna's errors herd)"), ("Reliable", CLO, "Reliable tasks")):
        sel = [seed_boot([pops[(env, sd)]["history_share"][g]["selection"] for sd in seeds], B=4000) for g in gens]
        ctl = [st.mean(pops[(env, sd)]["history_share"][g]["random_parents"] for sd in seeds) for g in gens]
        ax1.fill_between(gens, [x[1] for x in sel], [x[2] for x in sel], color=c, alpha=0.18, lw=0)
        ax1.plot(gens, [x[0] for x in sel], color=c, lw=2, marker="o", ms=4, markeredgecolor="white", markeredgewidth=0.5, label=f"{name}: selection")
        ax1.plot(gens, ctl, color=c, lw=1, ls="--", label=f"{name}: random-parent control")
        ax1.text(7.15, sel[-1][0], f"{sel[-1][0]:.2f}", color="#333333", fontsize=7.5, va="center")
        finals = [pops[(env, sd)]["history_share"][-1]["selection"] for sd in seeds]
        x0 = 0 if env == "Trap" else 1
        rng = random.Random(17 + x0)
        ax2.scatter([x0 + rng.uniform(-0.18, 0.18) for _ in finals], finals, s=14, color=c, edgecolor="white", linewidth=0.4, zorder=3)
        ax2.plot([x0 - 0.25, x0 + 0.25], [st.mean(finals)] * 2, color="#333333", lw=1.2)
        rec[env] = {"selection_mean_by_generation": [round(x[0], 3) for x in sel], "selection_95_by_generation": [[round(x[1], 3), round(x[2], 3)] for x in sel],
                    "control_mean_by_generation": [round(x, 3) for x in ctl], "final_shares": finals}
    ax1.set_xlabel("Generation"); ax1.set_ylabel("Share of groups with the advocate"); ax1.set_ylim(0, 1); ax1.set_xlim(-0.2, 7.8)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.2), frameon=False, fontsize=7)
    panel_label(ax1, "a")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["trap\ntasks", "reliable\ntasks"]); ax2.set_xlim(-0.5, 1.5); ax2.set_ylim(-0.03, 1.03)
    ax2.set_ylabel("Final share, selection arm\n(one dot per seed)")
    panel_label(ax2, "b")
    rec["primary"] = a["primary"]
    rec["live_payoff"] = a["live_payoff"]
    DATA["fig17"] = rec; save(fig, "fig17_advocate_evolution_natural")


# ------------------------------------------------------------------------------------------------------ figure 18
CV, CB, CA = "#E69F00", "#0072B2", "#009E73"   # voting orange, board blue, advocate board green (validated as a set)


def fig18():
    s = load("a28_data/evolve/summary.json")
    a = load("a28_data/analysis.json")
    pops = {(p["env"], p["seed"]): p for p in s["populations"]}
    seeds = sorted({sd for _, sd in pops})
    G = len(pops[("Trap", seeds[0])]["history_share"])
    gens = list(range(G))
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.6), gridspec_kw={"hspace": 0.62, "wspace": 0.32})
    rec = {}

    def series(env, arm, key, g):
        return [x for x in (pops[(env, sd)]["history_share"][g][arm][key] for sd in seeds) if x is not None]

    for ax, env, title, lab in ((axs[0, 0], "Trap", "Trap tasks (Luna's errors herd)", "a"), (axs[0, 1], "Easy", "Easy tasks (voting about 98% right)", "b")):
        rec[env] = {}
        for ph, c, m, name in (("V", CV, "o", "Voting"), ("B", CB, "s", "Board"), ("A", CA, "^", "Advocate board")):
            sel = [seed_boot(series(env, "selection", ph, g), B=4000) for g in gens]
            ax.fill_between(gens, [x[1] for x in sel], [x[2] for x in sel], color=c, alpha=0.16, lw=0)
            ax.plot(gens, [x[0] for x in sel], color=c, lw=1.8, marker=m, ms=3.5, markeredgecolor="white", markeredgewidth=0.4,
                    label=name if env == "Trap" else None)
            rec[env][ph] = {"selection_mean_by_generation": [round(x[0], 3) for x in sel],
                            "selection_95_by_generation": [[round(x[1], 3), round(x[2], 3)] for x in sel],
                            "control_mean_by_generation": [round(st.mean(series(env, "random_parents", ph, g)), 3) for g in gens]}
        ax.set_title(title, loc="left", fontsize=9); ax.set_xlabel("Generation"); ax.set_ylabel("Share of groups\n(selection arm)")
        ax.set_ylim(0, 1.02); ax.set_xlim(-0.3, G - 0.7)
        panel_label(ax, lab)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=8)
    for ax, key, ylab, lab, g0 in ((axs[1, 0], "board", "Share with a board\n(plain or with the advocate)", "c", 0),
                                   (axs[1, 1], "advocate_given_board", "Advocate's share\namong board groups", "d", 1)):
        for env, c, name in (("Trap", CHI, "Trap tasks"), ("Easy", CLO, "Easy tasks")):
            gg = gens[g0:]
            sel = [seed_boot(series(env, "selection", key, g), B=4000) for g in gg]
            ctl = [st.mean(series(env, "random_parents", key, g)) for g in gg]
            ax.fill_between(gg, [x[1] for x in sel], [x[2] for x in sel], color=c, alpha=0.18, lw=0)
            ax.plot(gg, [x[0] for x in sel], color=c, lw=2, marker="o", ms=3.5, markeredgecolor="white", markeredgewidth=0.4,
                    label=f"{name}: selection" if key == "board" else None)
            ax.plot(gg, ctl, color=c, lw=1, ls="--", label=f"{name}: random-parent control" if key == "board" else None)
            rec[env][key] = {"generations": gg, "selection_mean": [round(x[0], 3) for x in sel],
                             "selection_95": [[round(x[1], 3), round(x[2], 3)] for x in sel], "control_mean": [round(x, 3) for x in ctl],
                             "seeds_defined": [len(series(env, "selection", key, g)) for g in gg]}
        ax.set_xlabel("Generation"); ax.set_ylabel(ylab); ax.set_ylim(0, 1.02); ax.set_xlim(-0.3, G - 0.7)
        panel_label(ax, lab)
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), frameon=False, fontsize=7.5)
    rec["P1_board"] = a["P1_board"]; rec["P2_advocate_given_board"] = a["P2_advocate_given_board"]
    rec["sequence"] = {e: a[e]["sequence"] for e in ("Trap", "Easy")}
    rec["live_payoff"] = a["live_payoff"]
    DATA["fig18"] = rec; save(fig, "fig18_three_roles_evolution")


if __name__ == "__main__":
    import sys
    figs = {13: fig13, 14: fig14, 15: fig15, 16: fig16, 17: fig17, 18: fig18}
    chosen = [int(x) for x in sys.argv[1:]] or sorted(figs)
    for n in chosen:
        figs[n]()
    path = OUT / "pin_factory_figure_data.json"
    merged = json.loads(path.read_text()) if sys.argv[1:] and path.exists() else {}
    merged.update(DATA)
    path.write_text(json.dumps(merged, indent=1, default=float))
    print(f"wrote figures {chosen} and pin_factory_figure_data.json")
