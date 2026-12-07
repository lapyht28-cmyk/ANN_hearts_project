"""Step 4: make every figure used in the blog post (README.md) from saved results.

Usage:  python scripts/plots.py        -> blog_figures/*.png (+ .pdf), results/paired_tests.json
Needs:  models/*_metrics.json        (scripts/train.py)
        results/accuracy.json        (scripts/accuracy.py)
        results/tournament.json      (scripts/tournament.py)
        results/tournament_hands.npz (scripts/tournament.py)
No training or simulation happens here, so it runs in seconds.
"""
import json, os, sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from hearts_nn.evaluation import paired_comparison

OUT = "blog_figures"

# ---- one colour per data source: darker = MLP, lighter = linear; baselines grey ----
INK, MUTED, GRID = "#1B2A24", "#5F6B66", "#E3E8E5"
COLORS = {"random": "#B4BCB8", "rule": "#6B7A72",
          "human_linear": "#E8A595", "human_mlp": "#C8452F",
          "synthetic_linear": "#9DB9DC", "synthetic_mlp": "#3A6EA5"}
LABELS = {"random": "Random", "rule": "Rule-based",
          "human_linear": "Linear (human data)", "human_mlp": "MLP (human data)",
          "synthetic_linear": "Linear (synthetic data)", "synthetic_mlp": "MLP (synthetic data)"}
ORDER = ["random", "rule", "human_linear", "human_mlp", "synthetic_linear", "synthetic_mlp"]
TABLE = {"random": "3 random opponents", "rule": "3 rule-based opponents"}

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{OUT}/{name}.{ext}")
    plt.close(fig)
    print(f"saved {OUT}/{name}.png")


def agent_key(name):
    """'models/human_mlp.pt' -> 'human_mlp'; 'rule' -> 'rule'."""
    return os.path.basename(name).replace(".pt", "")


def load_tournament_hands():
    """{(agent_key, opponent): scores array (deals, 4)}"""
    raw = np.load("results/tournament_hands.npz")
    out = {}
    for key in raw.files:
        agent, opp = key.split(" vs ")
        out[(agent_key(agent), opp)] = raw[key]
    return out


# ---------------- Figure 1: how the project works (diagram) ----------------
def fig1_overview():
    fig, ax = plt.subplots(figsize=(12, 5.8))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5.8); ax.axis("off")

    def box(x, y, w, h, title, body, fill, tc=INK, bc=INK):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fill, ec="none"))
        ax.text(x + 0.15, y + h - 0.18, title, ha="left", va="top", fontsize=11.5, fontweight="bold", color=tc)
        ax.text(x + 0.15, y + h - 0.55, body, ha="left", va="top", fontsize=9.5, color=bc, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.5))

    # top row: the pipeline
    ax.text(0, 5.75, "1  The pipeline", fontsize=12, fontweight="bold", color=INK, va="top")
    box(0.0, 3.6, 2.7, 1.75, "Human games", "World of Card Games\n1,801 games\n298,784 human moves", "#F6DED8")
    box(0.0, 1.6, 2.7, 1.75, "Simulated games", "OpenSpiel engine,\nrule-based players\n298,343 moves", "#DCE7F3")
    box(3.35, 2.6, 2.6, 1.75, "Train", "Network learns to predict\nthe card that was played\n(4 models)", "#EEF3EF")
    box(6.6, 2.6, 2.6, 1.75, "Evaluate", "Accuracy on unseen games\n+ tournaments in the\nOpenSpiel simulator", "#EEF3EF")
    box(9.85, 2.6, 2.15, 1.75, "Compare", "vs. random and\nrule-based players", "#EEF3EF")
    arrow(2.75, 4.45, 3.3, 3.75); arrow(2.75, 2.5, 3.3, 3.2)
    arrow(6.0, 3.47, 6.55, 3.47); arrow(9.25, 3.47, 9.8, 3.47)

    # bottom row: what the network does
    ax.text(0, 0.62, "2  The network:", fontsize=12, fontweight="bold", color=INK, va="center")
    steps = ["What the player sees\n(424 numbers)", "256 neurons", "128 neurons",
             "52 card scores", "Illegal cards removed,\nsoftmax → card to play"]
    xs = [2.0, 4.65, 6.25, 7.85, 9.45]; ws = [2.3, 1.3, 1.3, 1.3, 2.55]
    for i, (x, w, s) in enumerate(zip(xs, ws, steps)):
        fill = "#173F2F" if i in (1, 2) else "#EEF3EF"
        ax.add_patch(FancyBboxPatch((x, 0.22), w, 0.8, boxstyle="round,pad=0.02,rounding_size=0.1", fc=fill, ec="none"))
        ax.text(x + w / 2, 0.62, s, ha="center", va="center", fontsize=9.5, color="white" if i in (1, 2) else INK)
        if i < len(xs) - 1:
            arrow(x + w + 0.02, 0.62, xs[i + 1] - 0.02, 0.62)
    save(fig, "fig1_overview")


# ---------------- Figure 2: learning curves (overfitting + early stopping) ----------------
def fig2_learning_curves(model="human_mlp"):
    h = json.load(open(f"models/{model}_metrics.json"))["history"]
    ep = [r["epoch"] for r in h]
    best = min(h, key=lambda r: r["val_loss"])["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key, title in [(axes[0], "loss", "Loss (lower is better)"), (axes[1], "acc", "Accuracy (%)")]:
        scale = 100 if key == "acc" else 1
        ax.plot(ep, [scale * r[f"train_{key}"] for r in h], color="#9AA5A0", lw=2, marker="o", ms=4, label="Training games")
        ax.plot(ep, [scale * r[f"val_{key}"] for r in h], color=INK, lw=2, marker="o", ms=4, label="Validation games (unseen)")
        ax.axvline(best, color=MUTED, lw=1, ls="--", label=f"Best epoch ({best}): model saved")
        ax.set_title(title, loc="left"); ax.set_xlabel("Epoch (one pass over the training data)")
        ax.grid(axis="y", color=GRID, lw=0.75)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=10))
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Learning curves, {LABELS[model]}", x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig2_learning_curves")


# ---------------- Figure 3: accuracy on held-out human games ----------------
def fig3_accuracy():
    acc = json.load(open("results/accuracy.json"))
    rows = [("Random legal card", acc["human test: chance (random legal card)"], COLORS["random"]),
            ("Rule-based agent", acc["human test: rule-based agent"], COLORS["rule"])]
    rows += [(LABELS[k], acc[f"human test: {k}"], COLORS[k]) for k in ORDER[2:]]
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    bars = ax.barh([r[0] for r in rows], [100 * r[1] for r in rows], color=[r[2] for r in rows],
                   height=0.62, edgecolor="white", linewidth=2)
    for b, (_, v, _) in zip(bars, rows):
        ax.text(100 * v + 1, b.get_y() + b.get_height() / 2, f"{100 * v:.1f}%", va="center", color=INK, fontsize=10)
    ax.set_xlim(0, 100); ax.set_xlabel("Picks the same card the human actually played (%)")
    ax.set_title("Predicting human moves in games none of the models saw", loc="left")
    ax.grid(axis="x", color=GRID, lw=0.75); ax.set_axisbelow(True)
    save(fig, "fig3_accuracy")


# ---------------- Figure 4: points per hand in the tournament ----------------
def fig4_tournament():
    t = json.load(open("results/tournament.json"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, opp in zip(axes, ["random", "rule"]):
        rows = {agent_key(k.split(" vs ")[0]): v for k, v in t.items() if k.split(" vs ")[1] == opp}
        keys = ORDER[::-1]
        means = [rows[k]["mean"] for k in keys]; cis = [rows[k]["ci95"] for k in keys]
        bars = ax.barh([LABELS[k] for k in keys], means, xerr=cis, color=[COLORS[k] for k in keys], height=0.62,
                       edgecolor="white", linewidth=2, error_kw=dict(ecolor=INK, lw=1, capsize=3))
        for b, m, c in zip(bars, means, cis):
            ax.text(m + c + 0.2, b.get_y() + b.get_height() / 2, f"{m:.2f}", va="center", fontsize=10, color=INK,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1))
        ax.axvline(rows["rule"]["mean"], color=MUTED, lw=1, ls="--", zorder=0)
        ax.set_title(f"vs. {TABLE[opp]}", loc="left")
        ax.set_xlabel("Penalty points per hand (lower is better)")
        ax.grid(axis="x", color=GRID, lw=0.75); ax.set_axisbelow(True)
        ax.set_xlim(0, max(m + c for m, c in zip(means, cis)) * 1.15)
    fig.suptitle("Playing strength: average points per hand (±95% interval; dashed line = rule-based agent)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig4_tournament")


# ---------------- Figure 5: paired comparison with the rule-based agent ----------------
def fig5_paired():
    hands = load_tournament_hands()
    agents = ["human_linear", "human_mlp", "synthetic_linear", "synthetic_mlp"]   # random omitted: far off-scale
    tests = {f"{a} vs rule-based ({opp} table)": paired_comparison(hands[(a, opp)], hands[("rule", opp)])
             for opp in ["random", "rule"] for a in agents}
    os.makedirs("results", exist_ok=True)
    json.dump(tests, open("results/paired_tests.json", "w"), indent=1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, opp in zip(axes, ["random", "rule"]):
        keys = agents[::-1]
        res = [tests[f"{a} vs rule-based ({opp} table)"] for a in keys]
        means = [r["mean_diff"] for r in res]; cis = [r["ci95"] for r in res]
        bars = ax.barh([LABELS[k] for k in keys], means, xerr=cis, color=[COLORS[k] for k in keys], height=0.6,
                       edgecolor="white", linewidth=2, error_kw=dict(ecolor=INK, lw=1, capsize=3))
        ax.axvline(0, color=INK, lw=1)
        lim = max(abs(m) + c for m, c in zip(means, cis)) * 1.6
        ax.set_xlim(-lim, lim)
        for b, m, c, r in zip(bars, means, cis, res):
            sig = "significant" if r["p_value"] < 0.05 else "not significant"
            x = m + c + 0.07 * lim if m >= 0 else m - c - 0.07 * lim
            ax.text(x, b.get_y() + b.get_height() / 2, f"{m:+.2f} ({sig})", va="center", fontsize=9,
                    ha="left" if m >= 0 else "right", color=INK)
        ax.set_title(f"vs. {TABLE[opp]}", loc="left")
        ax.set_xlabel("Points per hand compared with the rule-based agent\n(left of 0 = better, same deals)")
        ax.grid(axis="x", color=GRID, lw=0.75); ax.set_axisbelow(True)
    fig.suptitle("Paired comparison: each model minus the rule-based agent on identical deals (±95% interval)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    save(fig, "fig5_paired_comparison")


# ---------------- Figure 6: where the points come from ----------------
def fig6_points_distribution(opp="rule"):
    hands = load_tournament_hands()
    bins = [(0, 0, "0"), (1, 3, "1–3"), (4, 12, "4–12"), (13, 16, "13–16\n(usually Q♠)"), (17, 25, "17–25"), (26, 26, "26\n(opponent shot\nthe moon)")]
    fig, ax = plt.subplots(figsize=(9, 4))
    width = 0.38
    for i, k in enumerate(["rule", "human_mlp"]):
        s = hands[(k, opp)].ravel()
        pct = [100 * np.mean((s >= lo) & (s <= hi)) for lo, hi, _ in bins]
        xs = np.arange(len(bins)) + (i - 0.5) * width
        bars = ax.bar(xs, pct, width=width - 0.03, color=COLORS[k], label=LABELS[k])
        for b, p in zip(bars, pct):
            ax.text(b.get_x() + b.get_width() / 2, p + 0.8, f"{p:.1f}", ha="center", fontsize=9, color=INK)
    ax.set_xticks(np.arange(len(bins)), [b[2] for b in bins])
    ax.set_xlabel("Penalty points taken in a hand"); ax.set_ylabel("Share of hands (%)")
    ax.set_title(f"Where the points come from (at a table of {TABLE[opp]})", loc="left")
    ax.legend(frameon=False); ax.grid(axis="y", color=GRID, lw=0.75); ax.set_axisbelow(True)
    save(fig, "fig6_points_distribution")


# ---------------- Figure 7: train on one kind of data, test on the other ----------------
def fig7_cross_dataset():
    acc = json.load(open("results/accuracy.json"))
    models, tests = ["human_mlp", "synthetic_mlp"], ["human", "synthetic"]
    vals = [[100 * acc[f"{te} test: {m}"] for te in tests] for m in models]
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.imshow(vals, cmap="Greys", vmin=0, vmax=160)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{vals[i][j]:.1f}%", ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
    ax.set_xticks([0, 1], ["Human games", "Simulated games"])
    ax.set_yticks([0, 1], ["MLP trained on\nhuman games", "MLP trained on\nsimulated games"])
    ax.set_xlabel("Test set"); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Accuracy when training and test data differ", loc="left")
    save(fig, "fig7_cross_dataset")


if __name__ == "__main__":
    fig1_overview()
    fig2_learning_curves()
    fig3_accuracy()
    fig4_tournament()
    fig5_paired()
    fig6_points_distribution()
    fig7_cross_dataset()
    print(f"Done: figures in ./{OUT}/, paired tests in results/paired_tests.json")
