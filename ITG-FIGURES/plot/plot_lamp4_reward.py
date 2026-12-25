import json
import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

EMA_WEIGHT_ABLATION = 0.94
PHASE1_CUTOFF = 1740
BAND_WINDOW = 21

mpl.rcParams.update({
    "font.family": "serif",
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 16,
    "legend.fontsize": 12,
    "xtick.labelsize": 13,
    "ytick.labelsize": 13,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.9,
})


def ema_smooth(data, weight=0.9):
    smoothed = []
    last = data[0]
    for v in data:
        last = last * weight + (1 - weight) * v
        smoothed.append(last)
    return np.array(smoothed)


def load_itg(csv_path, model_label):
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    print(f"{model_label} ITG: {csv_path}  points={len(data)}")
    return data["step"], data["reward_ema"], None


def load_ablation_log(run_dir, model_label, name):
    log = os.path.join(run_dir, "logging.jsonl")
    if not os.path.isfile(log):
        print(f"[WARN] {model_label} {name}: {log} not found, curve skipped")
        return None
    rows = [json.loads(l) for l in open(log) if l.strip()]
    hist = [r for r in rows if "log_history" in r]
    if hist:
        pts = [(r["step"], r["reward"]) for r in hist[-1]["log_history"] if "reward" in r]
    else:
        pts = [(int(str(r["global_step/max_steps"]).split("/")[0]), r["reward"])
               for r in rows if "reward" in r and "global_step/max_steps" in r]
    if not pts:
        print(f"[WARN] {model_label} {name}: no reward in {log}, curve skipped")
        return None
    steps, rewards = zip(*sorted(dict(pts).items()))
    print(f"{model_label} {name}: {log}  points={len(steps)} steps {steps[0]}..{steps[-1]}")
    rewards = np.array(rewards, dtype=float)
    return np.array(steps), ema_smooth(rewards, weight=EMA_WEIGHT_ABLATION), rolling_sem(rewards)


def rolling_sem(values, window=BAND_WINDOW):
    half = window // 2
    out = []
    for i in range(len(values)):
        w = values[max(0, i - half):i + half + 1]
        out.append(w.std(ddof=1) / np.sqrt(len(w)) if len(w) > 1 else 0.0)
    return np.array(out)


def plot_on_ax(ax, itg, wo_cold, wo_curr, model_label):
    curves = [
        ("ITG (Ours)", itg, "#ff7f0e", 2.0),
        ("w/o Offline Cold-Start", wo_cold, "#1f77b4", 1.8),
        ("w/o Curriculum", wo_curr, "#2ca02c", 1.8),
    ]
    curves = [(label, d[0], d[1], d[2], color, lw) for label, d, color, lw in curves if d is not None]

    lows, highs = [], []
    for label, steps, curve, band, color, lw in curves:
        if band is not None:
            ax.fill_between(steps, curve - band, curve + band, color=color, alpha=0.14, linewidth=0)
            lows.append((curve - band).min())
            highs.append((curve + band).max())
        lows.append(curve.min())
        highs.append(curve.max())
        ax.plot(steps, curve, linewidth=lw, color=color, label=label)

    ax.axvline(x=PHASE1_CUTOFF, color="#777777", linestyle="--", linewidth=1.0, alpha=0.75,
               label="Stage I $\\rightarrow$ Stage II")

    ax.set_title(f"{model_label} (LaMP-4)", pad=8)
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Reward")
    ax.legend(loc="lower right", frameon=False, handlelength=2.2)
    ax.grid(axis="y", linestyle="--", linewidth=0.7, color="#bdbdbd", alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    y_min, y_max = min(lows), max(highs)
    margin = (y_max - y_min) * 0.08
    ax.set_ylim(y_min - margin, y_max + margin)
    ax.yaxis.set_major_locator(mpl.ticker.MultipleLocator(0.05))


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    runs_dir = os.path.join(script_dir, "..", "outputs")

    models = [
        ("Qwen3-8B", "itg_qwen3_8b_lamp4.csv", "qwen3"),
        ("LLaMA-3.1-8B", "itg_llama31_8b_lamp4.csv", "llama"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.0))
    for ax, (label, itg_csv, run_name) in zip(axes, models):
        itg = load_itg(os.path.join(script_dir, itg_csv), label)
        wo_cold = load_ablation_log(os.path.join(runs_dir, run_name, "wo_coldstart"), label, "w/o Cold-Start")
        wo_curr = load_ablation_log(os.path.join(runs_dir, run_name, "wo_curriculum"), label, "w/o Curriculum")
        plot_on_ax(ax, itg, wo_cold, wo_curr, label)

    fig.tight_layout()
    output_path = os.path.join(script_dir, "lamp4_rl_reward_combined.pdf")
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
