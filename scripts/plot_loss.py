"""The pretraining loss of a run, per epoch: a table and a figure a reader can act on.

  python plot_loss.py <out>/<run>/loss.csv --out <dir>/loss.png

Input: training/train.py's loss.csv (epoch, step, loss, lr: one row per step), whose EMA is computed here as
reve_eeg's (0.95, restarted each epoch). Outputs: loss.png (the initial loss at epoch 0, then one point per epoch at
1..E) and loss-epochs.csv with one row per epoch: iterations, logged_steps, first_loss (the loss of the epoch's first
step; epoch 0's is the run's initial loss), mean_loss, median_loss, mean_loss_ema, last_loss_ema. The mean over an
epoch is the number to read: the last-step EMA depends on which channel-count group the final batches came from (a
19-channel and a 129-channel batch differ a lot in loss), so it jumps around between epochs.

The loss is REVE's masked-patch L1 reconstruction loss (training/mae.py), the EMA its 0.95 running mean.
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402


def steps_to_rows(csv_rows: list[dict]) -> tuple[list[dict], int]:
    """loss.csv's rows with reve_eeg's EMA, and the steps per epoch."""
    n = Counter(int(r["epoch"]) for r in csv_rows)
    rows, ema = [], {}
    for r in csv_rows:
        e, loss = int(r["epoch"]), float(r["loss"])
        ema[e] = 0.95 * ema[e] + 0.05 * loss if e in ema else loss
        rows.append({"epoch": e, "it": int(r["step"]), "n_iter": n[e], "loss": loss, "loss_ema": ema[e]})
    return rows, Counter(n.values()).most_common(1)[0][0]


def epoch_table(rows: list[dict]) -> list[dict]:
    """One row per epoch from its steps."""
    by: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by[r["epoch"]].append(r)
    out = []
    for e in sorted(by):
        it = sorted(by[e], key=lambda r: r["it"])
        losses = [r["loss"] for r in it]
        out.append({"epoch": e, "iterations": it[0]["n_iter"], "logged_steps": len(it), "first_loss": f"{it[0]['loss']:.4f}",
                    "mean_loss": f"{sum(losses) / len(losses):.4f}", "median_loss": f"{statistics.median(losses):.4f}",
                    "mean_loss_ema": f"{sum(r['loss_ema'] for r in it) / len(it):.4f}",
                    "last_loss_ema": f"{it[-1]['loss_ema']:.4f}"})
    return out


def _plain_log_ticks(ax) -> None:
    """A fixed set of plain decimal ticks on the log axis (0.03 … 1), no 10^-1 and no crowded minor labels."""
    lo, hi = ax.get_ylim()
    ticks = [v for v in (0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0) if lo <= v <= hi]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{v:g}" for v in ticks])
    ax.yaxis.set_minor_formatter(NullFormatter())


def draw_epochs(table: list[dict], out: Path, run: str, subtitle: str) -> None:
    """The initial loss at epoch 0, then the mean EMA over each epoch at 1..E, and the EMA at each epoch's last step."""
    ep = [t for t in table if t["mean_loss_ema"]]
    first = next((float(t["first_loss"]) for t in table if t["first_loss"]), None)
    xs = ([0] if first is not None else []) + [t["epoch"] + 1 for t in ep]
    ys = ([first] if first is not None else []) + [float(t["mean_loss_ema"]) for t in ep]
    last_step = [t for t in ep if t["last_loss_ema"]]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(xs, ys, "-", color="#1f4e79", lw=1.6, zorder=3)
    ax.plot(xs, ys, "o", color="#1f4e79", ms=5, mec="white", mew=0.8, zorder=4, label="mean EMA loss (epoch 0: the initial loss)")
    ax.plot([t["epoch"] + 1 for t in last_step], [float(t["last_loss_ema"]) for t in last_step], "D", ms=4.5, mfc="none",
            mec="#c8102e", mew=1.1, zorder=2, label="EMA loss at the epoch's last step")
    if len(xs) > 1:
        for xx, yy, dx in ((xs[0], ys[0], 6), (xs[-1], ys[-1], 6)):
            ax.annotate(f"{yy:.3f}", (xx, yy), textcoords="offset points", xytext=(dx, 5), fontsize=8, color="#1f4e79")
    allv = ys + [float(t["last_loss_ema"]) for t in last_step]
    ax.set(xlabel="epoch", ylabel="masked-patch L1 loss", yscale="log", ylim=(min(allv) / 1.1, max(allv) * 1.1))
    ax.set_xticks(range(0, len(ep) + 1))
    _plain_log_ticks(ax)
    ax.grid(alpha=0.25, which="major", lw=0.6)
    ax.grid(alpha=0.12, which="minor", lw=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    fig.suptitle(f"REVE pretraining loss, {run}", fontsize=12, y=0.98)
    fig.text(0.5, 0.885, subtitle, ha="center", va="center", fontsize=8.5, color="dimgray")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("loss_csv")
    ap.add_argument("--out", default="loss.png", help="the figure; loss-epochs.csv goes beside it")
    ap.add_argument("--epochs-csv", default=None, help="the per-epoch table (default: loss-epochs.csv beside --out)")
    ap.add_argument("--title", default="", help="the run's name for the titles (default: the run folder's name)")
    a = ap.parse_args()
    out = Path(a.out)
    rows, n = steps_to_rows(list(csv.DictReader(open(a.loss_csv))))
    table = epoch_table(rows)
    epochs_csv = Path(a.epochs_csv) if a.epochs_csv else out.with_name("loss-epochs.csv")
    with open(epochs_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()) if table else ["epoch"])
        w.writeheader()
        w.writerows(table)
    folder = Path(a.loss_csv).resolve().parent          # <out>/<run>/loss.csv
    run = a.title or (folder.parent.name if folder.name == "run" else folder.name)
    first = next((t["first_loss"] for t in table if t["first_loss"]), "")
    last = next((t["mean_loss_ema"] for t in reversed(table) if t["mean_loss_ema"]), "")
    subtitle = (f"masked-patch L1 reconstruction loss (REVE's MAE), EMA 0.95\n"
                f"{n:,} steps per epoch per GPU, {len(table)} epochs; initial loss {first}, last epoch {last}")
    if rows:
        draw_epochs(table, out, run, subtitle)
    print(f"{len(table)} epochs -> {out} and {epochs_csv}; {len(rows)} logged steps kept")


if __name__ == "__main__":
    main()
