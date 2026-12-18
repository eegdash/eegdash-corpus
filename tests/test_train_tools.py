"""scripts/plot_loss.py on training/'s per-step loss.csv."""

import csv
import subprocess
import sys


def test_plot_loss_reads_the_braindecode_routes_per_step_csv(tmp_path, scripts_on_path):
    csv_p = tmp_path / "loss.csv"   # training/train.py: one row per step, no job log
    csv_p.write_text("epoch,step,loss,lr\n0,0,1.0,0.0\n0,1,0.8,0.001\n0,2,0.6,0.002\n1,0,0.5,0.002\n1,1,0.3,0.001\n1,2,0.4,0.0\n")
    out = tmp_path / "loss.png"
    r = subprocess.run([sys.executable, str(scripts_on_path / "plot_loss.py"), str(csv_p), "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.stat().st_size > 1000 and "2 epochs" in r.stdout and "6 logged steps kept" in r.stdout
    rows = list(csv.DictReader(open(tmp_path / "loss-epochs.csv")))
    assert [(r["iterations"], r["first_loss"], r["mean_loss"]) for r in rows] == [("3", "1.0000", "0.8000"), ("3", "0.5000", "0.4000")]
    assert rows[1]["last_loss_ema"] == f"{0.95 * (0.95 * 0.5 + 0.05 * 0.3) + 0.05 * 0.4:.4f}"   # reve_eeg's EMA, restarted each epoch
