"""
compare.py — 여러 학습 run의 곡선을 겹쳐 비교 (baseline vs 실험)

사용:
  python compare.py logs/train_log.csv runs/l2wd_1e3/logs/train_log.csv \
      --labels baseline "L2 (wd=1e-3)" --smooth 31 --out plots/cmp_l2.png

reward/entropy 4분할(사슴·호랑이 × 보상·엔트로피)을 그려 한 그림에서 비교.
"""
import os, csv, argparse
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
BASE = os.path.dirname(os.path.abspath(__file__))


def smooth(y, w):
    if w <= 1:
        return y
    out = np.full(len(y), np.nan); h = w // 2
    for i in range(len(y)):
        lo, hi = max(0, i - h), min(len(y), i + h + 1)
        out[i] = np.nanmean(y[lo:hi])
    return out


def read(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    def col(n):
        return np.array([float(r[n]) if r.get(n) not in ("", None) else np.nan for r in rows])
    return col


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--smooth", type=int, default=31)
    ap.add_argument("--out", default=os.path.join(BASE, "plots", "compare.png"))
    args = ap.parse_args()
    labels = args.labels or [os.path.basename(c) for c in args.csvs]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    metrics = [("Deer_ret", "Deer — reward (return)", True),
               ("Tiger_ret", "Tiger — reward (return)", True),
               ("Deer_entropy", "Deer — entropy (exploration)", False),
               ("Tiger_entropy", "Tiger — entropy (exploration)", False)]
    colors = ["#2f6df0", "#e0432e", "#1f9d57", "#9b59b6"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (key, title, zero) in zip(axes.flat, metrics):
        for i, c in enumerate(args.csvs):
            col = read(c); it = col("iteration"); y = col(key)
            ax.plot(it, y, alpha=0.13, color=colors[i % len(colors)])
            ax.plot(it, smooth(y, args.smooth), color=colors[i % len(colors)], lw=2.2, label=labels[i])
        if zero:
            ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(title); ax.set_xlabel("iteration"); ax.grid(alpha=0.3); ax.legend()
    fig.suptitle("Experiment comparison: " + "  vs  ".join(labels), fontsize=15)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print("[OK] saved", args.out)


if __name__ == "__main__":
    main()
