"""
plot.py — train_log.csv를 읽어 학습곡선 그래프(png)를 그린다 (보고서/발표용)

train.py가 매 iter 기록한 logs/train_log.csv를 읽어:
  - reward.png   : 보상 곡선 (사슴 vs 호랑이) — 군비경쟁 교차가 한눈에 (슬라이드용)
  - overview.png : 2x2 종합 (보상 / 엔트로피 / 정책손실 / 가치손실)
을 plots/ 폴더에 저장한다.

브레인 이름은 CSV 헤더의 '*_ret' 컬럼에서 자동 인식 (Deer, Tiger 등).
원시값은 노이즈가 크므로 이동평균(--smooth)을 겹쳐 그린다.

사용:
  conda activate mlagents
  cd C:\dev\mlgents_project\my_drl
  python plot.py                       # logs/train_log.csv → plots/*.png
  python plot.py --smooth 10           # 이동평균 창 크기 변경
  python plot.py --csv logs/other.csv  # 다른 로그 파일
"""
import os
import csv
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")                       # 화면 없이 파일로만 저장 (headless)
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "DejaVu Sans"     # 영어 라벨 (표준 폰트)
plt.rcParams["axes.unicode_minus"] = False      # 음수 부호 깨짐 방지

BASE = os.path.dirname(os.path.abspath(__file__))


def smooth(y, w):
    """가장자리/NaN에 강한 중심 이동평균 (창이 끝에서 자동으로 줄어듦)."""
    if w <= 1:
        return y
    out = np.full(len(y), np.nan)
    half = w // 2
    for i in range(len(y)):
        lo, hi = max(0, i - half), min(len(y), i + half + 1)
        out[i] = np.nanmean(y[lo:hi])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(BASE, "logs", "train_log.csv"))
    ap.add_argument("--out", default=os.path.join(BASE, "plots"))
    ap.add_argument("--smooth", type=int, default=5, help="이동평균 창 크기 (1=끔)")
    args = ap.parse_args()

    if not os.path.exists(args.csv):
        raise FileNotFoundError(f"CSV 없음: {args.csv} (먼저 train.py로 학습하세요)")
    os.makedirs(args.out, exist_ok=True)

    with open(args.csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = list(reader)

    # '*_ret' 컬럼에서 브레인 이름 자동 인식 (예: Deer, Tiger)
    brains = [c[:-4] for c in fields if c.endswith("_ret")]
    if not brains:
        raise ValueError("'_ret' 컬럼을 못 찾음 — CSV 형식 확인")

    def col(name):
        return np.array([float(r[name]) if r.get(name) not in ("", None) else np.nan
                         for r in rows])

    iters = col("iteration")
    print(f"읽음: {len(rows)} iter, 브레인 {brains}, 이동평균 창={args.smooth}")

    # 브레인별 고정 색 (사슴=초록, 호랑이=주황 느낌)
    palette = {"Deer": "#2a9d4a", "Tiger": "#e07b2c"}
    colors = {b: palette.get(b, f"C{i}") for i, b in enumerate(brains)}

    def draw(ax, suffix, title, ylabel, zero=False):
        for b in brains:
            raw = col(b + suffix)
            ax.plot(iters, raw, alpha=0.18, color=colors[b])           # 원시값(흐리게)
            ax.plot(iters, smooth(raw, args.smooth), color=colors[b],
                    lw=2, label=b)                                      # 이동평균(진하게)
        if zero:
            ax.axhline(0, color="gray", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("training iteration")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.3)

    # ── 1) 보상 곡선 (슬라이드용 단독, 큰 그림) ──
    fig, ax = plt.subplots(figsize=(10, 6))
    draw(ax, "_ret", "Learning curve: Deer vs Tiger — average reward", "average reward (return)", zero=True)
    fig.tight_layout()
    reward_png = os.path.join(args.out, "reward.png")
    fig.savefig(reward_png, dpi=150)
    plt.close(fig)

    # ── 2) 2x2 종합 ──
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    draw(axes[0, 0], "_ret", "reward (return)", "reward", zero=True)
    draw(axes[0, 1], "_entropy", "entropy (exploration)", "entropy")
    draw(axes[1, 0], "_ploss", "policy loss", "loss", zero=True)
    draw(axes[1, 1], "_vloss", "value loss", "loss")
    fig.suptitle("PPO training — overview", fontsize=15)
    fig.tight_layout()
    overview_png = os.path.join(args.out, "overview.png")
    fig.savefig(overview_png, dpi=150)
    plt.close(fig)

    print(f"[OK] 저장: {reward_png}")
    print(f"[OK] 저장: {overview_png}")


if __name__ == "__main__":
    main()
