"""발표용 그래프를 만든다.

    uv run --with matplotlib python experiments/charts/make_charts.py

결과: docs/assets/charts/*.png (발표용 2배 해상도), *.svg
숫자의 출처는 각 함수 위 주석에 적었다. 보고서 표의 숫자는 docs/reports/, 원자료는 experiments/results/.
2차 학습 기록(experiments/results/aihub-train/second-results.csv)이 생기면 학습 곡선에 자동으로 더해진다.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
OUT = ROOT / "docs" / "assets" / "charts"

# 색: 강조 1색 + 회색, 범주가 필요할 때만 검증된 기본 팔레트의 앞 3칸
HIGHLIGHT = "#257de0"
MUTED = "#b9c0c8"
SERIES = ["#257de0", "#f47230", "#00b894"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
STATUS = {"채택": "#0aac23", "보류": "#fbb315", "불채택": "#dc3c3d", "진행 중": "#257de0", "문제 발견": "#f18a59"}

for name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR"):
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams.update({
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "font.size": 11, "svg.fonttype": "none", "axes.unicode_minus": False,
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def title(fig, text, sub=None):
    fig.text(0.01, 1.0, text, fontsize=15, fontweight="bold", color=INK, ha="left", va="bottom")
    if sub:
        fig.text(0.01, 0.985, sub, fontsize=10.5, color=INK2, ha="left", va="top")


def hbars(ax, labels, values, total=None, highlight=(), fmt="{:g}", xmax=None):
    y = range(len(labels))[::-1]
    colors = [HIGHLIGHT if i in highlight else MUTED for i in range(len(labels))]
    ax.barh(list(y), values, color=colors, height=0.6, edgecolor="white", linewidth=2)
    xmax = xmax or (total or max(values)) * 1.0
    for yi, v in zip(y, values):
        text = fmt.format(v) + (f" / {total}" if total else "")
        ax.text(v + xmax * 0.015, yi, text, va="center", fontsize=10.5, color=INK)
    ax.set_yticks(list(y), labels)
    ax.set_xlim(0, xmax * 1.22)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_axisbelow(True)


# 1. 실험 여정: docs/reports/README.md, 15~21번 보고서, HANDOFF 3절
def journey():
    rows = [
        ("v0.3", "비교 방식 고르기", "SSIM·DINOv2·PatchCore 비교", "채택"),
        ("v0.4", "손상 후보 표시", "공개 모델 CarDD(YOLOv8 분할)", "채택"),
        ("v0.7–0.10", "합성 전후 데이터·변화 분류기", "합성 기준 F1 98.6%, 실사진 미검증", "보류"),
        ("v0.12", "시점·배경 변화", "배경만 바꿔도 오탐 10/12", "문제 발견"),
        ("v0.13", "차량 분리 + 비교 보류", "가짜 정렬 24/24 걸러냄", "채택"),
        ("v0.14", "부품 분할", "좌우 혼동, 근접 사진 0/12", "보류"),
        ("15", "4면 차량 분리", "전·후·좌·우 48/48 검출", "채택"),
        ("—", "출발 전 후보와 대조", "기존 손상을 새 손상에서 분리", "채택"),
        ("17", "조각 SSIM으로 무변화 거르기", "161곳 중 79곳 숨김", "보류"),
        ("18·20", "전후 비교 분류기(DINOv2+kairess)", "161곳 중 137곳 숨김, 놓침 3/80", "보류"),
        ("19", "kairess U-Net 탐지기", "긁힘 오탐 802건(CarDD 43)", "불채택"),
        ("21", "AI Hub 자체 학습 1차", "3만 장 5회, 외부 새 손상 0/18", "보류"),
        ("22", "AI Hub 자체 학습 2차", "40만 장 15회, 외부 새 손상 3/18", "보류"),
        ("22", "비슷한 구도로 미세 조정", "작은 손상 재현율 3.0% → 2.9%", "보류"),
    ]
    fig, ax = plt.subplots(figsize=(11, 0.48 * len(rows) + 0.6))
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.axis("off")
    for i, (ver, name, result, status) in enumerate(rows):
        y = len(rows) - 1 - i
        if i % 2 == 0:
            ax.add_patch(plt.Rectangle((0, y - 0.5), 100, 1, color="#f6f7f8", zorder=0))
        ax.text(1, y, ver, va="center", fontsize=10.5, color=INK2)
        ax.text(11, y, name, va="center", fontsize=11.5, color=INK, fontweight="bold")
        ax.text(48, y, result, va="center", fontsize=10.5, color=INK)
        c = STATUS[status]
        ax.add_patch(FancyBboxPatch((86, y - 0.28), 12.5, 0.56, boxstyle="round,pad=0,rounding_size=0.25",
                                    facecolor=c, edgecolor="none", alpha=0.18))
        ax.plot(88, y, marker="o", markersize=8, color=c)
        ax.text(89.3, y, status, va="center", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.01)
    title(fig, "실험 여정: 무엇을 시도했고 무엇을 남겼나",
          "실패한 시도가 지금 구조(차량 분리 → 보류 → 후보 → 기존 손상 분리 → 사람이 확정)를 만들었다")
    save(fig, "01-journey")


# 2. 배경·시점: experiments/results/views/summary.json(v0.12), HANDOFF v0.13 표
def background():
    s = json.loads((RESULTS / "views" / "summary.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    hbars(axes[0], ["사진 전체 비교", "정답 차량 마스크로 비교", "자동 차량 분리로 비교"],
          [s["background"]["change"], s["background_masked"]["change"], 12], total=12, highlight=())
    axes[0].set_title("배경만 바꾼 같은 차: 변화 경보(오탐)", loc="left")
    hbars(axes[1], ["윤곽 확인 없이 정렬", "윤곽 IoU 0.9 미만이면 보류"],
          [s["view"]["change"], 0], total=24, highlight=(1,))
    axes[1].set_title("시점이 다른 같은 차: 가짜 정렬로 인한 오탐", loc="left")
    fig.text(0.01, -0.1, "자동 분리 마스크가 경계에서 0.6–2.4% 새어 나가 전체 화면 비교는 배경을 피하지 못했다.\n"
             "→ 전체 화면 비교를 버리고 손상 후보 위치만 비교하는 구조로 바꿨다. 시점 보류 조건은 그대로 채택했다.",
             fontsize=10, color=INK2, ha="left", linespacing=1.6)
    title(fig, "배경과 시점 문제: 무엇이 실패했고 무엇이 남았나", "Carvana 차량 12대, 파손 없는 사진 (v0.12–v0.13)")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "02-background-view")


# 3. 전후 비교 방식: docs/reports/20-pair-kairess.md 첫 표
def pair_methods():
    labels = ["SSIM(17)", "DINOv2(18)", "kairess 인코더", "DINOv2 + kairess", "쌍둥이 모델"]
    hidden = [79, 137, 112, 137, 148]
    missed = [7, 7, 7, 3, 23]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4), sharey=True)
    hbars(axes[0], labels, hidden, total=161, highlight=(3,))
    axes[0].set_title("변화 없는 후보를 숨긴 수 (많을수록 좋음)", loc="left")
    hbars(axes[1], labels, missed, total=80, highlight=(3,), xmax=30)
    axes[1].set_title("새 흠집을 놓친 수 (적을수록 좋음)", loc="left")
    axes[1].tick_params(axis="y", labelleft=False)
    title(fig, "전후 비교 방식: 무변화는 숨기고 새 흠집은 남기기",
          "길거리 무변화 후보 161곳, 합성 새 흠집 80곳 · 놓침은 학습 차량 기준 · 쌍둥이 모델은 많이 숨기지만 23/80을 놓침")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "03-pair-methods")


# 4. 손상 탐지기: docs/reports/19-kairess.md, 22-aihub-yolo-full.md (JijoJS 공개 벤치마크)
def detectors():
    models = ["CarDD(현재)", "kairess U-Net", "자체 학습 2차"]
    recall = {"긁힘": [22 / 379, 25 / 379, 18 / 379], "찌그러짐": [22 / 66, 26 / 66, 5 / 66]}
    false_pos = [43, 802, 30]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    w = 0.26
    for k, m in enumerate(models):
        xs = [i + (k - 1) * (w + 0.02) for i in range(2)]
        vals = [recall["긁힘"][k] * 100, recall["찌그러짐"][k] * 100]
        ax.bar(xs, vals, width=w, color=SERIES[k], label=m, edgecolor="white", linewidth=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.8, f"{v:.1f}%", ha="center", fontsize=9.5, color=INK)
    ax.set_xticks([0, 1], ["긁힘 (정답 379)", "찌그러짐 (정답 66)"])
    ax.set_ylabel("재현율 %")
    ax.set_ylim(0, 48)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", fontsize=10)
    ax.set_title("찾아낸 비율", loc="left")
    hbars(axes[1], models, false_pos, highlight=())
    for k, bar in enumerate(axes[1].patches):  # 막대 순서 = models 순서, 왼쪽 그림과 같은 색
        bar.set_facecolor(SERIES[k])
    axes[1].set_title("긁힘 오탐 수 (적을수록 좋음)", loc="left")
    title(fig, "손상 탐지기 비교: 아직 CarDD를 넘은 모델이 없다", "JijoJS 공개 손상 사진 벤치마크, 같은 채점 기준")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "04-detectors")


# 5. 병목: 19·20·21·22번 외부 평가 세트 B(새 손상 18쌍)
def bottleneck():
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.2), gridspec_kw={"height_ratios": [6, 2]}, sharex=True)
    hbars(axes[0], ["CarDD 전체 사진", "CarDD 2×3 조각", "kairess 조각", "자체 1차 조각", "자체 2차 조각",
                    "2차 + 미세 조정 조각"], [0, 2, 0, 0, 3, 2],
          total=18, xmax=18)
    axes[0].set_title("탐지기가 스스로 찾은 새 손상", loc="left")
    hbars(axes[1], ["DINOv2 비교기", "DINOv2 + kairess 비교기"], [16, 17], total=18, highlight=(0, 1), xmax=18)
    axes[1].set_title("정답 위치를 알려 주고 전후만 비교했을 때 맞힌 수", loc="left")
    title(fig, "병목은 비교가 아니라 '작은 손상 찾기'다",
          "외부 평가 세트: 차 한 면 전체 사진에 실제 손상 조각(차 폭 7–11%)을 합성한 새 손상 18쌍")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "05-bottleneck")


# 6. AI Hub 손상 크기: experiments/results/aihub-stats/size_hist.json, 재현율은 22번 보고서(시험 25,223장)
def aihub_size():
    d = json.loads((RESULTS / "aihub-stats" / "size_hist.json").read_text(encoding="utf-8"))
    edges = [e * 100 for e in d["edges"]]
    counts = [sum(v[i] for v in d["counts"].values()) for i in range(len(edges) - 1)]
    total = sum(counts)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for i, c in enumerate(counts):
        ax.bar(edges[i], c / total * 100, width=edges[i + 1] - edges[i], align="edge",
               color=MUTED, edgecolor="white", linewidth=1.5)
    ax.set_xscale("log")
    top = max(counts) / total * 100
    ax.set_ylim(0, top * 1.35)
    ax.axvspan(0.1, 0.5, color=HIGHLIGHT, alpha=0.14, zorder=0)
    ax.text(0.22, top * 1.32, "우리 구도에서\n같은 손상 크기", ha="center", va="top", fontsize=9.5, color=HIGHLIGHT)
    ax.axvline(2.2, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(2.5, top * 1.32, "중앙값 2.2%", fontsize=9.5, color=INK2, va="top")
    ax.set_xlabel("손상 상자 면적 / 사진 면적 (%, 로그 눈금)")
    ax.set_ylabel("손상 비율 %")
    ax.set_xticks([0.01, 0.1, 1, 10, 100], ["0.01", "0.1", "1", "10", "100"])
    ax.set_title(f"AI Hub 학습 라벨 {total:,}개의 손상 크기", loc="left")
    hbars(axes[1], ["0.5% 미만", "0.5–1%", "1–3%", "3% 이상"], [2.56, 10.59, 15.80, 34.44],
          highlight=(0,), fmt="{:.1f}%")
    axes[1].set_title("2차 최종 모델 재현율 (크기별)", loc="left")
    title(fig, "AI Hub 데이터는 근접 사진: 우리 구도에선 손상이 훨씬 작다",
          "근접 사진의 2% 손상은 차 한 면 전체 사진에서 0.1–0.5% · 40만 장을 학습해도 작은 손상은 거의 못 찾음")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "06-aihub-size")


# 7. 학습 곡선: experiments/results/aihub-train/*-results.csv
def curves():
    runs = [("first", "1차 (n, 512px, 3만 장)", MUTED), ("second", "2차 (s, 640px, 40만 장)", HIGHLIGHT)]
    found = [(n, l, c, list(csv.DictReader(open(RESULTS / "aihub-train" / f"{n}-results.csv", encoding="utf-8"))))
             for n, l, c in runs if (RESULTS / "aihub-train" / f"{n}-results.csv").exists()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.4))
    for n, label, color, rows in found:
        ep = [int(r["epoch"]) for r in rows]
        axes[0].plot(ep, [float(r["train/seg_loss"]) for r in rows], color=color, linewidth=2, marker="o",
                     markersize=6, label=label)
        axes[1].plot(ep, [float(r["metrics/mAP50(M)"]) * 100 for r in rows], color=color, linewidth=2,
                     marker="o", markersize=6, label=label)
        axes[1].annotate(f"{float(rows[-1]['metrics/mAP50(M)']) * 100:.1f}%", (ep[-1], float(rows[-1]["metrics/mAP50(M)"]) * 100),
                         xytext=(6, 0), textcoords="offset points", va="center", fontsize=10, color=INK)
    axes[0].set_title("학습 손실(분할)", loc="left")
    axes[1].set_title("검증 mAP50(마스크) %", loc="left")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel("바퀴(epoch)")
        ax.yaxis.grid(True, color=GRID)
        ax.set_axisbelow(True)
    if len(found) > 1:
        axes[0].legend(frameon=False, fontsize=10)
    sub = "검증 세트는 AI Hub 검증 데이터(1차 전체 25,222장, 2차 고정 5,000장)"
    if len(found) == 1:
        sub += " · 2차 학습 진행 중, 끝나면 이 그림에 더해진다"
    title(fig, "자체 학습 곡선", sub)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "07-training")


# 8. 속도: HANDOFF 12/22 측정(한 쌍, 시연 사진)
def speed():
    fig, ax = plt.subplots(figsize=(9, 2.2))
    labels = ["이 PC CPU", "연구실 GPU(L40S)"]
    vals = [29, 0.3]
    ax.barh([1, 0], vals, color=[MUTED, HIGHLIGHT], height=0.55, edgecolor="white", linewidth=2)
    for yi, v in zip([1, 0], vals):
        ax.text(v + 0.4, yi, f"{v:g}초", va="center", fontsize=11, color=INK)
    ax.set_yticks([1, 0], labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 34)
    ax.set_xlabel("전후 사진 한 쌍 분석 시간(초)")
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    title(fig, "분석 속도: 약 100배 빨라져 촬영 직후 결과를 볼 수 있다",
          "차량 분리 + 정렬 + 손상 후보 + 기존 손상 대조, GPU 메모리 상한 10%")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    save(fig, "08-speed")


if __name__ == "__main__":
    journey()
    background()
    pair_methods()
    detectors()
    bottleneck()
    aihub_size()
    curves()
    speed()
