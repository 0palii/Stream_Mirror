"""
plot_thesis.py — 从 frame_log.csv 生成毕业论文两张图表

使用方法：
  1. 先用 TEMPORAL_ALPHA=0.15 运行约 60 秒，保存 frame_log.csv → 重命名为 frame_log_smooth.csv
  2. 将 stream_app.py 中 TEMPORAL_ALPHA 改为 0.0，再运行约 60 秒 → 保存为 frame_log_nosmooth.csv
  3. 运行本脚本：
       E:\anaconda\python.exe H:\streamproject2\plot_thesis.py
  输出：
       H:\streamproject2\fig_temporal.png   ← 图 5-2：帧间差异对比
       H:\streamproject2\fig_fps.png        ← 图 5-4：FPS 随时间变化

若只有一个 CSV 文件，脚本也能单独画图。
"""

import csv
import os
import matplotlib
matplotlib.use("Agg")   # 无 GUI 模式
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── 文件路径 ────────────────────────────────────────────────────────────────────
SMOOTH_CSV   = "H:/streamproject2/frame_log_smooth.csv"
NOSMOOTH_CSV = "H:/streamproject2/frame_log_nosmooth.csv"
OUT_TEMPORAL = "H:/streamproject2/fig_temporal.png"
OUT_FPS      = "H:/streamproject2/fig_fps.png"


def load_csv(path):
    """读取 CSV，返回各列的 list。"""
    rows = {"t": [], "frame_diff": [], "smoothed": [], "fps": [], "event": []}
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows["t"].append(float(row["t"]))
            rows["frame_diff"].append(float(row["frame_diff"]))
            rows["smoothed"].append(int(row["smoothed"]))
            rows["fps"].append(float(row["fps"]))
            rows["event"].append(row["event"])
    return rows


def moving_avg(data, window=5):
    """简单移动平均，平滑曲线。"""
    result = []
    for i in range(len(data)):
        lo = max(0, i - window // 2)
        hi = min(len(data), i + window // 2 + 1)
        result.append(sum(data[lo:hi]) / (hi - lo))
    return result


# ── 图 5-2：帧间差异对比 ────────────────────────────────────────────────────────
def plot_temporal():
    has_smooth   = os.path.exists(SMOOTH_CSV)
    has_nosmooth = os.path.exists(NOSMOOTH_CSV)

    if not has_smooth and not has_nosmooth:
        print(f"[plot_temporal] 找不到 CSV 文件，跳过。\n  期望：{SMOOTH_CSV}\n  或：{NOSMOOTH_CSV}")
        return

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlabel("帧序号 / Frame Index", fontsize=12)
    ax.set_ylabel("帧间平均像素差 / Mean Pixel Diff", fontsize=12)
    ax.set_title("图 5-2  时域平滑开启 vs. 关闭的帧间差异对比", fontsize=13)

    if has_nosmooth:
        d = load_csv(NOSMOOTH_CSV)
        diffs = moving_avg(d["frame_diff"], window=7)
        ax.plot(range(len(diffs)), diffs,
                color="#e05252", linewidth=1.2, alpha=0.85,
                label="无时域平滑（α = 0）")

    if has_smooth:
        d = load_csv(SMOOTH_CSV)
        diffs = moving_avg(d["frame_diff"], window=7)
        ax.plot(range(len(diffs)), diffs,
                color="#5288e0", linewidth=1.2, alpha=0.85,
                label="时域平滑（α = 0.15）")

    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_TEMPORAL, dpi=150)
    plt.close()
    print(f"[plot_temporal] 已保存 → {OUT_TEMPORAL}")


# ── 图 5-4：FPS 随时间变化 ───────────────────────────────────────────────────────
def plot_fps():
    # 优先使用 smooth 版（含模型切换事件），没有就用 nosmooth
    csv_path = SMOOTH_CSV if os.path.exists(SMOOTH_CSV) else (
               NOSMOOTH_CSV if os.path.exists(NOSMOOTH_CSV) else None)
    if csv_path is None:
        print("[plot_fps] 找不到 CSV 文件，跳过。")
        return

    d = load_csv(csv_path)
    fps_smooth = moving_avg(d["fps"], window=15)

    # 收集模型切换时刻
    switch_starts = [d["t"][i] for i, ev in enumerate(d["event"]) if ev == "model_switch_start"]
    switch_ends   = [d["t"][i] for i, ev in enumerate(d["event"]) if ev == "model_switch_end"]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(d["t"], fps_smooth,
            color="#5288e0", linewidth=1.4, label="FPS（移动平均）")

    # 标注切换区间
    for i, ts in enumerate(switch_starts):
        te = switch_ends[i] if i < len(switch_ends) else (ts + 15)
        ax.axvspan(ts, te, color="#f5a623", alpha=0.25,
                   label="模型切换" if i == 0 else None)
        ax.axvline(ts, color="#e07820", linewidth=1.0, linestyle="--")

    ax.set_xlabel("时间 / Time (s)", fontsize=12)
    ax.set_ylabel("帧率 / FPS", fontsize=12)
    ax.set_title("图 5-4  系统帧率随时间变化（含模型切换时刻标注）", fontsize=13)
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.legend(fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(OUT_FPS, dpi=150)
    plt.close()
    print(f"[plot_fps] 已保存 → {OUT_FPS}")


if __name__ == "__main__":
    plot_temporal()
    plot_fps()
    print("完成。")
