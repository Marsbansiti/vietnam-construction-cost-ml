"""
Generate reproducible, data-backed PNG charts and an animated explainer GIF
from the verified Vietnam construction cost datasets and ML artifacts.

Outputs (under ../assets/):
  - chart_unit_rates_2026.png
  - chart_model_cv_benchmark.png
  - chart_dls_forecast_2026.png
  - chart_labour_and_materials_2026q1.png
  - chart_companies_breakdown.png
  - project_explainer.gif
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# Cohesive dark-slate visual palette (high contrast, GitHub dark & light friendly inside rounded card frame)
BG = "#0f172a"
CARD = "#1e293b"
GRID = "#334155"
FG = "#f8fafc"
MUTED = "#94a3b8"
ACCENT = "#38bdf8"   # sky-400
GREEN = "#34d399"    # emerald-400
AMBER = "#fbbf24"    # amber-400
CORAL = "#fb7185"    # rose-400
VIOLET = "#a78bfa"   # violet-400
ORANGE = "#fb923c"   # orange-400
SERIES = [ACCENT, GREEN, AMBER, VIOLET, CORAL, ORANGE]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.facecolor": CARD,
    "figure.facecolor": BG,
    "savefig.facecolor": BG,
    "axes.edgecolor": GRID,
    "axes.labelcolor": FG,
    "xtick.color": MUTED,
    "ytick.color": FG,
    "text.color": FG,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "grid.alpha": 0.65,
})


def make_chart_unit_rates() -> Path:
    df = pd.read_csv(ROOT / "ml/artifacts/unit_rate_training_clean.csv", encoding="utf-8-sig")
    groups = [
        ("Permit Dossier\n(Hồ sơ cấp phép)", ["Permit Dossier"]),
        ("Interior Design\n(Thiết kế nội thất)", ["Interior Design"]),
        ("Architecture Design\n(Thiết kế kiến trúc)", ["Architecture Design"]),
        ("Painting & Plastering\n(Sơn nước & tô trát)", ["Trade: Painting", "Trade: Plastering"]),
        ("Demolition & Ceiling\n(Phá dỡ & thạch cao)", ["Trade: Demolition", "Trade: Ceiling"]),
        ("Tiling / Waterproofing\n(Ốp lát & chống thấm)", ["Trade: Tiling", "Trade: Waterproofing"]),
        ("Brickwork & MEP\n(Xây tô & điện nước)", ["Trade: Brickwork", "Trade: MEP"]),
        ("Carpentry / Doors\n(Mộc MDF & cửa Xingfa)", ["Carpentry / Joinery", "Trade: Doors"]),
        ("Rough Construction\n(Thi công phần thô)", ["Rough Construction"]),
        ("Turnkey Renovation\n(Cải tạo trọn gói)", ["Turnkey Renovation"]),
        ("Turnkey New Build\n(Xây nhà trọn gói)", ["Turnkey Construction"]),
        ("Interior Execution\n(Thi công nội thất)", ["Interior Execution (Turnkey)"]),
        ("Commercial Fit-Out\n(Văn phòng / Cafe)", ["Commercial Fit-Out (Office)", "Commercial Fit-Out (Cafe/F&B)", "Commercial Renovation (Office)"]),
    ]

    labels, mins, meds, maxs, counts = [], [], [], [], []
    for lbl, cats in groups:
        sub = df[df["category_group"].isin(cats)]
        if len(sub) == 0:
            continue
        labels.append(lbl)
        mins.append(sub["min_vnd_m2"].min() / 1e3)   # k VND/m2
        meds.append(sub["mid_vnd_m2"].median() / 1e3)
        maxs.append(sub["max_vnd_m2"].max() / 1e3)
        counts.append(len(sub))

    fig, ax = plt.subplots(figsize=(11.5, 6.8), dpi=160)
    y = np.arange(len(labels))

    for i in range(len(labels)):
        color = ACCENT if i < 3 else (VIOLET if i < 8 else (GREEN if i < 12 else AMBER))
        ax.plot([mins[i], maxs[i]], [y[i], y[i]], color=color, linewidth=7, solid_capstyle="round", alpha=0.85, zorder=2)
        ax.scatter(meds[i], y[i], color=FG, s=62, zorder=4, edgecolor=BG, linewidth=1.2)
        txt = f"med {meds[i]:,.0f}k  (n={counts[i]})" if meds[i] < 1000 else f"med {meds[i]/1e3:.2f}M  (n={counts[i]})"
        ax.text(maxs[i] * 1.13, y[i], txt, va="center", ha="left", fontsize=8.5, color=MUTED)

    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlim(20, 95000)
    ax.set_xticks([30, 100, 300, 1000, 3000, 10000, 20000])
    ax.set_xticklabels(["30k", "100k", "300k", "1M", "3M", "10M", "20M"])
    ax.grid(axis="x", linestyle="--", zorder=0)
    ax.set_xlabel("VND per m² (log scale · thang logarit)", fontsize=10, labelpad=8)
    ax.set_title(
        "Vietnam 2026 Market Unit Rates (Min–Max Range & Median)\nĐơn giá thị trường Việt Nam 2026 (Biên độ Min–Max & Trung vị)",
        fontsize=12.5, fontweight="bold", pad=16, loc="left", color=FG
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Legend dots
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=ACCENT, lw=6, label="Design & Permit / Thiết kế"),
        Line2D([0], [0], color=VIOLET, lw=6, label="Itemized Trades / Hạng mục lẻ"),
        Line2D([0], [0], color=GREEN, lw=6, label="Residential Build & Reno / Xây & Cải tạo"),
        Line2D([0], [0], color=AMBER, lw=6, label="Commercial Fit-Out / Thương mại"),
        Line2D([0], [0], marker="o", color="w", mfc=FG, mec=BG, ms=7, lw=0, label="Median / Trung vị"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)
    fig.text(0.015, 0.01, "Source: 22 Vietnamese firms & global advisories (n = 107 comparable m² rows, FX ≈ 25,900 VND/USD).", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.025, 1, 1])
    out = ASSETS / "chart_unit_rates_2026.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_chart_cv_benchmark() -> Path:
    data = json.loads((ROOT / "ml/artifacts/model_evaluation.json").read_text(encoding="utf-8"))
    cv = data["suite_a_unit_rates"]["cv_5fold"]
    items = sorted(cv.items(), key=lambda kv: kv[1]["rmse_log"])
    names = [k for k, _ in items]
    rmses = [v["rmse_log"] for _, v in items]
    mdapes = [v["mdape_pct"] for _, v in items]
    r2s = [v["r2_log"] for _, v in items]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), dpi=160, gridspec_kw={"width_ratios": [1.25, 1]})
    y = np.arange(len(names))[::-1]

    colors = [GREEN if i == 0 else (CORAL if "Dummy" in n else (AMBER if "Baseline" in n else ACCENT)) for i, n in enumerate(names)]
    ax1.barh(y, rmses, color=colors, height=0.62, zorder=3)
    for yi, r in zip(y, rmses):
        ax1.text(r + 0.03, yi, f"{r:.4f}", va="center", fontsize=8.8, color=FG, fontweight="bold" if r == rmses[0] else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels([n + (" ★" if i == 0 else "") for i, n in enumerate(names)], fontsize=9)
    ax1.set_xlim(0, 2.08)
    ax1.grid(axis="x", linestyle="--", zorder=0)
    ax1.set_xlabel("RMSE (log VND/m²) — lower is better / thấp hơn là tốt hơn", fontsize=9)
    ax1.set_title("5-Fold CV Error (RMSE log)", fontsize=11, fontweight="bold", pad=10, loc="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    ax2.barh(y, mdapes, color=colors, height=0.62, zorder=3, alpha=0.92)
    for yi, m, r2 in zip(y, mdapes, r2s):
        ax2.text(m + 1.5, yi, f"{m:.1f}%  (R²={r2:.2f})", va="center", fontsize=8.4, color=FG)
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 118)
    ax2.grid(axis="x", linestyle="--", zorder=0)
    ax2.set_xlabel("Median Abs % Error (MdAPE) — lower is better", fontsize=9)
    ax2.set_title("MdAPE % & R² (log)", fontsize=11, fontweight="bold", pad=10, loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "ML Model Cross-Validation Benchmarks  |  Đánh giá mô hình dự đoán đơn giá (n = 107, 5-Fold CV)",
        fontsize=12.8, fontweight="bold", y=0.98
    )
    fig.text(0.015, 0.012, "Selected: RidgeCV (Tuned L2, α = 0.3162) — beats Category Median Baseline by 25.5% on RMSE_log | LOO-CV R² = 0.917, MdAPE = 24.6%.", fontsize=7.9, color=MUTED)
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    out = ASSETS / "chart_model_cv_benchmark.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_chart_dls_forecast() -> Path:
    df = pd.read_csv(ROOT / "ml/artifacts/dls_forecast_2026.csv", encoding="utf-8-sig")
    picks = [
        ("Budget City Hotels", "3-Stars", "3-Star City Hotel / Khách sạn 3*"),
        ("Office - High Rise", "High-end", "Office High-Rise (High-end) / VP cao cấp"),
        ("Detached Houses & Bungalows (Full Fit-Out)", "High-end", "Detached Villa Full / Biệt thự hoàn thiện"),
        ("Mid Rise", "Middle", "Mid-Rise Residential / Chung cư trung cấp"),
        ("Terraced Houses (Shell & Core)", "High-end", "Terraced Shell & Core / Nhà phố thô"),
        ("Warehouse", "Single story", "Warehouse / Nhà kho"),
    ]
    q_labels = ["2025 Q2", "2025 Q3", "2025 Q4", "2026 Q1", "2026 Q2*", "2026 Q3*", "2026 Q4*"]
    x = np.arange(len(q_labels))

    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=160)
    ax.axvspan(3, 6, color=ACCENT, alpha=0.07, zorder=0)
    ax.axvline(3, color=MUTED, linestyle="--", linewidth=1.2, alpha=0.8, zorder=1)
    ax.text(4.5, 41.0, "Forecast Zone / Dự báo*", ha="center", va="top", fontsize=9.2, color=ACCENT, fontweight="bold")

    for i, (btype, std, label) in enumerate(picks):
        row = df[(df["building_type"] == btype) & (df["standard"].fillna("") == std)]
        if row.empty:
            continue
        r = row.iloc[0]
        vals = [r["2025_Q2"], r["2025_Q3"], r["2025_Q4"], r["2026_Q1"], r["2026_Q2_fcst"], r["2026_Q3_fcst"], r["2026_Q4_fcst"]]
        col = SERIES[i % len(SERIES)]
        ax.plot(x[:4], vals[:4], color=col, linewidth=2.5, marker="o", markersize=5.5, label=f"{label} ({vals[3]:.1f}→{vals[6]:.1f}M)", zorder=3)
        ax.plot(x[3:], vals[3:], color=col, linewidth=2.5, linestyle="--", marker="o", markersize=5.0, zorder=3)
        ax.text(6.08, vals[6], f"{vals[6]:.1f}M", va="center", ha="left", fontsize=8.3, color=col, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(q_labels, fontsize=9.5)
    ax.set_xlim(-0.2, 6.68)
    ax.set_ylim(5, 42.5)
    ax.grid(True, linestyle="--", zorder=0)
    ax.set_ylabel("Million VND / m²  (Triệu VNĐ/m²)", fontsize=10)
    ax.set_title(
        "DLS Institutional Construction Cost Index & 2026 Forecast\nChỉ số chi phí xây dựng DLS Q1 2026 & Dự báo Q2–Q4 2026*",
        fontsize=12.4, fontweight="bold", pad=50, loc="left"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.0, ncol=2)
    fig.text(0.015, 0.012, "Source: DLS Consultant Cost Report 2026Q1 (excl. VAT & contingencies). Avg Q4→Q1 jump: +5.31% | Backtest MAPE: 2.67% (97.33% accuracy) | *Mean-reverting projection.", fontsize=7.8, color=MUTED)
    plt.tight_layout(rect=[0, 0.03, 1, 0.99])
    out = ASSETS / "chart_dls_forecast_2026.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_chart_labour_materials() -> Path:
    df = pd.read_csv(ROOT / "dls_2026q1_labour_and_materials.csv", encoding="utf-8-sig")
    lab = df[df["type"] == "Labour"].copy()
    mat = df[df["type"].isin(["Material", "MEP"])].copy()

    # Parse % change cleanly
    mat["pct"] = mat["change_note"].str.replace("%", "", regex=False).str.replace("+", "", regex=False).astype(float)
    mat_pick = pd.concat([mat.nlargest(8, "pct"), mat.nsmallest(2, "pct")]).drop_duplicates().sort_values("pct")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.6), dpi=160, gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Left: Labour trend Q2 2025 -> Q1 2026 (top 6 trades)
    y = np.arange(len(lab))
    q2 = lab["2025_Q2"].astype(float) / 1e3
    q1 = lab["2026_Q1"].astype(float) / 1e3
    ax1.barh(y - 0.18, q2, height=0.34, color=MUTED, alpha=0.65, label="2025 Q2", zorder=3)
    ax1.barh(y + 0.18, q1, height=0.34, color=ACCENT, label="2026 Q1", zorder=3)
    for yi, a, b in zip(y, q2, q1):
        ax1.text(b + 18, yi + 0.16, f"{b:,.0f}k (+{(b/a-1)*100:.0f}%)", va="center", fontsize=7.6, color=FG)
    ax1.set_yticks(y)
    ax1.set_yticklabels(lab["description"].str.replace(" (incl. Electrician)", "", regex=False).str.replace(" (truck operated as plant)", "", regex=False), fontsize=8.3)
    ax1.set_xlim(0, 1680)
    ax1.grid(axis="x", linestyle="--", zorder=0)
    ax1.set_xlabel("Thousand VND / day  (Nghìn VNĐ/ngày)", fontsize=9)
    ax1.set_title("Private Construction Labour / Nhân công xây dựng", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax1.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=8.2)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right: Material & MEP price changes Q1 2026
    ym = np.arange(len(mat_pick))
    cols = [CORAL if p > 12 else (AMBER if p > 0 else GREEN) for p in mat_pick["pct"]]
    ax2.barh(ym, mat_pick["pct"], color=cols, height=0.62, zorder=3)
    ax2.axvline(0, color=FG, linewidth=0.9, zorder=4)
    for yi, p in zip(ym, mat_pick["pct"]):
        offset = 0.45 if p >= 0 else -0.45
        ha = "left" if p >= 0 else "right"
        ax2.text(p + offset, yi, f"{p:+.1f}%", va="center", ha=ha, fontsize=8.2, color=FG)
    ax2.set_yticks(ym)
    ax2.set_yticklabels(mat_pick["description"].str.replace(" ceiling conceal", "", regex=False).str.slice(0, 32), fontsize=8.2)
    ax2.set_xlim(-13, 24)
    ax2.grid(axis="x", linestyle="--", zorder=0)
    ax2.set_xlabel("Price Change % (Q1 2026 reported) / Biến động giá %", fontsize=9)
    ax2.set_title("Materials & MEP / Biến động vật tư & MEP", fontsize=10.2, fontweight="bold", pad=10, loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        "Vietnam Q1 2026 Labour & Material Cost Inflation  |  Lạm phát nhân công & vật tư Q1 2026",
        fontsize=12.6, fontweight="bold", y=0.98
    )
    fig.text(0.015, 0.012, "Source: DLS Consultant Quarterly Cost Report 2026Q1 (surveyed Hanoi & HCMC, excl. VAT).", fontsize=7.9, color=MUTED)
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    out = ASSETS / "chart_labour_and_materials_2026q1.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def make_chart_companies() -> Path:
    df = pd.read_csv(ROOT / "vietnam_websites_discovered.csv", encoding="utf-8-sig")
    cats = df["category"].value_counts().head(8)[::-1]
    cities_raw = Counter()
    for s in df["city_region"].fillna(""):
        for part in [p.strip() for p in str(s).split(";") if p.strip()]:
            if "unspecified" in part.lower():
                continue
            cities_raw[part] += 1
    top_cities = cities_raw.most_common(7)[::-1]
    pricing_yes = int((df["has_pricing_signal"] == "Yes").sum())
    total = len(df)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.35, 1]})

    y1 = np.arange(len(cats))
    ax1.barh(y1, cats.values, color=ACCENT, height=0.62, zorder=3)
    for yi, v in zip(y1, cats.values):
        ax1.text(v + 1.5, yi, str(v), va="center", fontsize=8.6, color=FG)
    ax1.set_yticks(y1)
    ax1.set_yticklabels(cats.index, fontsize=8.4)
    ax1.set_xlim(0, max(cats.values) * 1.18)
    ax1.grid(axis="x", linestyle="--", zorder=0)
    ax1.set_xlabel("Unique Domains / Số tên miền duy nhất", fontsize=9)
    ax1.set_title("Top AEC Categories / Phân loại website", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    y2 = np.arange(len(top_cities))
    ax2.barh(y2, [v for _, v in top_cities], color=GREEN, height=0.62, zorder=3)
    for yi, (_, v) in zip(y2, top_cities):
        ax2.text(v + 2, yi, str(v), va="center", fontsize=8.6, color=FG)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([k for k, _ in top_cities], fontsize=8.8)
    ax2.set_xlim(0, max(v for _, v in top_cities) * 1.2)
    ax2.grid(axis="x", linestyle="--", zorder=0)
    ax2.set_xlabel("Mentions in Domain Metadata / Số lần xuất hiện", fontsize=9)
    ax2.set_title("Cities & Regions / Khu vực chính", fontsize=10.8, fontweight="bold", pad=10, loc="left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle(
        f"Discovered Vietnamese AEC Landscape: {total} Unique Domains ({pricing_yes} with Pricing Pages) + 274 Named Firms",
        fontsize=12.0, fontweight="bold", y=0.98
    )
    fig.text(0.015, 0.012, "Source: 23 targeted web searches (956 unique URLs) + Trang Vàng Việt Nam directory extraction.", fontsize=7.9, color=MUTED)
    plt.tight_layout(rect=[0, 0.035, 1, 0.93])
    out = ASSETS / "chart_companies_breakdown.png"
    plt.savefig(out)
    plt.close(fig)
    return out


def _draw_rounded(draw: ImageDraw.ImageDraw, xy, radius, fill, outline=None, width=1):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def make_explainer_gif() -> Path:
    W, H = 1000, 560
    f_kicker = ImageFont.truetype(FONT_BOLD, 16)
    f_title = ImageFont.truetype(FONT_BOLD, 34)
    f_sub = ImageFont.truetype(FONT_REG, 19)
    f_big = ImageFont.truetype(FONT_BOLD, 42)
    f_card_t = ImageFont.truetype(FONT_BOLD, 16)
    f_body = ImageFont.truetype(FONT_REG, 16)
    f_small = ImageFont.truetype(FONT_REG, 14)

    def base_canvas(step_idx: int, total_steps: int, kicker: str, title: str, sub: str, prog: float) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        # Top subtle accent bar
        d.rectangle([0, 0, W, 6], fill=ACCENT)
        # Outer card glow border
        _draw_rounded(d, [28, 28, W - 28, H - 40], 18, fill=BG, outline=GRID, width=2)
        d.text((62, 54), kicker.upper(), font=f_kicker, fill=ACCENT)
        d.text((62, 82), title, font=f_title, fill=FG)
        d.text((62, 128), sub, font=f_sub, fill=MUTED)
        # Footer step dots & progress bar
        d.rectangle([62, H - 64, W - 62, H - 58], fill=GRID)
        bar_w = int((W - 124) * ((step_idx + prog) / total_steps))
        d.rectangle([62, H - 64, 62 + bar_w, H - 58], fill=GREEN)
        d.text((62, H - 90), "github.com/Marsbansiti/vietnam-construction-cost-ml", font=f_small, fill=MUTED)
        d.text((W - 160, H - 90), f"Slide {step_idx + 1} / {total_steps}", font=f_small, fill=MUTED)
        return img, d

    def scene_1(t: float) -> Image.Image:
        img, d = base_canvas(
            0, 5,
            "01 · Overview / Tổng quan dự án",
            "Vietnam Construction Cost ML",
            "Real 2026 pricing data · Dữ liệu giá thực tế & Dự đoán chi phí ML",
            t,
        )
        cards = [
            ("410", "Unique Domains", "204 with pricing pages", ACCENT),
            ("274", "Named Firms", "Trang Vàng Việt Nam", GREEN),
            ("113", "Verified Rates", "22 firms & advisories", AMBER),
            ("0.919", "CV R² (log)", "RidgeCV · 5-Fold CV", VIOLET),
        ]
        cw = 202
        gap = 20
        sx = 62
        for i, (num, l1, l2, col) in enumerate(cards):
            reveal = min(1.0, max(0.0, (t * 2.2) - i * 0.22))
            if reveal <= 0:
                continue
            x0 = sx + i * (cw + gap)
            y0 = int(215 + (1 - reveal) * 28)
            _draw_rounded(d, [x0, y0, x0 + cw, y0 + 185], 14, fill=CARD, outline=col, width=2)
            d.text((x0 + 20, y0 + 26), num, font=f_big, fill=col)
            d.text((x0 + 20, y0 + 96), l1, font=f_card_t, fill=FG)
            d.text((x0 + 20, y0 + 128), l2, font=f_small, fill=MUTED)
        d.text((62, 428), "Architecture · Interior Design · Home Renovation · Commercial Fit-Out · Institutional Q1 2026", font=f_body, fill=FG)
        return img

    def scene_2(t: float) -> Image.Image:
        img, d = base_canvas(
            1, 5,
            "02 · Market Benchmarks / Mặt bằng giá 2026",
            "Published Unit Rates (VND / m²)",
            "Khung đơn giá thiết kế, thi công, cải tạo & hoàn thiện nội thất",
            t,
        )
        bars = [
            ("Architecture Design / Thiết kế kiến trúc", 0.08, 0.50, "80k – 500k", ACCENT),
            ("Interior Design / Thiết kế nội thất", 0.12, 0.65, "120k – 650k", ACCENT),
            ("Rough Build / Thi công phần thô", 3.35, 4.30, "3.35M – 4.30M", GREEN),
            ("Turnkey Renovation / Cải tạo trọn gói", 2.40, 7.00, "2.40M – 7.00M", VIOLET),
            ("Turnkey New Build / Xây nhà trọn gói", 4.55, 9.80, "4.55M – 9.80M+", GREEN),
            ("Office Fit-Out / Nội thất văn phòng", 4.00, 12.00, "4.00M – 12.0M", AMBER),
        ]
        max_v = 13.0
        bx0 = 420
        bw = 385
        for i, (lbl, lo, hi, txt, col) in enumerate(bars):
            y0 = 192 + i * 44
            d.text((62, y0 + 4), lbl, font=f_body, fill=FG)
            _draw_rounded(d, [bx0, y0 + 6, bx0 + bw, y0 + 24], 8, fill=CARD)
            anim = min(1.0, max(0.0, t * 2.0 - i * 0.12))
            px0 = bx0 + int((lo / max_v) * bw * anim)
            px1 = bx0 + int((hi / max_v) * bw * anim)
            if px1 - px0 < 10:
                px1 = px0 + 10
            _draw_rounded(d, [px0, y0 + 6, px1, y0 + 24], 8, fill=col)
            if anim > 0.65:
                d.text((bx0 + bw + 14, y0 + 4), txt, font=f_small, fill=col)
        return img

    def scene_3(t: float) -> Image.Image:
        img, d = base_canvas(
            2, 5,
            "03 · ML Evaluation / Đánh giá mô hình ML",
            "Honest 5-Fold Cross-Validation Results",
            "RidgeCV beats baseline by 25.5% on RMSE (log) · Không overfitting",
            t,
        )
        models = [
            ("RidgeCV (Tuned L2) ★", 0.4609, "R²=0.919 · MdAPE 24.8%", GREEN),
            ("GradientBoosting", 0.5022, "R²=0.904 · MdAPE 22.0%", ACCENT),
            ("RandomForest", 0.5172, "R²=0.898 · MdAPE 23.5%", ACCENT),
            ("Category Median Baseline", 0.6190, "R²=0.854 · MdAPE 29.4%", AMBER),
            ("Dummy (Global Median)", 1.7890, "R²=-0.224 · MdAPE 87.1%", CORAL),
        ]
        bx0 = 330
        bw = 400
        max_e = 1.9
        for i, (nm, err, note, col) in enumerate(models):
            y0 = 195 + i * 50
            d.text((62, y0 + 4), nm, font=f_body, fill=FG if i == 0 else MUTED)
            _draw_rounded(d, [bx0, y0 + 6, bx0 + bw, y0 + 28], 7, fill=CARD)
            anim = min(1.0, max(0.0, t * 2.0 - i * 0.14))
            px1 = bx0 + max(8, int((err / max_e) * bw * anim))
            _draw_rounded(d, [bx0, y0 + 6, px1, y0 + 28], 7, fill=col)
            if anim > 0.6:
                d.text((bx0 + bw + 14, y0 + 5), f"{err:.4f}  ({note})", font=f_small, fill=col)
        return img

    def scene_4(t: float) -> Image.Image:
        img, d = base_canvas(
            3, 5,
            "04 · Forecast / Dự báo chi phí DLS 2026",
            "Cost Escalation: +5.31% Q1 Shock",
            "Backtest MAPE = 2.67% (97.33% accuracy) on unseen 2026 Q1",
            t,
        )
        # Mini plotted line chart on dark card
        _draw_rounded(d, [62, 185, 650, 440], 14, fill=CARD, outline=GRID, width=1)
        px0, py0, pw, ph = 115, 225, 490, 175
        qs = ["25Q2", "25Q3", "25Q4", "26Q1", "26Q2*", "26Q3*", "26Q4*"]
        for g in range(4):
            gy = py0 + int(g / 3 * ph)
            d.line([px0, gy, px0 + pw, gy], fill=GRID, width=1)
        # Forecast shading
        fx = px0 + int(3 / 6 * pw)
        d.rectangle([fx, py0, px0 + pw, py0 + ph], fill="#172554")
        d.line([fx, py0, fx, py0 + ph], fill=ACCENT, width=2)
        for i, ql in enumerate(qs):
            qx = px0 + int(i / 6 * pw)
            d.text((qx - 18, py0 + ph + 10), ql, font=f_small, fill=MUTED)

        series = [
            ([15.81, 15.83, 16.20, 17.07, 17.49, 17.91, 18.33], GREEN, "Mid-Rise Res: 17.1→18.3M"),
            ([22.44, 22.40, 22.94, 24.10, 24.68, 25.28, 25.88], ACCENT, "Villa Full: 24.1→25.9M"),
            ([26.36, 26.43, 27.09, 28.60, 29.35, 30.10, 30.86], AMBER, "Office Grade A: 28.6→30.9M"),
        ]
        min_v, max_v = 14.0, 33.0
        n_pts = max(2, int(2 + t * 5.2))
        n_pts = min(7, n_pts)
        for vals, col, _ in series:
            pts = [(px0 + int(i / 6 * pw), py0 + int((1 - (vals[i] - min_v) / (max_v - min_v)) * ph)) for i in range(n_pts)]
            d.line(pts, fill=col, width=4)
            for p in pts:
                d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=col)

        # Right KPI summary card
        _draw_rounded(d, [675, 185, W - 62, 440], 14, fill=CARD, outline=ACCENT, width=2)
        d.text((698, 208), "KEY METRICS", font=f_kicker, fill=ACCENT)
        d.text((698, 240), "+5.31%", font=f_big, fill=CORAL)
        d.text((698, 290), "Q4 2025 → Q1 2026 jump", font=f_small, fill=MUTED)
        d.text((698, 328), "+7.8%", font=f_big, fill=AMBER)
        d.text((698, 378), "Projected Q1 → Q4 2026*", font=f_small, fill=MUTED)
        d.text((698, 406), "97.33% Q1 holdout acc.", font=f_small, fill=GREEN)
        return img

    def scene_5(t: float) -> Image.Image:
        img, d = base_canvas(
            4, 5,
            "05 · Architecture / Quy trình & Công cụ",
            "End-to-End Reproducible Pipeline",
            "Docker Harvester → Verified CSVs → scikit-learn ML → Web Dashboard",
            t,
        )
        steps = [
            ("1. Harvest", "search_docker_harvester/", "SearXNG + 45 dorks\nTrang Vàng pagination", ACCENT),
            ("2. Datasets", "*.csv (UTF-8 BOM)", "410 domains · 274 firms\n113 rates · DLS Q1 2026", GREEN),
            ("3. ML Models", "ml/train_cost_models.py", "RidgeCV + 80% Conformal\nCLI: predict_cost.py", VIOLET),
            ("4. Dashboard", "dashboard/index.html", "Live JS inference\nBenchmarks & forecasts", AMBER),
        ]
        cw = 198
        gap = 28
        sx = 62
        for i, (head, path, desc, col) in enumerate(steps):
            reveal = min(1.0, max(0.0, t * 2.2 - i * 0.2))
            if reveal <= 0:
                continue
            x0 = sx + i * (cw + gap)
            y0 = 210
            _draw_rounded(d, [x0, y0, x0 + cw, y0 + 190], 14, fill=CARD, outline=col, width=2)
            d.text((x0 + 16, y0 + 20), head, font=f_card_t, fill=col)
            d.text((x0 + 16, y0 + 54), path, font=f_small, fill=FG)
            d.multiline_text((x0 + 16, y0 + 96), desc, font=f_small, fill=MUTED, spacing=6)
            if i < 3:
                ax = x0 + cw + 4
                ay = y0 + 95
                d.polygon([(ax, ay - 8), (ax + 16, ay), (ax, ay + 8)], fill=MUTED)
        d.text((62, 428), "Ready to run:  docker compose up --build   |   python ml/predict_cost.py --area 180", font=f_body, fill=GREEN)
        return img

    scenes = [scene_1, scene_2, scene_3, scene_4, scene_5]
    frames = []
    durations = []
    for fn in scenes:
        # 8 animated frames + 6 hold frames per scene = 70 frames total (~14s loop)
        for k in range(8):
            frames.append(fn(k / 7.0).quantize(colors=128))
            durations.append(120)
        final = fn(1.0).quantize(colors=128)
        for _ in range(5):
            frames.append(final)
            durations.append(420)

    out = ASSETS / "project_explainer.gif"
    frames[0].save(
        out,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return out


def main() -> None:
    outputs = [
        make_chart_unit_rates(),
        make_chart_cv_benchmark(),
        make_chart_dls_forecast(),
        make_chart_labour_materials(),
        make_chart_companies(),
        make_explainer_gif(),
    ]
    for p in outputs:
        print(f"Generated {p.relative_to(ROOT)} ({p.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
