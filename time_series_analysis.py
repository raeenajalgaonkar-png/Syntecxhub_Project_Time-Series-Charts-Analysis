"""
=============================================================
  Time Series & Category Charts Analysis
  Author: Data Analyst | Python Developer
  Description: Full pipeline — data simulation, time series
               analysis, category comparison, and chart export.
=============================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
import os
import warnings

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
OUTPUT_DIR = "charts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Consistent color palette
PALETTE = {
    "Electronics":  "#4361EE",
    "Clothing":     "#F72585",
    "Furniture":    "#7209B7",
    "Groceries":    "#3A0CA3",
    "Sports":       "#4CC9F0",
}
LINE_COLOR  = "#4361EE"
ACCENT      = "#F72585"
BG_COLOR    = "#F8F9FC"
GRID_COLOR  = "#E2E6F0"

# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────
def generate_dataset(n_rows: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Simulate a realistic retail sales dataset with:
      - 500 transactions spread over 2 years
      - 5 product categories
      - Seasonal uplift (Q4 holiday bump)
    """
    np.random.seed(seed)

    categories = list(PALETTE.keys())

    # Random dates across 2 years
    start = pd.Timestamp("2023-01-01")
    end   = pd.Timestamp("2024-12-31")
    days  = (end - start).days
    dates = [start + pd.Timedelta(days=int(d)) for d in np.random.randint(0, days, n_rows)]

    # Base sales per category
    base_sales = {
        "Electronics": 500,
        "Clothing":    200,
        "Furniture":   350,
        "Groceries":   120,
        "Sports":      180,
    }
    cats = np.random.choice(categories, size=n_rows)

    sales = []
    for i, cat in enumerate(cats):
        base  = base_sales[cat]
        noise = np.random.normal(0, base * 0.2)
        # Q4 seasonal boost
        month = dates[i].month
        seasonal = 1.4 if month in [11, 12] else (1.1 if month in [6, 7] else 1.0)
        sales.append(max(10, round((base + noise) * seasonal, 2)))

    df = pd.DataFrame({"Date": dates, "Sales": sales, "Category": cats})
    return df


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Convert types, sort, and add time-period columns."""
    df = df.copy()
    df["Date"]    = pd.to_datetime(df["Date"])           # Ensure datetime dtype
    df            = df.sort_values("Date").reset_index(drop=True)
    df["Month"]   = df["Date"].dt.to_period("M")         # e.g. 2023-01
    df["Quarter"] = df["Date"].dt.to_period("Q")         # e.g. 2023Q1
    df["Year"]    = df["Date"].dt.year
    print(f"✔  Dataset loaded  — {len(df):,} rows | {df['Date'].min().date()} → {df['Date'].max().date()}")
    print(df.head(3).to_string(index=False))
    print()
    return df


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _style_axes(ax, title: str, xlabel: str, ylabel: str):
    """Apply consistent styling to any Axes object."""
    ax.set_title(title, fontsize=15, fontweight="bold", pad=14, color="#1A1A2E")
    ax.set_xlabel(xlabel, fontsize=11, color="#444")
    ax.set_ylabel(ylabel, fontsize=11, color="#444")
    ax.set_facecolor(BG_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linewidth=0.8, linestyle="--")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.5, linestyle=":")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#CCCCCC")
    ax.tick_params(colors="#555", labelsize=9)


def _save(fig, filename: str):
    """Save figure to the output directory."""
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"   💾  Saved → {path}")


# ─────────────────────────────────────────────
# 3. TIME SERIES CHARTS
# ─────────────────────────────────────────────
def plot_raw_sales(df: pd.DataFrame):
    """
    Chart 1 — Raw daily sales scatter + 30-day rolling average.
    WHY LINE/SCATTER: Ideal for continuous time-ordered data; reveals
    short-term volatility alongside the underlying trend.
    """
    daily = df.groupby("Date")["Sales"].sum().reset_index()
    daily["Rolling30"] = daily["Sales"].rolling(30, center=True).mean()

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(BG_COLOR)

    ax.scatter(daily["Date"], daily["Sales"],
               color=LINE_COLOR, alpha=0.25, s=10, label="Daily Sales")
    ax.plot(daily["Date"], daily["Rolling30"],
            color=ACCENT, linewidth=2.2, label="30-Day Rolling Avg")

    _style_axes(ax, "Daily Sales with 30-Day Rolling Average",
                "Date", "Total Sales (₹)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b '%y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    plt.xticks(rotation=30, ha="right")
    ax.legend(framealpha=0.9, fontsize=9)
    fig.tight_layout()
    _save(fig, "01_daily_sales_trend.png")


def plot_monthly_sales(df: pd.DataFrame):
    """
    Chart 2 — Monthly aggregated sales line chart.
    WHY: Smooths daily noise; makes seasonal peaks clearly visible.
    FORMATTING: MonthLocator + DateFormatter keeps x-axis readable.
    """
    monthly = (df.groupby("Month")["Sales"]
                 .sum()
                 .reset_index())
    monthly["MonthDT"] = monthly["Month"].dt.to_timestamp()

    fig, ax = plt.subplots(figsize=(13, 5))
    fig.patch.set_facecolor(BG_COLOR)

    ax.fill_between(monthly["MonthDT"], monthly["Sales"],
                    alpha=0.12, color=LINE_COLOR)
    ax.plot(monthly["MonthDT"], monthly["Sales"],
            color=LINE_COLOR, linewidth=2.4, marker="o",
            markersize=5, markerfacecolor=ACCENT, markeredgewidth=0,
            label="Monthly Sales")

    # Annotate peak month
    peak_idx = monthly["Sales"].idxmax()
    ax.annotate(
        f"Peak\n₹{monthly.loc[peak_idx,'Sales']:,.0f}",
        xy=(monthly.loc[peak_idx, "MonthDT"], monthly.loc[peak_idx, "Sales"]),
        xytext=(20, 12), textcoords="offset points",
        fontsize=8, color=ACCENT,
        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2),
    )

    _style_axes(ax, "Monthly Sales Trend (2023–2024)", "Month", "Total Sales (₹)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, "02_monthly_sales_trend.png")


def plot_quarterly_sales(df: pd.DataFrame):
    """
    Chart 3 — Quarterly aggregated sales line chart.
    WHY: Quarter-level view is the standard business reporting cadence;
    it balances granularity with strategic clarity.
    """
    quarterly = (df.groupby("Quarter")["Sales"]
                   .sum()
                   .reset_index())
    quarterly["QuarterDT"] = quarterly["Quarter"].dt.to_timestamp()
    labels = quarterly["Quarter"].astype(str).tolist()

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)

    ax.fill_between(range(len(quarterly)), quarterly["Sales"],
                    alpha=0.10, color=LINE_COLOR)
    ax.plot(range(len(quarterly)), quarterly["Sales"],
            color=LINE_COLOR, linewidth=2.6, marker="D",
            markersize=7, markerfacecolor=ACCENT, markeredgewidth=0)

    # Label each point with the value
    for i, (_, row) in enumerate(quarterly.iterrows()):
        ax.text(i, row["Sales"] + quarterly["Sales"].max() * 0.01,
                f"₹{row['Sales']:,.0f}", ha="center", va="bottom",
                fontsize=8, color="#333")

    ax.set_xticks(range(len(quarterly)))
    ax.set_xticklabels(labels, fontsize=9)
    _style_axes(ax, "Quarterly Sales Trend (2023–2024)",
                "Quarter", "Total Sales (₹)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    _save(fig, "03_quarterly_sales_trend.png")


# ─────────────────────────────────────────────
# 4. CATEGORY CHARTS
# ─────────────────────────────────────────────
def plot_category_bar(df: pd.DataFrame):
    """
    Chart 4 — Horizontal bar chart: total sales per category.
    WHY BAR CHART: Best for comparing discrete, named groups side-by-side.
    Horizontal orientation gives more room for category labels.
    """
    cat_sales = (df.groupby("Category")["Sales"]
                   .sum()
                   .sort_values(ascending=True)
                   .reset_index())
    colors = [PALETTE[c] for c in cat_sales["Category"]]

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(BG_COLOR)

    bars = ax.barh(cat_sales["Category"], cat_sales["Sales"],
                   color=colors, edgecolor="white", height=0.55)

    # Value labels at end of bars
    for bar in bars:
        w = bar.get_width()
        ax.text(w + cat_sales["Sales"].max() * 0.008,
                bar.get_y() + bar.get_height() / 2,
                f"₹{w:,.0f}", va="center", fontsize=9, color="#333")

    _style_axes(ax, "Total Sales by Category", "Total Sales (₹)", "Category")
    ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8, linestyle="--")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, cat_sales["Sales"].max() * 1.15)
    fig.tight_layout()
    _save(fig, "04_category_bar_chart.png")


def plot_category_pie(df: pd.DataFrame):
    """
    Chart 5 — Donut-style pie chart: category share (%).
    WHY PIE CHART: Communicates part-to-whole relationships instantly;
    ideal for showing percentage contribution of each category to total revenue.
    Donut variant adds visual clarity by reducing inner clutter.
    """
    cat_sales = (df.groupby("Category")["Sales"]
                   .sum()
                   .sort_values(ascending=False))
    colors = [PALETTE[c] for c in cat_sales.index]

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(BG_COLOR)

    wedges, texts, autotexts = ax.pie(
        cat_sales.values,
        labels=None,
        autopct="%1.1f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.78,
        wedgeprops=dict(width=0.55, edgecolor="white", linewidth=2),
    )
    for at in autotexts:
        at.set_fontsize(11)
        at.set_color("white")
        at.set_fontweight("bold")

    # Centre label
    ax.text(0, 0, "Sales\nShare", ha="center", va="center",
            fontsize=13, fontweight="bold", color="#1A1A2E")

    ax.legend(wedges, cat_sales.index,
              title="Category", loc="lower center",
              bbox_to_anchor=(0.5, -0.08), ncol=3,
              fontsize=10, framealpha=0.8)
    ax.set_title("Category-Wise Sales Distribution",
                 fontsize=15, fontweight="bold", pad=18, color="#1A1A2E")
    fig.tight_layout()
    _save(fig, "05_category_pie_chart.png")


# ─────────────────────────────────────────────
# 5. BONUS: GROUPED BAR (Category × Year)
# ─────────────────────────────────────────────
def plot_category_yearly_grouped(df: pd.DataFrame):
    """
    Chart 6 — Grouped bar chart: category sales split by year.
    WHY: Adds a temporal dimension to category comparison —
    quickly shows which categories grew or declined YoY.
    """
    pivot = (df.groupby(["Year", "Category"])["Sales"]
               .sum()
               .unstack("Category"))

    x = np.arange(len(pivot.index))
    width = 0.15
    n_cats = len(pivot.columns)
    offsets = np.linspace(-(n_cats - 1) * width / 2,
                          (n_cats - 1) * width / 2, n_cats)

    fig, ax = plt.subplots(figsize=(11, 5))
    fig.patch.set_facecolor(BG_COLOR)

    for offset, cat in zip(offsets, pivot.columns):
        ax.bar(x + offset, pivot[cat],
               width=width * 0.9,
               color=PALETTE[cat],
               label=cat, edgecolor="white")

    ax.set_xticks(x)
    ax.set_xticklabels(pivot.index.astype(str))
    _style_axes(ax, "Category Sales by Year", "Year", "Total Sales (₹)")
    ax.legend(title="Category", fontsize=9, framealpha=0.9)
    fig.tight_layout()
    _save(fig, "06_category_yearly_grouped.png")


# ─────────────────────────────────────────────
# 6. SUMMARY REPORT
# ─────────────────────────────────────────────
def generate_summary(df: pd.DataFrame) -> str:
    """Compute KPIs and write a concise text summary."""
    total_sales    = df["Sales"].sum()
    avg_monthly    = df.groupby("Month")["Sales"].sum().mean()
    best_month     = df.groupby("Month")["Sales"].sum().idxmax()
    best_quarter   = df.groupby("Quarter")["Sales"].sum().idxmax()
    cat_totals     = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
    best_cat       = cat_totals.index[0]
    worst_cat      = cat_totals.index[-1]
    yoy            = df.groupby("Year")["Sales"].sum()
    yoy_change     = ((yoy.iloc[1] - yoy.iloc[0]) / yoy.iloc[0] * 100) if len(yoy) == 2 else None

    lines = [
        "=" * 62,
        "  TIME SERIES & CATEGORY ANALYSIS — SUMMARY REPORT",
        "=" * 62,
        "",
        "── OVERALL METRICS ──────────────────────────────────────",
        f"  Total Revenue         : ₹{total_sales:>12,.2f}",
        f"  Avg Monthly Revenue   : ₹{avg_monthly:>12,.2f}",
        f"  Best Month            : {best_month}",
        f"  Best Quarter          : {best_quarter}",
        "",
        "── CATEGORY BREAKDOWN ───────────────────────────────────",
    ]
    for cat, val in cat_totals.items():
        pct = val / total_sales * 100
        lines.append(f"  {cat:<14}: ₹{val:>10,.2f}  ({pct:.1f}%)")

    lines += [
        "",
        "── KEY INSIGHTS ─────────────────────────────────────────",
        f"  • Best-performing category   : {best_cat} "
        f"(₹{cat_totals[best_cat]:,.0f})",
        f"  • Lowest-performing category : {worst_cat} "
        f"(₹{cat_totals[worst_cat]:,.0f})",
        f"  • Seasonal pattern   : Q4 (Nov–Dec) shows a clear sales"
        f" spike driven by holiday shopping.",
        f"  • Mid-year uplift    : A secondary peak is visible in "
        f"Jun–Jul (summer demand).",
    ]
    if yoy_change is not None:
        direction = "grew" if yoy_change >= 0 else "declined"
        lines.append(
            f"  • YoY change         : Revenue {direction} by "
            f"{abs(yoy_change):.1f}% from {yoy.index[0]} to {yoy.index[1]}."
        )
    lines += [
        "",
        "── CHART RATIONALE ──────────────────────────────────────",
        "  Line Chart   — Used for time series; reveals trends,",
        "                 seasonality, and momentum over time.",
        "  Bar Chart    — Used for category comparison; ranks",
        "                 discrete groups with clear visual length.",
        "  Pie/Donut    — Used for proportion; communicates each",
        "                 category's share of total revenue at a",
        "                 glance.",
        "  Grouped Bar  — Combines category + year dimensions to",
        "                 highlight YoY growth or decline per group.",
        "",
        "── FORMATTING CHOICES ───────────────────────────────────",
        "  • Consistent #4361EE (blue) / #F72585 (pink) palette",
        "    for brand coherence across all charts.",
        "  • Date axes formatted as 'Mon YYYY' to avoid clutter.",
        "  • Value annotations on bars and line peaks for quick",
        "    reading without hovering over the chart.",
        "  • Donut centre label reduces visual noise vs solid pie.",
        "  • Light grey gridlines on background (#F8F9FC) ensure",
        "    charts are presentation-ready without being harsh.",
        "=" * 62,
    ]
    return "\n".join(lines)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("\n🚀  Starting Time Series & Category Charts Analysis\n")

    # 1. Generate & preprocess data
    df  = generate_dataset(n_rows=500)
    df  = preprocess(df)

    print("📊  Generating charts …\n")

    # 2. Time series charts
    plot_raw_sales(df)
    plot_monthly_sales(df)
    plot_quarterly_sales(df)

    # 3. Category charts
    plot_category_bar(df)
    plot_category_pie(df)

    # 4. Bonus grouped chart
    plot_category_yearly_grouped(df)

    # 5. Summary
    summary = generate_summary(df)
    print("\n" + summary)

    summary_path = os.path.join(OUTPUT_DIR, "summary_report.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"\n   💾  Summary saved → {summary_path}")
    print("\n✅  All done!  Check the 'charts/' folder.\n")


if __name__ == "__main__":
    main()
