"""Render controlled RMSE comparisons as report-ready PNG tables."""

from datetime import datetime
from pathlib import Path

import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from xgb_baseline.table_comparisons import ComparisonTable


PANEL_WIDTH = 11.6
MARGIN = 0.38
ROW_HEIGHT = 0.41
HEADER_HEIGHT = 0.69
INK, MUTED = "#192e39", "#475e69"
ACCENT, TINT = "#075b4c", "#e2f3eb"


def _period_label(months: list[str]) -> str:
    dates = [datetime.strptime(month, "%Y-%m") for month in months]
    if len({date.year for date in dates}) == 1:
        return ", ".join(date.strftime("%b") for date in dates) + f" {dates[0].year}"
    return ", ".join(date.strftime("%b %Y") for date in dates)


def _canvas(width, height):
    fig = Figure(figsize=(width, height), dpi=180, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
    ax.set_axis_off()
    return fig, ax


def _label(ax, x, y, value, *, size=11, color=INK, bold=False, align="left"):
    ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
            fontfamily="DejaVu Sans", fontweight="bold" if bold else "normal")


def _legend(ax, x, y):
    ax.add_patch(Rectangle((x, y - 0.08), 0.15, 0.15, facecolor=TINT, edgecolor=ACCENT, linewidth=0.8))
    _label(ax, x + 0.24, y, "Highlight marks the lowest combined RMSE in each row. "
           "A tied month counts for each tied setting.", size=9, color=MUTED)


def _draw_table(ax, table, left, header_top, n_months):
    body_top = header_top + HEADER_HEIGHT
    right = left + PANEL_WIDTH - 2 * MARGIN
    bottom = body_top + ROW_HEIGHT * len(table.rows)

    # Reserve room for the actual control labels, then share the remaining width among settings.
    edge = left
    control_starts = []
    for column, heading in enumerate(table.controls):
        longest = max(len(heading), *(len(row.controls[column]) for row in table.rows))
        control_starts.append(edge + 0.10)
        edge += max(1.38, 0.086 * longest + 0.32)
    setting_width = (right - edge) / len(table.settings)
    setting_starts = [edge + i * setting_width for i in range(len(table.settings))]
    ax.add_patch(Rectangle((left, header_top), right - left, body_top - header_top,
                           facecolor="#eff3f5", edgecolor="none"))
    for x, heading in zip(control_starts, table.controls):
        _label(ax, x, header_top + 0.35, heading, size=10, bold=True)
    for x, setting in zip(setting_starts, table.settings):
        _label(ax, x + 0.5 * setting_width, header_top + 0.21, setting, bold=True, align="center")
        _label(ax, x + 0.30 * setting_width, header_top + 0.50, "RMSE", size=9, color=MUTED, align="center")
        _label(ax, x + 0.76 * setting_width, header_top + 0.50, "Months won", size=9, color=MUTED, align="center")

    for i, row in enumerate(table.rows):
        y = body_top + i * ROW_HEIGHT
        center = y + ROW_HEIGHT / 2
        for x, value in zip(control_starts, row.controls):
            _label(ax, x, center, value, size=10.5)
        for j, x in enumerate(setting_starts):
            preferred = row.preferred[j]
            if preferred:
                ax.add_patch(Rectangle((x, y), setting_width, ROW_HEIGHT,
                                       facecolor=TINT, edgecolor="none"))
            _label(ax, x + 0.30 * setting_width, center, f"{row.rmses[j]:.6f}",
                   color=ACCENT if preferred else INK, bold=preferred, align="center")
            _label(ax, x + 0.76 * setting_width, center, f"{row.month_wins[j]} / {n_months}",
                   size=10, color=MUTED, align="center")
        group_start = i == 0 or row.controls[0] != table.rows[i - 1].controls[0]
        ax.hlines(y, left, right, colors="#adbec3" if group_start else "#dbe3e6",
                  linewidth=0.75 if group_start else 0.45)
    ax.hlines(bottom, left, right, colors="#adbec3", linewidth=0.75)
    for x in setting_starts:
        ax.vlines(x, header_top, bottom, colors="#cbd7da", linewidth=0.55)



def render_table(
    table: ComparisonTable, output: Path, *, horizon: int, months: list[str], n_rows: int,
) -> None:
    """Save a standalone controlled comparison."""
    header_top = 1.10
    bottom = header_top + HEADER_HEIGHT + ROW_HEIGHT * len(table.rows)
    fig, ax = _canvas(PANEL_WIDTH, bottom + 0.60)
    _label(ax, MARGIN, 0.35, table.title, size=23, bold=True)
    _label(ax, MARGIN, 0.77, f"{horizon}-minute XGBoost   ·   {_period_label(months)}   ·   "
           f"{n_rows:,} matched ticker-minutes", size=10.5, color=MUTED)
    _draw_table(ax, table, MARGIN, header_top, len(months))
    _legend(ax, MARGIN, bottom + 0.30)
    fig.savefig(output, format="png", facecolor="white")


def render_combined(
    tables: list[ComparisonTable], output: Path, *, horizon: int, months: list[str], n_rows: int,
) -> None:
    """Draw all comparisons at the same scale, with one heading and legend."""
    columns = (tables[::2], tables[1::2])
    top, title_height, gap = 1.30, 0.49, 0.35
    height = top + max(sum(title_height + HEADER_HEIGHT + ROW_HEIGHT * len(t.rows) + gap
                           for t in column) for column in columns)
    fig, ax = _canvas(2 * PANEL_WIDTH, height)
    _label(ax, MARGIN, 0.43, f"{horizon}-minute XGBoost model comparisons", size=24, bold=True)
    _label(ax, MARGIN, 0.89, f"{_period_label(months)}   ·   {n_rows:,} matched ticker-minutes",
           size=12, color=MUTED)
    _legend(ax, PANEL_WIDTH + MARGIN, 0.89)
    for number, column in enumerate(columns):
        left, y = MARGIN + number * PANEL_WIDTH, top
        for table in column:
            _label(ax, left, y + 0.17, table.title, size=16, bold=True)
            _draw_table(ax, table, left, y + title_height, len(months))
            y += title_height + HEADER_HEIGHT + ROW_HEIGHT * len(table.rows) + gap
    fig.savefig(output, format="png", facecolor="white")


def render_holdout(
    scores: dict[int, pd.DataFrame], output: Path, *, period: str,
) -> None:
    """Draw one horizon group per model/baseline pair, highlighting the better value for each metric."""
    metrics = [
        ("MAE", "MAE", False), ("RMSE", "RMSE", False), ("OOS R2", "Out-of-sample R²", True),
        ("QLIKE", "QLIKE", False), ("Spearman", "Spearman ρ", True),
    ]
    width, data_left, top, body_top, row_height = 13.5, 2.60, 1.12, 2.39, 0.49
    bottom = body_top + row_height * len(metrics)
    right = width - MARGIN
    group_width = (right - data_left) / len(scores)
    cell_width = group_width / 2
    fig, ax = _canvas(width, bottom + 0.59)
    title_month = datetime.strptime(period, "%Y-%m").strftime("%B %Y")
    _label(ax, MARGIN, 0.36, f"{title_month} holdout results", size=23, bold=True)
    _label(ax, MARGIN, 0.78, "Pooled XGBoost and same-horizon historical volatility forecasts",
           size=12, color=MUTED)
    ax.add_patch(Rectangle((MARGIN, top), right - MARGIN, body_top - top,
                           facecolor="#eff3f5", edgecolor="none"))
    _label(ax, MARGIN + 0.12, body_top - 0.23, "Metric", bold=True)
    for i, (_, label, higher) in enumerate(metrics):
        cy = body_top + (i + 0.5) * row_height
        _label(ax, MARGIN + 0.12, cy, label, size=12)
        _label(ax, data_left - 0.20, cy, "↑" if higher else "↓", color=MUTED, align="right")

    for j, (horizon, pair) in enumerate(scores.items()):
        x = data_left + j * group_width
        middle = x + cell_width
        _label(ax, middle, top + 0.24, f"{horizon} minutes", size=15, bold=True, align="center")
        _label(ax, middle, top + 0.58, f"{int(pair['rows'].iloc[0]):,} matched rows",
               size=10.5, color=MUTED, align="center")
        ax.hlines(top + 0.79, x, x + group_width, colors="#cbd7da", linewidth=0.65)
        for col, setting in enumerate(pair.index):
            _label(ax, x + (col + 0.5) * cell_width, body_top - 0.23, setting, size=10.5,
                   bold=True, align="center")
        for i, (metric, _, higher) in enumerate(metrics):
            values = pair[metric]
            preferred = values.max() if higher else values.min()
            y = body_top + i * row_height
            for col, value in enumerate(values):
                cell_left = x + col * cell_width
                won = value == preferred
                if won:
                    ax.add_patch(Rectangle((cell_left, y), cell_width, row_height,
                                           facecolor=TINT, edgecolor="none"))
                _label(ax, cell_left + cell_width / 2, y + row_height / 2, f"{value:,.6f}",
                       size=12, color=ACCENT if won else INK, bold=won, align="center")
        ax.vlines(x, top, bottom, colors="#bacacf", linewidth=0.8)
    for i in range(len(metrics) + 1):
        ax.hlines(body_top + i * row_height, MARGIN, right, colors="#cbd7da", linewidth=0.6)
    _label(ax, MARGIN, bottom + 0.28,
           "↓ Lower is better      ↑ Higher is better      ·      Green highlights the better score within each horizon.",
           size=10, color=MUTED)
    fig.savefig(output, format="png", facecolor="white")
