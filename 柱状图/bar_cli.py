#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bar_cli.py — No-UI bar chart generator

Purpose:
- Read CSV/XLSX, pick category (x) and value (y) columns, aggregate, and export a publication-quality bar chart.
- Figure text uses English (Times New Roman). No Streamlit UI required.

Usage (PowerShell):
  python .\bar_cli.py --data data_csv/Sheet1.csv --x "类别" --y "数量" --out figure.png

If --x/--y are omitted, the script will try to infer:
- x: first non-numeric column
- y: first numeric column

Options summary:
  --data <path>               Path to CSV or XLSX file
  --sheet-name <name>         Excel sheet name (if XLSX)
  --x <column>                Category column name
  --y <column>                Value column name
  --id <column>               Optional ID column to group within categories
  --normalize                 Normalize values to percent [0,100]
  --rotate <deg>              X tick label rotation in degrees (0-90), default 0
  --show-value/--no-show-value  Show value labels on top (default: show)
  --bg-color <hex>            Background color (e.g., #FFFFFF)
  --bg-scope <axes|figure>    Apply background to axes only or whole figure (default: axes)
  --bar-width <float>         Bar width (0.1-1.0), default 0.8
  --color <hex>               Global bar color override (e.g., #1f77b4); default palette if omitted
  --alpha <float>             Bar alpha transparency (0-1), default 0.9
  --ymin <float>              Y-axis min
  --ymax <float>              Y-axis max
  --grid/--no-grid            Toggle grid (default: grid)
  --grid-alpha <float>        Grid line alpha (0-1), default 0.4
  --width <in>                Figure width inches, default 10
  --height <in>               Figure height inches, default 6
  --dpi <int>                 DPI, default 130
  --out <path>                Output file path, default figure.png
  --format <png|pdf>          Output format, inferred from --out if omitted

Outputs:
  - Saves the figure to --out.
  - Prints a brief summary of columns used and output path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.colors import to_rgba

# Reuse font setup and table reader from the Streamlit app
try:
    from app_streamlit import setup_fonts_times, read_table
except Exception:
    # Fallbacks if importing fails: define minimal versions
    def setup_fonts_times():
        mpl.rcParams['path.simplify'] = False
        mpl.rcParams['font.family'] = 'serif'
        mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams.get('font.serif', [])
        mpl.rcParams['axes.unicode_minus'] = False
        mpl.rcParams.update({
            'font.size': 14,
            'axes.titlesize': 22,
            'axes.labelsize': 18,
            'xtick.labelsize': 14,
            'ytick.labelsize': 14,
            'legend.fontsize': 14,
        })

    def read_table(path_or_file, sheet_name=None, filename: Optional[str] = None) -> pd.DataFrame:
        p = Path(path_or_file)
        if p.suffix.lower() in {'.csv', '.txt'}:
            return pd.read_csv(p)
        elif p.suffix.lower() in {'.xlsx'}:
            return pd.read_excel(p, sheet_name=sheet_name)
        else:
            raise ValueError('Only CSV and XLSX are supported')

def _times_fp(size: float | None = None):
    try:
        fp = font_manager.FontProperties(family='Times New Roman')
    except Exception:
        fp = font_manager.FontProperties(family='serif')
    if size is not None:
        fp.set_size(size)
    return fp


def infer_columns(df: pd.DataFrame) -> tuple[Optional[str], Optional[str]]:
    x_col = None
    y_col = None
    object_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if object_cols:
        x_col = object_cols[0]
    if numeric_cols:
        y_col = numeric_cols[0]
    return x_col, y_col


def group_data(df: pd.DataFrame, x_col: str, y_col: str, id_col: Optional[str] = None) -> tuple[list[str], list[float]]:
    s = df[[c for c in [x_col, y_col, id_col] if c and c in df.columns]].copy()
    s[x_col] = s[x_col].astype(str)
    s[y_col] = pd.to_numeric(s[y_col], errors='coerce')
    if id_col and id_col in s.columns:
        s[id_col] = pd.to_numeric(s[id_col], errors='coerce')
    s = s.dropna(subset=[y_col])

    if id_col and id_col in s.columns:
        grouped = s.groupby([id_col, x_col], as_index=False)[y_col].sum().sort_values(by=[id_col])
    else:
        grouped = s.groupby(x_col, as_index=False)[y_col].sum().sort_values(by=[y_col], ascending=False)

    labels = grouped[x_col].astype(str).tolist()
    values = grouped[y_col].astype(float).tolist()
    return labels, values


def render_bar(labels: list[str], values: list[float], *,
               width_in: float = 10,
               height_in: float = 6,
               dpi: int = 130,
               bg_color: str = '#FFFFFF',
               bg_scope: str = 'axes',
               normalize: bool = False,
               rotate_deg: int = 0,
               show_value: bool = True,
               y_min: Optional[float] = None,
               y_max: Optional[float] = None,
               grid: bool = True,
               grid_alpha: float = 0.4,
               bar_width: float = 0.8,
               color_hex: Optional[str] = None,
               alpha: float = 0.9,
               ) -> plt.Figure:
    setup_fonts_times()
    sns.set_theme(style='whitegrid')

    fig, ax = plt.subplots(figsize=(width_in, height_in), dpi=dpi)
    if (bg_scope or 'axes') == 'axes':
        fig.patch.set_facecolor('#FFFFFF')
        ax.set_facecolor(bg_color)
    else:
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

    plot_values = values[:]
    ylabel = 'Count (#)'
    if normalize:
        total = float(np.sum(values))
        if total > 0:
            plot_values = [v / total * 100.0 for v in values]
            ylabel = 'Percent (%)'

    if color_hex:
        bar_colors = [to_rgba(color_hex, alpha) for _ in labels]
    else:
        base_palette = sns.color_palette('tab10', n_colors=max(len(labels), 2))
        bar_colors = [to_rgba(base_palette[i % len(base_palette)], alpha) for i, _ in enumerate(labels)]

    bars = ax.bar(labels, plot_values, color=bar_colors, width=bar_width)
    ax.set_xlabel('Item Category', fontproperties=_times_fp(18))
    ax.set_ylabel(ylabel, fontproperties=_times_fp(18))

    # Y limits
    if y_min is not None or y_max is not None:
        current_min, current_max = ax.get_ylim()
        y0 = current_min if y_min is None else y_min
        y1 = current_max if y_max is None else y_max
        ax.set_ylim(y0, y1)

    if grid:
        ax.grid(True, axis='both')
        for line in list(ax.get_xgridlines()) + list(ax.get_ygridlines()):
            line.set_alpha(grid_alpha)

    # Remove top/right spines
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)

    # Axis arrows and labels
    ax.annotate('', xy=(1.0, 0.0), xytext=(0.0, 0.0),
                xycoords=('axes fraction','axes fraction'), textcoords=('axes fraction','axes fraction'),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.2))
    ax.annotate('Item Category', xy=(1.0, 0.0), xycoords='axes fraction',
                xytext=(6, -8), textcoords='offset points', ha='left', va='top', fontproperties=_times_fp(12))
    ax.annotate('', xy=(0.0, 1.0), xytext=(0.0, 0.0),
                xycoords=('axes fraction','axes fraction'), textcoords=('axes fraction','axes fraction'),
                arrowprops=dict(arrowstyle='-|>', color='black', lw=1.2))
    ax.annotate(ylabel, xy=(0.0, 1.0), xycoords='axes fraction',
                xytext=(-8, 6), textcoords='offset points', ha='right', va='bottom', fontproperties=_times_fp(12))

    # X tick rotation
    for tick in ax.get_xticklabels():
        tick.set_rotation(rotate_deg or 0)
        tick.set_horizontalalignment('center')
        tick.set_rotation_mode('anchor')
        tick.set_fontproperties(_times_fp(14))
    for tick in ax.get_yticklabels():
        tick.set_fontproperties(_times_fp(14))

    if show_value:
        for rect, v in zip(bars, plot_values):
            h = rect.get_height()
            text = f"{v:.1f}%" if normalize else f"{int(round(v))}"
            ax.annotate(text,
                        xy=(rect.get_x() + rect.get_width() / 2.0, h),
                        xytext=(0, 3), textcoords='offset points',
                        ha='center', va='bottom', fontproperties=_times_fp(12))

    fig.tight_layout()
    return fig


def main():
    p = argparse.ArgumentParser(description='No-UI bar chart generator (English figure, Times New Roman)')
    p.add_argument('--data', required=True, help='Path to CSV/XLSX file')
    p.add_argument('--sheet-name', default=None, help='Excel sheet name (for .xlsx)')
    p.add_argument('--x', dest='x_col', default=None, help='Category column name')
    p.add_argument('--y', dest='y_col', default=None, help='Value column name')
    p.add_argument('--id', dest='id_col', default=None, help='Optional ID column name')
    p.add_argument('--normalize', action='store_true', help='Normalize to percent [0,100]')
    p.add_argument('--rotate', type=int, default=0, help='X tick label rotation (0-90)')
    p.add_argument('--show-value', dest='show_value', action='store_true', default=True, help='Show value labels on bars')
    p.add_argument('--no-show-value', dest='show_value', action='store_false', help='Hide value labels on bars')
    p.add_argument('--bg-color', default='#FFFFFF', help='Background color, e.g., #FFFFFF')
    p.add_argument('--bg-scope', choices=['axes','figure'], default='axes', help='Background scope (axes|figure)')
    p.add_argument('--bar-width', type=float, default=0.8, help='Bar width (0.1-1.0)')
    p.add_argument('--color', dest='color_hex', default=None, help='Global bar color hex (e.g., #1f77b4)')
    p.add_argument('--alpha', type=float, default=0.9, help='Bar alpha (0-1)')
    p.add_argument('--ymin', type=float, default=None, help='Y-axis min')
    p.add_argument('--ymax', type=float, default=None, help='Y-axis max')
    p.add_argument('--grid', dest='grid', action='store_true', default=True, help='Enable grid')
    p.add_argument('--no-grid', dest='grid', action='store_false', help='Disable grid')
    p.add_argument('--grid-alpha', type=float, default=0.4, help='Grid line alpha (0-1)')
    p.add_argument('--width', type=float, default=10.0, help='Figure width in inches')
    p.add_argument('--height', type=float, default=6.0, help='Figure height in inches')
    p.add_argument('--dpi', type=int, default=130, help='Figure DPI')
    p.add_argument('--out', default='figure.png', help='Output file path')
    p.add_argument('--format', dest='fmt', default=None, choices=['png', 'pdf'], help='Output format (png|pdf)')

    args = p.parse_args()

    # Load data
    df = read_table(Path(args.data), sheet_name=args.sheet_name)

    # Determine columns
    x_col = args.x_col
    y_col = args.y_col
    if not x_col or x_col not in df.columns or not y_col or y_col not in df.columns:
        ix, iy = infer_columns(df)
        x_col = x_col or ix
        y_col = y_col or iy
    if not x_col or not y_col:
        raise SystemExit('Could not infer columns. Please specify --x and --y.')

    labels, values = group_data(df, x_col, y_col, args.id_col)

    fig = render_bar(labels, values,
                     width_in=args.width, height_in=args.height, dpi=args.dpi,
                     bg_color=args.bg_color, bg_scope=args.bg_scope,
                     normalize=args.normalize, rotate_deg=args.rotate,
                     show_value=args.show_value, y_min=args.ymin, y_max=args.ymax,
                     grid=args.grid, grid_alpha=args.grid_alpha, bar_width=args.bar_width,
                     color_hex=args.color_hex, alpha=args.alpha)

    out_path = Path(args.out)
    fmt = args.fmt or (out_path.suffix.lower().lstrip('.') or 'png')
    if fmt not in {'png', 'pdf'}:
        fmt = 'png'
        out_path = out_path.with_suffix('.png')

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), format=fmt, dpi=args.dpi, bbox_inches='tight')
    print(f"Saved bar chart to: {out_path}")
    print(f"Columns used — x: {x_col} | y: {y_col} | id: {args.id_col or '(none)'}")


if __name__ == '__main__':
    main()
