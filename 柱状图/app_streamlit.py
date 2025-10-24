#!/usr/bin/env python3
"""
柱状图设计器（Streamlit）：
- 读取 CSV/XLSX 表格的数据列，制作分类柱状图（紧凑编辑器）
- 注意：仅 UI 文案为中文；生成的图中文轴标题统一使用英文（Times New Roman）
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Union, IO

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
import streamlit as st
from matplotlib.colors import to_rgba


DATA_DEFAULT = "data_csv/Sheet1.csv"


def setup_fonts_times():
    """Set global font to Times New Roman and enlarge default sizes."""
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


def _times_fp(size: float | None = None):
    """FontProperties helper for Times New Roman with optional size."""
    try:
        fp = font_manager.FontProperties(family='Times New Roman')
    except Exception:
        fp = font_manager.FontProperties(family='serif')
    if size is not None:
        fp.set_size(size)
    return fp


def read_table(path_or_file: Union[Path, str, IO[bytes], IO[str]], sheet_name=None, filename: str | None = None) -> pd.DataFrame:
    """支持本地路径或上传文件，自动识别 CSV / XLSX。"""
    suffix = None
    if isinstance(path_or_file, (str, Path)):
        suffix = Path(path_or_file).suffix.lower()
        file_obj = path_or_file
    else:
        name = filename
        if name is None and hasattr(path_or_file, 'name'):
            try:
                name = str(getattr(path_or_file, 'name'))
            except Exception:
                name = None
        suffix = Path(name).suffix.lower() if name else ".csv"
        file_obj = path_or_file
        try:
            if hasattr(path_or_file, 'seek'):
                path_or_file.seek(0)
            if hasattr(path_or_file, 'read'):
                data = path_or_file.read()
                if hasattr(path_or_file, 'seek'):
                    path_or_file.seek(0)
                file_obj = BytesIO(data if isinstance(data, (bytes, bytearray)) else str(data).encode('utf-8'))
        except Exception:
            file_obj = path_or_file

    if suffix in {".csv", ".txt"}:
        df = pd.read_csv(file_obj)
    elif suffix in {".xlsx"}:
        df = pd.read_excel(file_obj, sheet_name=sheet_name)
    else:
        raise ValueError("仅支持 CSV 或 .xlsx 文件")
    df.rename(columns={c: str(c).strip() for c in df.columns}, inplace=True)
    return df


def fig_to_bytes(fig) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    buf.seek(0)
    return buf


def app():
    st.set_page_config(page_title="柱状图设计器", layout="wide")
    setup_fonts_times()
    sns.set_theme(style="whitegrid")

    st.title("柱状图设计器")
    st.caption("从表格选择类别列与数值列，快速生成高质量柱状图（英文轴标题，Times New Roman）")

    # ——— 侧边栏：数据与列选择 ———
    with st.sidebar:
        st.header("数据与列")
        data_file = st.text_input("数据文件路径 (CSV/XLSX)", value=DATA_DEFAULT)
        uploaded = st.file_uploader("或上传文件 (浏览)", type=["csv", "xlsx"], accept_multiple_files=False)
        sheet_name = st.text_input("Excel工作表名 (可选)", value="")

        # 读取一次表头用于列选择
        x_col = ""
        y_col = ""
        id_col = ""
        columns: list[str] = []
        numeric_cols: list[str] = []
        object_cols: list[str] = []
        try:
            df_head = None
            if uploaded is not None:
                df_head = read_table(uploaded, sheet_name or None, filename=uploaded.name)
            elif data_file:
                df_head = read_table(Path(data_file), sheet_name or None)
            if df_head is not None:
                columns = list(df_head.columns)
                for c in columns:
                    if pd.api.types.is_numeric_dtype(df_head[c]):
                        numeric_cols.append(c)
                    else:
                        object_cols.append(c)
                default_cat_names = ["category", "label", "name", "word", "类别"]
                default_val_names = ["count", "num", "value", "cnt", "weight", "数量", "频次"]
                default_x = next((c for c in default_cat_names if c in columns), None) or (object_cols[0] if object_cols else (columns[0] if columns else ""))
                x_col = st.selectbox("选择类别列", options=columns, index=(columns.index(default_x) if default_x in columns else 0) if columns else 0)
                default_y = next((c for c in default_val_names if c in columns), None) or (numeric_cols[0] if numeric_cols else (columns[1] if len(columns) > 1 else ""))
                y_col = st.selectbox("选择数值列", options=columns, index=(columns.index(default_y) if default_y in columns else (1 if len(columns) > 1 else 0)) if columns else 0)
                default_id_names = ["category_id", "id", "类别id", "类别编号"]
                default_id = next((c for c in default_id_names if c in columns), None)
                id_options = ["(无)"] + columns
                id_index = id_options.index(default_id) if default_id in id_options else 0
                id_col_sel = st.selectbox("ID列 (可选)", options=id_options, index=id_index)
                id_col = "" if id_col_sel == "(无)" else id_col_sel
            else:
                st.info("请提供数据文件路径或上传文件")
        except Exception as e:
            st.warning(f"读取列名失败：{e}")

        st.divider()
        st.header("画布与分辨率")
        width = st.slider("宽度 (英寸)", 6, 16, 10)
        height = st.slider("高度 (英寸)", 4, 12, 6)
        dpi = st.slider("DPI", 80, 200, 130)

    # ——— 主区域：样式与坐标轴控制（两列） ———
    col1, col2 = st.columns(2)

    # 准备分类汇总数据
    try:
        df_cat = read_table(uploaded if uploaded is not None else Path(data_file), sheet_name or None, filename=(uploaded.name if uploaded is not None else None))
    except Exception as e:
        st.error(f"读取数据失败：{e}")
        return

    if not x_col or x_col not in df_cat.columns:
        obj_cols = [c for c in df_cat.columns if not pd.api.types.is_numeric_dtype(df_cat[c])]
        x_col = (obj_cols[0] if obj_cols else df_cat.columns[0])
    if not y_col or y_col not in df_cat.columns:
        num_cols = [c for c in df_cat.columns if pd.api.types.is_numeric_dtype(df_cat[c])]
        y_col = (num_cols[0] if num_cols else None)
    if y_col is None:
        st.error("未找到数值列，请在侧边栏选择")
        return

    needed_cols = [x_col, y_col] + ([id_col] if (id_col and id_col in df_cat.columns) else [])
    s = df_cat[needed_cols].copy()
    s[x_col] = s[x_col].astype(str)
    s[y_col] = pd.to_numeric(s[y_col], errors="coerce")
    if id_col and id_col in s.columns:
        s[id_col] = pd.to_numeric(s[id_col], errors="coerce")
    s = s.dropna(subset=[y_col])
    if id_col and id_col in s.columns:
        grouped = s.groupby([id_col, x_col], as_index=False)[y_col].sum().sort_values(by=[id_col])
    else:
        grouped = s.groupby(x_col, as_index=False)[y_col].sum().sort_values(by=[y_col], ascending=False)
    labels = grouped[x_col].tolist()
    values = grouped[y_col].tolist()

    with col2:
        st.subheader("坐标轴与网格")
        y_min, y_max = st.slider("Y 轴范围", 0.0, float(max(values) * 3 if values else 1000), (0.0, float(max(values) * 1.2 if values else 100.0)), 1.0)
        grid = st.checkbox("显示网格", value=True, key="grid_cat")
        grid_alpha = st.slider("网格透明度", 0.0, 1.0, 0.4, 0.05, disabled=not grid, key="grid_alpha_cat")
        rotate_cat = st.slider("X 轴标签角度", 0, 90, 0, 5, key="rotate_cat")
        # 是否显示柱顶数据
        show_value = st.checkbox("是否显示柱顶数据", value=True, key="show_value_cat")
        normalize = st.checkbox("归一化为百分比 %", value=False, key="normalize_cat")
        bg_color = st.color_picker("背景色", value="#FFFFFF")
        bg_scope = st.radio("背景应用范围", ["仅绘图区", "整张图像"], index=0, horizontal=True, key="bg_scope")

    with col1:
        st.subheader("柱形样式")
        base_palette = sns.color_palette("tab10", n_colors=max(len(labels), 2))
        styles_key = "|".join([str(x) for x in labels])
        if st.session_state.get("bar_styles_key") != styles_key:
            st.session_state["bar_styles_key"] = styles_key
            st.session_state["bar_styles"] = {lbl: {"color": mpl.colors.to_hex(base_palette[i % len(base_palette)]), "alpha": 0.9} for i, lbl in enumerate(labels)}
        # 全局颜色覆盖 + 柱宽度
        override_all = st.checkbox("统一修改所有柱的颜色", value=False, key="override_all_colors")
        if override_all:
            st.color_picker("选择全局柱颜色", value="#1f77b4", key="override_color_picker")
        st.slider("柱宽度 (0.1-1.0)", 0.1, 1.0, 0.8, 0.05, key="bar_width")
        with st.expander("逐柱样式 (颜色/透明度)", expanded=True):
            for i, lbl in enumerate(labels):
                style = st.session_state["bar_styles"].get(lbl, {"color": mpl.colors.to_hex(base_palette[i % len(base_palette)]), "alpha": 0.9})
                c = st.color_picker(f"{lbl} 颜色", value=style["color"], key=f"color_{lbl}")
                a = st.slider(f"{lbl} 透明度", 0.0, 1.0, float(style["alpha"]), 0.01, key=f"alpha_{lbl}")
                st.session_state["bar_styles"][lbl] = {"color": c, "alpha": a}

    # ——— 绘图（英文轴标题，Times New Roman） ———
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    # 背景应用范围：仅绘图区 -> 轴区域使用颜色，整张图像 -> 整个画布使用颜色
    if st.session_state.get("bg_scope", bg_scope) == "仅绘图区":
        fig.patch.set_facecolor("#FFFFFF")
        ax.set_facecolor(bg_color)
    else:
        fig.patch.set_facecolor(bg_color)
        ax.set_facecolor(bg_color)

    plot_values = values[:]
    ylabel = "Count (#)"
    if normalize:
        total = float(np.sum(values))
        if total > 0:
            plot_values = [v / total * 100.0 for v in values]
            ylabel = "Percent (%)"

    # 计算最终颜色（支持全局覆盖）
    if st.session_state.get("override_all_colors"):
        alphas = [st.session_state["bar_styles"].get(lbl, {}).get("alpha", 0.9) for lbl in labels]
        bar_colors = [to_rgba(st.session_state.get("override_color_picker", "#1f77b4"), a) for a in alphas]
    else:
        bar_colors = [to_rgba(st.session_state["bar_styles"][lbl]["color"], st.session_state["bar_styles"][lbl]["alpha"]) for lbl in labels]

    bars = ax.bar(labels, plot_values, color=bar_colors, width=st.session_state.get("bar_width", 0.8))
    ax.set_xlabel("Item Category", fontproperties=_times_fp(18))
    ax.set_ylabel(ylabel, fontproperties=_times_fp(18))
    ax.set_ylim(y_min, y_max)

    if grid:
        ax.grid(True, axis='both')
        for line in list(ax.get_xgridlines()) + list(ax.get_ygridlines()):
            line.set_alpha(grid_alpha)

    # 去掉上/右边框（no cap）
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    # 轴箭头（英文注释）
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

    # X 轴标签角度与对齐（围绕中心旋转）
    for tick in ax.get_xticklabels():
        tick.set_rotation(rotate_cat if rotate_cat is not None else 0)
        tick.set_horizontalalignment('center')
        tick.set_rotation_mode('anchor')
        tick.set_fontproperties(_times_fp(14))
    for tick in ax.get_yticklabels():
        tick.set_fontproperties(_times_fp(14))

    # 顶部标注数值
    if show_value:
        for rect, v in zip(bars, plot_values):
            h = rect.get_height()
            text = f"{v:.1f}%" if normalize else f"{int(round(v))}"
            ax.annotate(text,
                        xy=(rect.get_x() + rect.get_width() / 2.0, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontproperties=_times_fp(12))

    # 展示与下载
    st.pyplot(fig)
    png = fig_to_bytes(fig)
    st.download_button("下载 PNG", data=png, file_name="figure.png", mime="image/png")


if __name__ == "__main__":
    app()
