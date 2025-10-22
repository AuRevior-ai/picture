#!/usr/bin/env python3
"""
交互式图形化页面（Streamlit）：
- 读取 CSV/XLSX 数据
- 模式：折线（来自表格）、直方图+KDE（采样）、类别柱状图（精简编辑页）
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
import streamlit as st
from matplotlib.colors import to_rgba


DATA_DEFAULT = "data_csv/Sheet1.csv"
DEFAULT_Y_COLS = ["F(5,10)", "F(20,30)"]


def setup_chinese_fonts():
    mpl.rcParams['path.simplify'] = False
    preferred = [
        "Microsoft YaHei",
        "SimHei",
        "Noto Sans CJK SC",
        "Source Han Sans CN",
        "HarmonyOS Sans SC",
    ]
    mpl.rcParams['font.family'] = 'sans-serif'
    mpl.rcParams['font.sans-serif'] = preferred + mpl.rcParams.get('font.sans-serif', [])
    mpl.rcParams['axes.unicode_minus'] = False


def parse_f_name(name: str):
    import re
    m = re.match(r"^F\((\d+)\,(\d+)\)$", str(name).strip())
    if m:
        return int(m.group(1)), int(m.group(2))
    return None


def read_table(path_or_file: Union[Path, str, IO[bytes], IO[str]], sheet_name=None, filename: str | None = None) -> pd.DataFrame:
    suffix = None
    if isinstance(path_or_file, (str, Path)):
        suffix = Path(path_or_file).suffix.lower()
    else:
        name = filename
        if name is None and hasattr(path_or_file, 'name'):
            try:
                name = str(getattr(path_or_file, 'name'))
            except Exception:
                name = None
        suffix = Path(name).suffix.lower() if name else ".csv"
    file_obj = path_or_file
    if not isinstance(path_or_file, (str, Path)):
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
    st.set_page_config(page_title="数据可视化助手（折线/分布/类别柱状图）", layout="wide")
    setup_chinese_fonts()
    sns.set_theme(style="whitegrid")

    st.title("数据可视化助手")
    st.caption("支持：折线(表格)、直方图+KDE 采样、类别柱状图（精简编辑页）")

    with st.sidebar:
        st.header("数据与模式")
        data_file = st.text_input("数据文件路径 (CSV/XLSX)", value=DATA_DEFAULT)
        uploaded = st.file_uploader("或上传文件 (Browse)", type=["csv", "xlsx"], accept_multiple_files=False)
        sheet_name = st.text_input("Excel 工作表名 (可选)", value="")
        mode = st.radio("绘图模式", options=["折线(表格)", "直方图+KDE", "类别柱状图"])

        # 读取一次头部用于列选择
        y_cols = DEFAULT_Y_COLS
        x_col = "X"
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
                if mode.startswith("折线"):
                    default_x = "X" if "X" in columns else (columns[0] if columns else "")
                    x_col = st.selectbox("选择横坐标列 X", options=columns, index=(columns.index(default_x) if default_x in columns else 0) if columns else 0)
                    y_candidates = [c for c in columns if c != x_col]
                    defaults = [c for c in DEFAULT_Y_COLS if c in y_candidates] or ( [c for c in numeric_cols if c != x_col][:2] or y_candidates[:2] )
                    y_cols = st.multiselect("选择纵坐标列 (可多选)", options=y_candidates, default=defaults)
                elif mode.startswith("直方图"):
                    y_candidates = [c for c in columns]
                    defaults = [c for c in DEFAULT_Y_COLS if c in y_candidates] or y_candidates[:2]
                    y_cols = st.multiselect("选择用于直方图/采样的列 (可多选)", options=y_candidates, default=defaults)
                else:  # 类别柱状图
                    default_cat_names = ["category", "类别", "label", "name", "word"]
                    default_val_names = ["count", "数量", "频次", "num", "value", "cnt", "weight"]
                    default_x = next((c for c in default_cat_names if c in columns), None) or (object_cols[0] if object_cols else (columns[0] if columns else ""))
                    x_col = st.selectbox("选择类别列", options=columns, index=(columns.index(default_x) if default_x in columns else 0) if columns else 0)
                    default_y = next((c for c in default_val_names if c in columns), None) or (numeric_cols[0] if numeric_cols else (columns[1] if len(columns) > 1 else ""))
                    y_cols = [st.selectbox("选择数值列", options=columns, index=(columns.index(default_y) if default_y in columns else (1 if len(columns) > 1 else 0)) if columns else 0)]
                    default_id_names = ["category_id", "id", "类别id", "类别编号"]
                    default_id = next((c for c in default_id_names if c in columns), None)
                    id_options = ["(不使用)"] + columns
                    id_index = id_options.index(default_id) if default_id in id_options else 0
                    id_col_sel = st.selectbox("ID 列(可选)", options=id_options, index=id_index)
                    id_col = "" if id_col_sel == "(不使用)" else id_col_sel
            else:
                st.info("请先上传或填写数据文件路径")
        except Exception as e:
            st.warning(f"读取列名失败：{e}")

        st.divider()
        st.header("图尺寸")
        width = st.slider("宽度 (英寸)", 6, 16, 10)
        height = st.slider("高度 (英寸)", 4, 12, 6)
        dpi = st.slider("DPI", 80, 200, 130)

    # 主区域
    col1, col2 = st.columns(2)

    if mode.startswith("折线"):
        with col1:
            st.subheader("折线样式")
            lw = st.slider("线宽", 1.0, 5.0, 2.5, 0.1)
            alpha = st.slider("透明度", 0.1, 1.0, 0.95, 0.05)
            unify_color = st.checkbox("统一线条颜色", value=False)
            uni_color = st.color_picker("统一颜色", value="#1f77b4") if unify_color else None
            palette_name = st.selectbox("自动配色主题", ["tab10", "deep", "muted", "Set2"], index=0)
            sci = st.checkbox("Y 轴科学计数法", value=True)
            smooth_enable = st.checkbox("平滑曲线", value=False)
            smooth_method = st.selectbox("平滑方法", ["Savitzky–Golay", "移动平均", "三次样条(Excel风格)", "单调PCHIP"], index=2, disabled=not smooth_enable)
            sg_window = sg_poly = ma_window = n_dense = None
            if smooth_method == "Savitzky–Golay":
                sg_window = st.slider("窗口(奇数)", 5, 101, 9, 2, disabled=not smooth_enable)
                sg_poly = st.slider("多项式阶数", 2, 5, 3, disabled=not smooth_enable)
            elif smooth_method == "移动平均":
                ma_window = st.slider("移动平均窗口", 3, 101, 7, 1, disabled=not smooth_enable)
            else:
                n_dense = st.slider("插值点数(越大越平滑)", 200, 4000, 800, 50, disabled=not smooth_enable)
            show_markers = st.checkbox("显示数据点", value=False)
            marker_size = st.slider("点大小", 2, 12, 5, disabled=not show_markers)

        with col2:
            st.subheader("坐标范围与网格")
            x_min, x_max = st.slider("X 范围", 0.0, 20.0, (0.0, 5.0), 0.1)
            y_min, y_max = st.slider("Y 范围", 0.0, 7.0, (0.0, 0.5), 0.01)
            grid = st.checkbox("显示网格", value=True, key="grid_line")

    elif mode.startswith("直方图"):
        with col1:
            st.subheader("直方图样式")
            bin_mode = st.selectbox("分箱方式", ["按分箱数", "按箱宽度"], index=0)
            bins = st.slider("Bins 分箱", 10, 200, 60, 1, disabled=(lambda m: m=="按箱宽度")(bin_mode))
            bin_width = st.slider("箱宽", 0.001, 1.0, 0.05, 0.001, disabled=(lambda m: m=="按分箱数")(bin_mode))
            samples = st.slider("采样数", 1000, 100000, 10000, 1000)
            overlay = st.checkbox("叠加两条分布", value=False)
            fill = st.checkbox("填充直方图", value=False)
            line_w = st.slider("线宽", 0.5, 4.0, 1.2, 0.1)
            edge_color = st.color_picker("边框颜色", value="#1f1f1f")
            fill_color1 = st.color_picker("填充色-分布1", value="#1f77b4")
            fill_color2 = st.color_picker("填充色-分布2", value="#ff7f0e")

        with col2:
            st.subheader("坐标范围与网格")
            x_min, x_max = st.slider("X 范围", 0.0, 20.0, (0.0, 5.0), 0.1)
            y_min, y_max = st.slider("Y 范围(密度)", 0.0, 7.0, (0.0, 0.6), 0.01)
            grid = st.checkbox("显示网格", value=True, key="grid_hist")

    else:  # 类别柱状图（精简编辑页）
        # 准备数据
        df_cat = read_table(uploaded if uploaded is not None else Path(data_file), sheet_name or None, filename=(uploaded.name if uploaded is not None else None))
        if 'x_col' not in locals() or not x_col or x_col not in df_cat.columns:
            obj_cols = [c for c in df_cat.columns if not pd.api.types.is_numeric_dtype(df_cat[c])]
            x_col = (obj_cols[0] if obj_cols else df_cat.columns[0])
        y_col = y_cols[0] if y_cols else None
        if (y_col is None) or (y_col not in df_cat.columns):
            num_cols = [c for c in df_cat.columns if pd.api.types.is_numeric_dtype(df_cat[c])]
            y_col = (num_cols[0] if num_cols else None)
        if y_col is None:
            st.error("未找到数值列用于绘图，请在侧边栏选择或提供包含数值列的文件。")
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
            st.subheader("坐标范围与网格")
            y_min, y_max = st.slider("Y 范围", 0.0, 10000.0, (0.0, 3100.0), 10.0)
            grid = st.checkbox("显示网格", value=True, key="grid_cat")
            grid_alpha = st.slider("网格透明度", 0.0, 1.0, 0.4, 0.05, disabled=not grid, key="grid_alpha_cat")
            rotate_cat = st.slider("横轴类别倾斜程度", 0, 90, 0, 5, key="rotate_cat")
            show_value = st.checkbox("在柱顶显示数值", value=True, key="show_value_cat")
            normalize = st.checkbox("归一化为百分比", value=False, key="normalize_cat")

        with col1:
            st.subheader("柱样式")
            base_palette = sns.color_palette("tab10", n_colors=max(len(labels), 2))
            styles_key = "|".join([str(x) for x in labels])
            if st.session_state.get("bar_styles_key") != styles_key:
                st.session_state["bar_styles_key"] = styles_key
                st.session_state["bar_styles"] = {lbl: {"color": mpl.colors.to_hex(base_palette[i % len(base_palette)]), "alpha": 0.9} for i, lbl in enumerate(labels)}
            with st.expander("每个柱的样式", expanded=True):
                for i, lbl in enumerate(labels):
                    style = st.session_state["bar_styles"].get(lbl, {"color": mpl.colors.to_hex(base_palette[i % len(base_palette)]), "alpha": 0.9})
                    c = st.color_picker(f"{lbl} 颜色", value=style["color"], key=f"color_{lbl}")
                    a = st.slider(f"{lbl} 透明度", 0.0, 1.0, float(style["alpha"]), 0.01, key=f"alpha_{lbl}")
                    st.session_state["bar_styles"][lbl] = {"color": c, "alpha": a}

        fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
        # 可选归一化为百分比
        plot_values = values
        ylabel = "计数"
        if normalize:
            total = float(np.sum(values))
            if total > 0:
                plot_values = [v / total * 100.0 for v in values]
                ylabel = "百分比(%)"

        bar_colors = [to_rgba(st.session_state["bar_styles"][lbl]["color"], st.session_state["bar_styles"][lbl]["alpha"]) for lbl in labels]
        bars = ax.bar(labels, plot_values, color=bar_colors)
        ax.set_xlabel(str(x_col))
        ax.set_ylabel(ylabel)
        ax.set_ylim(y_min, y_max)
        if grid:
            ax.grid(True, axis='both')
            # 同时调整横向与纵向网格线透明度
            for line in list(ax.get_xgridlines()) + list(ax.get_ygridlines()):
                line.set_alpha(grid_alpha)
        # 应用横轴类别倾斜角度并校正对齐，避免视觉偏左
        for tick in ax.get_xticklabels():
            tick.set_rotation(rotate_cat if rotate_cat is not None else 0)
            tick.set_horizontalalignment('right' if (rotate_cat and rotate_cat > 0) else 'center')
            tick.set_rotation_mode('anchor')
        # 顶部数值标注
        if show_value:
            for rect, v in zip(bars, plot_values):
                h = rect.get_height()
                text = f"{v:.1f}%" if normalize else f"{int(round(v))}"
                ax.annotate(text,
                            xy=(rect.get_x() + rect.get_width() / 2.0, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=10)

    # 生成图并提供下载
    fig = plt.gcf()
    st.pyplot(fig)
    png = fig_to_bytes(fig)
    st.download_button("下载 PNG", data=png, file_name="figure.png", mime="image/png")


if __name__ == "__main__":
    app()
