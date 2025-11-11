#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit: 论文级扇形图生成器（第一版）
- 默认读取同目录下的 `categories_count_20.csv`
- 界面中文，简洁美观，适合论文图表
- 强制使用 Times New Roman 字体（若系统无该字体，会回退）

功能（第一版）：
- 自动检测类别列与数量列，并允许手工覆盖
- Top-K 聚合其余为 Others
- 支持排序、起始角、爆炸(explode)、环形比率(width)、颜色方案
- 支持导出 PNG（可设置 DPI、透明背景）并下载

运行：
  streamlit run pie_streamlit_tuner.py

"""
from __future__ import annotations

import math
import json
from pathlib import Path
from typing import List, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

# 强制使用 Times New Roman
mpl.rcParams['font.family'] = ['Times New Roman']
mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams.get('font.serif', [])
mpl.rcParams['font.sans-serif'] = ['Times New Roman'] + mpl.rcParams.get('font.sans-serif', [])
mpl.rcParams.update({'axes.titlesize': 16, 'axes.labelsize': 12, 'xtick.labelsize': 10, 'ytick.labelsize': 10})

DEFAULT_CSV = Path(__file__).parent / 'categories_count_20.csv'
OUTPUT_DIR = Path(__file__).parent / 'outputs'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_columns(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    """尝试自动识别类别列与数值列（支持中英）"""
    candidates_cat = []
    candidates_val = []
    for c in df.columns:
        lc = c.lower()
        if any(k in lc for k in ['cat', '类别', 'label', 'name']):
            candidates_cat.append(c)
        if any(k in lc for k in ['count', 'num', '数量', 'value', 'freq']):
            candidates_val.append(c)
    # 退回：如果没找到，第一列作为类别，第二列作为值（若存在）
    if not candidates_cat and df.shape[1] >= 1:
        candidates_cat = [df.columns[0]]
    if not candidates_val and df.shape[1] >= 2:
        candidates_val = [df.columns[1]]
    return candidates_cat, candidates_val


def _numeric_like_ratio(series: pd.Series) -> float:
    """返回可数值化的比例（用于判断该列是否像“数字代号列”）。"""
    s = pd.to_numeric(series, errors='coerce')
    return float(s.notna().mean())


def hex_to_rgb(hex_color):
    """将十六进制颜色转换为 RGB 元组（0-1范围）"""
    hex_color = hex_color.lstrip('#')
    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))


def build_palette(name: str, n: int):
    if name == '论文调色板（冷暖）':
        return sns.color_palette('vlag', n)
    if name == 'Viridis':
        return sns.color_palette('viridis', n)
    if name == '深蓝-白-暗红':
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('bwd', ['#08306b', '#ffffff', '#7f0000'], N=256)
        return [cmap(i / (n - 1)) for i in range(n)]
    # 新增配色方案 - 论文级专业配色
    if name == '论文专业配色（深蓝主红辅）':
        # 主体：深蓝→浅蓝→红色，适合论文图表
        if n <= 2:
            hex_colors = ['#336699', '#E74C3C'][:n]
            return [hex_to_rgb(c) for c in hex_colors]
        elif n <= 3:
            hex_colors = ['#336699', '#87CEEB', '#E74C3C'][:n]  # 中蓝→天蓝→淡红
            return [hex_to_rgb(c) for c in hex_colors]
        elif n <= 5:
            hex_colors = ['#336699', '#4682B4', '#87CEEB', '#B0E0E6', '#E74C3C'][:n]  # 中蓝→钢蓝→天蓝→浅蓝→淡红
            return [hex_to_rgb(c) for c in hex_colors]
        else:
            # 使用调整后的中蓝→浅蓝→淡红的三色渐变
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list('论文配色', ['#336699', '#87CEEB', '#E74C3C'], N=256)
            return [cmap(i / (n - 1)) for i in range(n)]
    if name == '蓝红渐变（论文级）':
        # Blue to Red/Maroon Gradient - 中蓝→浅蓝→淡红色三色渐变
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list('blue_red_grad', ['#336699', '#87CEEB', '#E74C3C'], N=256)
        return [cmap(i / (n - 1)) for i in range(n)]
    if name == '冷暖对比（专业版）':
        # 中蓝→浅蓝→淡红的冷暖对比配色（调浅版本）
        hex_colors = ['#336699', '#4682B4', '#6495ED', '#87CEEB', '#B0E0E6', '#FF6666', '#E74C3C', '#DC3545']
        if n <= len(hex_colors):
            selected_colors = hex_colors[:n]
            return [hex_to_rgb(c) for c in selected_colors]
        else:
            # 如果需要更多颜色，重复使用
            extended_colors = (hex_colors * ((n // len(hex_colors)) + 1))[:n]
            return [hex_to_rgb(c) for c in extended_colors]
    if name == '深蓝浅蓝红色（图片风格）':
        # 深色调整为稍浅：中蓝→浅蓝→淡红色渐变
        hex_colors = ['#336699', '#4682B4', '#6495ED', '#87CEEB', '#ADD8E6', '#FF9999', '#FF6666', '#E74C3C']
        if n <= len(hex_colors):
            selected_colors = hex_colors[:n]
            return [hex_to_rgb(c) for c in hex_colors]
        else:
            # 使用调整后的中蓝→浅蓝→淡红色渐变
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list('深蓝浅蓝红', ['#336699', '#87CEEB', '#ADD8E6', '#E74C3C'], N=256)
            return [cmap(i / (n - 1)) for i in range(n)]
    if name == '清新学术（蓝绿粉）':
        # 基于新指定颜色的清新学术配色：深蓝→淡绿→淡粉的渐变
        base_colors = ['#1e386b', '#c8e5b3', '#f3b1b8']
        if n <= 3:
            selected_colors = base_colors[:n]
            return [hex_to_rgb(c) for c in selected_colors]
        elif n <= 6:
            # 扩展版本：添加中间过渡色
            hex_colors = ['#1e386b', '#4a6fa5', '#c8e5b3', '#d5ebc1', '#f3b1b8', '#f8c9ce'][:n]
            return [hex_to_rgb(c) for c in hex_colors]
        else:
            # 更丰富的渐变：从深蓝经过淡绿到淡粉
            from matplotlib.colors import LinearSegmentedColormap
            cmap = LinearSegmentedColormap.from_list('清新学术', ['#1e386b', '#c8e5b3', '#f3b1b8'], N=256)
            return [cmap(i / (n - 1)) for i in range(n)]
    if name == '论文柔和（三色平衡）':
        # 基于指定颜色的柔和学术配色，增加更多过渡层次
        if n <= 9:
            hex_colors = ['#1e386b', '#2d4a7c', '#4a6fa5', '#6b9dc2', '#c8e5b3', '#d0e8bb', '#d5ebc1', '#f3b1b8', '#f8c9ce'][:n]
            return [hex_to_rgb(c) for c in hex_colors]
        else:
            # 创建从深蓝到淡绿到淡粉的柔和渐变
            from matplotlib.colors import LinearSegmentedColormap
            colors = ['#1e386b', '#4a6fa5', '#6b9dc2', '#c8e5b3', '#d5ebc1', '#f3b1b8']
            cmap = LinearSegmentedColormap.from_list('论文柔和', colors, N=256)
            return [cmap(i / (n - 1)) for i in range(n)]
    if name == '中性色系（信息图适用）':
        # 偏灰的绿色、倾向中性色的配色方案
        hex_colors = ['#9ACD32', '#B3D6B3', '#8FBC8F', '#708090', '#808080', '#696969', '#A9A9A9', '#D3D3D3']
        if n <= len(hex_colors):
            selected_colors = hex_colors[:n]
            return [hex_to_rgb(c) for c in selected_colors]
        else:
            extended_colors = (hex_colors * ((n // len(hex_colors)) + 1))[:n]
            return [hex_to_rgb(c) for c in extended_colors]
    return sns.color_palette(name, n_colors=n)


def _text_color_for_bg(rgb) -> str:
    # rgb can be (r,g,b) in 0..1
    r, g, b = rgb[:3]
    # relative luminance
    lum = 0.2126*r + 0.7152*g + 0.0722*b
    return 'black' if lum > 0.6 else 'white'


def render_pie_figure(
    labels: List[str],
    sizes: List[float],
    colors,
    explode,
    startangle: int,
    wedgeprops: dict,
    center_circle_width: float,
    title: str,
    # 布局与标题控制
    right_gap: float,          # 饼图与右侧色带间距（GridSpec wspace）
    show_title: bool,          # 是否显示图标题（Category Distribution）
    show_legend_title: bool,   # 是否显示右侧色带标题（Category）
    label_mode: str,  # '类别名字' | '数字代号'
    text_mode: str,   # '仅百分比' | '标签+百分比'
    inside_pct_threshold: float,  # percentage threshold for inside text
    show_code_legend_and_table: bool,
    legend_labels: List[str],     # right legend text (category names)
    name_labels: List[str],       # when label_mode == '类别名字', use these names for wedge text
    dpi: int,
    # 字体大小控制
    title_fontsize: int = 16,
    legend_title_fontsize: int = 12,
    legend_text_fontsize: int = 10,
    pie_text_fontsize: int = 10,
):
    n = len(labels)
    total = float(sum(sizes)) if sum(sizes) != 0 else 1.0
    codes = [i+1 for i in range(n)]
    # figure layout sizes
    show_legend = show_code_legend_and_table
    show_table = False  # 取消底部映射表，直接在右侧色条写入类别名字
    fig_w = 8 + (2.2 if show_legend else 0)
    fig_h = 6

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi)
    gs = GridSpec(
        2 if show_table else 1,
        2 if show_legend else 1,
        figure=fig,
        height_ratios=[3, 1] if show_table else None,
        width_ratios=[4, 1] if show_legend else None,
        wspace=float(right_gap),
        hspace=0.10,
    )

    ax_pie = fig.add_subplot(gs[0, 0])
    wedges, _ = ax_pie.pie(
        sizes,
        labels=None,
        autopct=None,
        startangle=startangle,
        colors=colors,
        explode=explode,
        wedgeprops=wedgeprops,
    )
    # 环形
    if center_circle_width > 0:
        centre_circle = plt.Circle((0, 0), center_circle_width, fc='white', ec='none', zorder=3)
        fig.gca().add_artist(centre_circle)

    # 智能百分比与标签
    for i, w in enumerate(wedges):
        pct = 0.0 if total == 0 else sizes[i] / total * 100.0
        if text_mode == '仅百分比':
            txt = f"{pct:.1f}%"
        else:
            tag = name_labels[i] if label_mode == '类别名字' else str(codes[i])
            txt = f"{tag} {pct:.1f}%"

        theta = 0.5 * (w.theta1 + w.theta2)
        rad = math.radians(theta)
        # inside or outside
        if pct >= inside_pct_threshold:
            r = 0.6 if center_circle_width > 0 else 0.7
            ax_pie.text(
                math.cos(rad)*r,
                math.sin(rad)*r,
                txt,
                ha='center', va='center', fontsize=pie_text_fontsize,
            )
        else:
            x = math.cos(rad)
            y = math.sin(rad)
            ax_pie.annotate(
                txt,
                xy=(x, y), xycoords='data',
                xytext=(1.2*x, 1.2*y), textcoords='data',
                ha='center', va='center', fontsize=pie_text_fontsize,
                arrowprops=dict(arrowstyle='-', connectionstyle='angle3', lw=0.8),
            )

    ax_pie.set(aspect='equal')
    if show_title and (title or str(title) == title):
        ax_pie.set_title(title, fontsize=title_fontsize)

    # 右侧纵向色条（写类别名字）
    if show_legend:
        ax_leg = fig.add_subplot(gs[0, 1])
        ax_leg.set_xlim(0, 1)
        ax_leg.set_ylim(0, n)
        for i in range(n):
            y = n - i - 1
            # 减少色带轴内侧留白，使视觉上更贴近饼图
            rect = Rectangle((0.02, y+0.05), 0.96, 0.90, facecolor=colors[i], edgecolor='none')
            ax_leg.add_patch(rect)
            tc = _text_color_for_bg(colors[i])
            # truncate overly long names for aesthetics
            text_val = str(legend_labels[i])
            if len(text_val) > 22:
                text_val = text_val[:21] + '…'
            ax_leg.text(0.5, y+0.5, text_val, ha='center', va='center', color=tc, fontsize=legend_text_fontsize)
        if show_legend_title:
            ax_leg.set_title('Category', fontsize=legend_title_fontsize)
        ax_leg.axis('off')


    fig.tight_layout()
    return fig


def save_pie_figure(fig, save_path: Path, dpi: int, transparent: bool):
    fig.savefig(save_path, dpi=dpi, transparent=transparent, bbox_inches='tight')
    plt.close(fig)


def save_pie_figure_pdf(fig, save_path: Path):
    """保存PDF矢量图版本"""
    fig.savefig(save_path, format='pdf', bbox_inches='tight')
    plt.close(fig)


# ---------------- UI ----------------
st.set_page_config(page_title='扇形图生成器', layout='wide')
st.title('扇形图生成器 — 论文风格（第一版）')

col1, col2 = st.columns([3, 1])
with col2:
    st.markdown('''
    **说明**
    - 默认读取 `categories_count_20.csv`
    - 字体遵循 Times New Roman
    - 导出为高分辨率 PNG，适合放入论文
    ''')

with st.sidebar:
    st.header('数据')
    csv_path = Path(st.text_input('CSV 文件路径', str(DEFAULT_CSV)))
    uploaded = st.file_uploader('或上传 CSV 文件（优先使用上传）', type=['csv'])

    st.header('聚合与排序')
    topk = st.number_input('Top K（其余合并为 Others，0 表示不合并）', min_value=0, value=10, step=1)
    sort_by = st.selectbox('排序方式', ['按值降序', '按值升序', '按标签字母序'])

    st.header('样式')
    palette = st.selectbox('颜色方案', [
        '清新学术（蓝绿粉）',           # 新增：基于新指定颜色
        '论文柔和（三色平衡）',         # 新增：柔和学术风  
        '深蓝浅蓝红色（图片风格）',     # 完全符合图片要求的配色
        '论文调色板（冷暖）', 
        '论文专业配色（深蓝主红辅）',  
        '蓝红渐变（论文级）',          
        '冷暖对比（专业版）',          
        '中性色系（信息图适用）',       
        'Viridis', 
        '深蓝-白-暗红', 
        'tab20'
    ])
    startangle = st.slider('起始角度（度）', min_value=0, max_value=360, value=90, step=1)
    explode_small = st.checkbox('突出最小扇区', value=False)
    ring = st.slider('环形内径比例（0 表示实心，最大 0.8）', min_value=0.0, max_value=0.8, value=0.0, step=0.05)
    edge_color = st.color_picker('扇区边框颜色', '#ffffff')
    edge_width = st.slider('边框宽度', min_value=0.0, max_value=3.0, value=0.5, step=0.1)

    st.header('标签与百分比')
    label_mode = st.radio('扇区标签显示为', ['类别名字', '数字代号'], index=0, help='若选择"数字代号"，将自动在右侧增加纵向色条，并在色块上直接写英文类别名（不再绘制底部映射表）。')
    text_mode = st.radio('扇区文本内容', ['仅百分比', '标签+百分比'], index=0)
    inside_pct_threshold = st.slider('内嵌百分比阈值(%)', min_value=0.0, max_value=20.0, value=6.0, step=0.5)

    st.header('布局与标题')
    right_gap = st.slider('饼图与右侧色带间距', min_value=-0.3, max_value=1.0, value=0.15, step=0.05, help='可设为负值以进一步贴近（甚至略微重叠）')
    show_title = st.checkbox('显示图标题（Category Distribution）', value=True)
    show_legend_title = st.checkbox('显示右侧色带标题（Category）', value=True)

    st.header('字体大小（Times New Roman）')
    title_fontsize = st.slider('图标题字体大小', min_value=8, max_value=32, value=16, step=1)
    legend_title_fontsize = st.slider('右侧色带标题字体大小', min_value=8, max_value=24, value=12, step=1)
    legend_text_fontsize = st.slider('右侧色带文字字体大小', min_value=6, max_value=20, value=10, step=1)
    pie_text_fontsize = st.slider('扇形图内百分比字体大小', min_value=6, max_value=20, value=10, step=1)

    st.header('导出')
    dpi = st.number_input('导出 DPI', min_value=72, max_value=1200, value=300, step=1)
    transparent = st.checkbox('透明背景（PNG）', value=False)
    title = st.text_input('图标题（可选）', 'Category Distribution')

    plot_btn = st.button('生成并导出 PNG')

# 读取数据
if uploaded is not None:
    df = pd.read_csv(uploaded)
else:
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        st.error(f'读取 CSV 失败：{e}')
        st.stop()

candidates_cat, candidates_val = detect_columns(df)
cat_col = st.selectbox('类别列', candidates_cat, index=0)
val_col = st.selectbox('数值列', candidates_val, index=0)
name_candidates = [c for c in df.columns if c != val_col]
name_col = st.selectbox('显示名称列（可选，英文优先）', ['<使用类别列>'] + name_candidates, index=0, help='用于右侧色带与扇区“类别名字”模式下的文本显示；若选择 <使用类别列> 则直接使用类别列文本。')

# 若用户未选名称列，且类别列像数字代号，则自动推断一个更像“英文名称”的列作为显示列
auto_name_hint = None
if name_col == '<使用类别列>' and _numeric_like_ratio(df[cat_col]) > 0.9:
    # 候选：英文/名称相关关键词，且不是数值列
    pref = ['name', 'label', 'category', 'class', 'type']
    for c in name_candidates:
        lc = c.lower()
        if any(k in lc for k in pref) and _numeric_like_ratio(df[c]) < 0.4:
            auto_name_hint = c
            break
    if auto_name_hint:
        st.caption(f'已自动识别 {auto_name_hint} 为显示名称列（可在上方选择覆盖）。')

# 预处理
data = df[[cat_col, val_col]].copy()
data[val_col] = pd.to_numeric(data[val_col], errors='coerce').fillna(0)

# 排序
if sort_by == '按值降序':
    data = data.sort_values(by=val_col, ascending=False)
elif sort_by == '按值升序':
    data = data.sort_values(by=val_col, ascending=True)
else:
    data = data.sort_values(by=cat_col, ascending=True)

# Top-K 聚合
if topk > 0 and data.shape[0] > topk:
    top = data.iloc[:topk].copy()
    others = data.iloc[topk:]
    others_sum = others[val_col].sum()
    # pandas>=2.0 移除了 DataFrame.append，用 concat 代替
    top = pd.concat([top, pd.DataFrame([{cat_col: 'Others', val_col: others_sum}])], ignore_index=True)
    plot_df = top
else:
    plot_df = data

labels = plot_df[cat_col].astype(str).tolist()
if name_col == '<使用类别列>':
    if auto_name_hint is not None:
        # 使用自动识别的英文名称列
        name_series = df.set_index(cat_col).reindex(plot_df[cat_col]).reset_index(drop=True)[auto_name_hint]
        name_labels = name_series.astype(str).fillna('').tolist()
        legend_labels = name_labels
    else:
        legend_labels = labels
        name_labels = labels
else:
    # align name_col with current plot_df ordering
    name_series = df.set_index(cat_col).reindex(plot_df[cat_col]).reset_index(drop=True)[name_col]
    name_labels = name_series.astype(str).fillna('').tolist()
    legend_labels = name_labels
sizes = plot_df[val_col].astype(float).tolist()

# explode
explode = [0.05 if (explode_small and v == min(sizes)) else 0 for v in sizes]

colors = build_palette(palette, len(labels))

wedgeprops = {'linewidth': edge_width, 'edgecolor': edge_color}

# 预览
st.subheader('预览')
show_code_legend_and_table = (label_mode == '数字代号')
fig_preview = render_pie_figure(
    labels=labels,
    sizes=sizes,
    colors=colors,
    explode=explode,
    startangle=int(startangle),
    wedgeprops=wedgeprops,
    center_circle_width=float(ring),
    title=title,
    right_gap=float(right_gap),
    show_title=bool(show_title),
    show_legend_title=bool(show_legend_title),
    label_mode=label_mode,
    text_mode=text_mode,
    inside_pct_threshold=float(inside_pct_threshold),
    show_code_legend_and_table=show_code_legend_and_table,
    legend_labels=legend_labels,
    name_labels=name_labels,
    dpi=150,
    title_fontsize=title_fontsize,
    legend_title_fontsize=legend_title_fontsize,
    legend_text_fontsize=legend_text_fontsize,
    pie_text_fontsize=pie_text_fontsize,
)
st.pyplot(fig_preview)

# 导出
if plot_btn:
    save_path_png = OUTPUT_DIR / 'pie.png'
    save_path_pdf = OUTPUT_DIR / 'pie.pdf'
    
    # 生成PNG版本
    fig_png = render_pie_figure(
        labels=labels,
        sizes=sizes,
        colors=colors,
        explode=explode,
        startangle=int(startangle),
        wedgeprops=wedgeprops,
        center_circle_width=float(ring),
        title=title,
        right_gap=float(right_gap),
        show_title=bool(show_title),
        show_legend_title=bool(show_legend_title),
        label_mode=label_mode,
        text_mode=text_mode,
        inside_pct_threshold=float(inside_pct_threshold),
        show_code_legend_and_table=show_code_legend_and_table,
        legend_labels=legend_labels,
        name_labels=name_labels,
        dpi=int(dpi),
        title_fontsize=title_fontsize,
        legend_title_fontsize=legend_title_fontsize,
        legend_text_fontsize=legend_text_fontsize,
        pie_text_fontsize=pie_text_fontsize,
    )
    
    # 生成PDF版本
    fig_pdf = render_pie_figure(
        labels=labels,
        sizes=sizes,
        colors=colors,
        explode=explode,
        startangle=int(startangle),
        wedgeprops=wedgeprops,
        center_circle_width=float(ring),
        title=title,
        right_gap=float(right_gap),
        show_title=bool(show_title),
        show_legend_title=bool(show_legend_title),
        label_mode=label_mode,
        text_mode=text_mode,
        inside_pct_threshold=float(inside_pct_threshold),
        show_code_legend_and_table=show_code_legend_and_table,
        legend_labels=legend_labels,
        name_labels=name_labels,
        dpi=int(dpi),
        title_fontsize=title_fontsize,
        legend_title_fontsize=legend_title_fontsize,
        legend_text_fontsize=legend_text_fontsize,
        pie_text_fontsize=pie_text_fontsize,
    )
    
    # 保存PNG和PDF
    save_pie_figure(fig_png, save_path_png, int(dpi), transparent)
    save_pie_figure_pdf(fig_pdf, save_path_pdf)
    
    st.success(f'已保存到 {save_path_png} 和 {save_path_pdf}')
    
    # 下载按钮
    col1, col2 = st.columns(2)
    with col1:
        with open(save_path_png, 'rb') as f:
            st.download_button('下载 PNG', f, file_name='pie.png', mime='image/png')
    with col2:
        with open(save_path_pdf, 'rb') as f:
            st.download_button('下载 PDF (矢量图)', f, file_name='pie.pdf', mime='application/pdf')

# 样本明细
with st.expander('数据表（用于论文检查）'):
    st.dataframe(plot_df)
