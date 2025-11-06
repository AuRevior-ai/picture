import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib import font_manager
import os
import glob
import json
from io import BytesIO

st.set_page_config(page_title="散点图调参器", layout="wide")

def setup_fonts_times():
    """Use Times New Roman and enlarge default font sizes for publication-ready figures."""
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams.get('font.serif', [])
    mpl.rcParams['axes.unicode_minus'] = False
    mpl.rcParams.update({
        'axes.titlesize': 18,
        'axes.labelsize': 14,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'legend.fontsize': 12,
    })


setup_fonts_times()
st.title("二维嵌入散点图调参")

# Data loading
st.sidebar.header("数据加载")
data_dir = st.sidebar.text_input("数据目录", value="scatter_plots_category")

# 支持多种数据格式
category_ids = None
coordinates = None
meta_method = None   # pca/tsne/umap
meta_encoding = None # sentence_bert/tfidf

# 1) Prefer paired *.npy files named by method
pair_options = []  # (label, coord_path, cate_path)

# Generic latest pair
coord_default = os.path.join(data_dir, "coordinates.npy")
cate_default = os.path.join(data_dir, "category_ids.npy")
if os.path.exists(coord_default) and os.path.exists(cate_default):
    pair_options.append(("最新结果 (coordinates.npy)", coord_default, cate_default))

# Other pairs
for coord_path in sorted(glob.glob(os.path.join(data_dir, "coordinates_*.npy"))):
    suffix = os.path.basename(coord_path).replace("coordinates_", "")
    cate_path = os.path.join(data_dir, f"category_ids_{suffix}")
    if os.path.exists(cate_path):
        label = suffix.replace('.npy', '')
        pair_options.append((label, coord_path, cate_path))

# 以中文显示选项，但内部保持英文键值以兼容逻辑
_mode_map = {
    "NPY 文件": "NPY files",
    "目录中的 JSON": "JSON in directory",
    "上传 JSON": "Upload JSON",
}
_mode_label = st.sidebar.radio("数据来源", list(_mode_map.keys()), index=(0 if pair_options else 2))
load_mode = _mode_map[_mode_label]

if load_mode == "NPY files" and pair_options:
    labels = [opt[0] for opt in pair_options]
    choice = st.sidebar.selectbox("选择结果集", labels)
    sel = pair_options[labels.index(choice)]
    coordinates = np.load(sel[1])
    category_ids = np.load(sel[2])
    st.success(f"已加载 Numpy 结果集：{choice}")
    # 从选择的标签推断 method / encoding（如 tsne_sentence_bert）
    parts = choice.split('_')
    if parts and parts[0].lower() in {"pca","tsne","umap"}:
        meta_method = parts[0].lower()
        meta_encoding = '_'.join(parts[1:]) if len(parts) > 1 else None
    else:
    # Try read meta from latest JSON
        latest_json = os.path.join(data_dir, "coordinates_latest.json")
        if os.path.exists(latest_json):
            try:
                with open(latest_json, 'r', encoding='utf-8') as f:
                    jd = json.load(f)
                meta_method = (jd.get('method') or '').lower() or None
                meta_encoding = (jd.get('encoding') or '').lower() or None
            except Exception:
                pass
elif load_mode == "JSON in directory":
    # 2) Fallback to JSON files (must contain coordinates & category_ids)
    json_files = sorted([f for f in os.listdir(data_dir) if f.endswith(".json")])
    valid_json = []
    for jf in json_files:
        try:
            with open(os.path.join(data_dir, jf), 'r', encoding='utf-8') as f:
                data = json.load(f)
            coords = data.get('coordinates') or data.get('coords_2d')
            cates = data.get('category_ids')
            if isinstance(coords, list) and len(coords) > 0 and isinstance(cates, list) and len(cates) > 0:
                valid_json.append(jf)
        except Exception:
            pass
    if valid_json:
        jf = st.sidebar.selectbox("选择包含坐标/类别的 JSON", valid_json)
        with open(os.path.join(data_dir, jf), 'r', encoding='utf-8') as f:
            data = json.load(f)
        coordinates = np.array(data.get('coordinates') or data.get('coords_2d'))
        category_ids = np.array(data.get('category_ids'))
        meta_method = (data.get('method') or '').lower() or None
        meta_encoding = (data.get('encoding') or '').lower() or None
        st.success(f"已加载嵌入结果：{jf}")
elif load_mode == "Upload JSON":
    uploaded = st.sidebar.file_uploader("上传含 coordinates/category_ids 的 JSON", type=["json"])
    if uploaded is not None:
        try:
            # UploadedFile -> bytes -> str -> json
            text = uploaded.getvalue().decode('utf-8', errors='ignore')
            data = json.loads(text)
            coords = data.get('coordinates') or data.get('coords_2d')
            cates = data.get('category_ids')
            if isinstance(coords, list) and len(coords) > 0 and isinstance(cates, list) and len(cates) > 0:
                coordinates = np.array(coords)
                category_ids = np.array(cates)
                meta_method = (data.get('method') or '').lower() or None
                meta_encoding = (data.get('encoding') or '').lower() or None
                st.success(f"从上传文件加载 {len(category_ids)} 条样本！")
                # 可选：保存到当前目录，便于后续复用
                if st.sidebar.checkbox("将上传数据保存为 .npy 到当前目录"):
                    try:
                        np.save(os.path.join(data_dir, "coordinates.npy"), coordinates)
                        np.save(os.path.join(data_dir, "category_ids.npy"), category_ids)
                        st.sidebar.success("已保存为 coordinates.npy / category_ids.npy！")
                    except Exception as e:
                        st.sidebar.error(f"保存失败：{e}")
            else:
                st.error("JSON 不包含有效的 coordinates/category_ids 数组。")
        except Exception as e:
            st.error(f"解析 JSON 失败：{e}")

if coordinates is None or category_ids is None:
    st.warning("未找到数据。请先运行 image_caption_scatter1.py 在 scatter_plots_category 下生成 *.npy，或提供包含 coordinates/category_ids 的 JSON。")
    st.stop()

# 形状与有效性检查
coordinates = np.asarray(coordinates)
category_ids = np.asarray(category_ids)
if coordinates.ndim != 2 or coordinates.shape[1] != 2:
    st.error(f"坐标 shape 非法：{coordinates.shape}，期望 (N, 2)")
    st.stop()
if category_ids.ndim == 0:
    st.error("category_ids 是 0 维标量，JSON 格式不正确。请使用 *.npy 或合规 JSON。")
    st.stop()
category_ids = category_ids.reshape(-1)
if coordinates.shape[0] != category_ids.shape[0]:
    n = min(coordinates.shape[0], category_ids.shape[0])
    st.warning(f"坐标与类别数量不一致；已自动对齐为前 {n} 条。")
    coordinates = coordinates[:n]
    category_ids = category_ids[:n]

# Tuning controls
st.sidebar.header("可视化参数")
cmap = st.sidebar.selectbox("颜色映射", ['viridis', 'plasma', 'magma', 'cividis', 'inferno', 'turbo', 'rainbow'])
alpha = st.sidebar.slider("点透明度", 0.1, 1.0, 0.8, 0.05)
size = st.sidebar.slider("点大小", 10, 200, 60, 5)
edge_color = st.sidebar.color_picker("边缘颜色", value="#FFFFFF")
background_color = st.sidebar.color_picker("背景色", value="#F8F8F8")
bg_scope = st.sidebar.radio("背景应用范围", ["仅绘图区", "整张图像"], index=0, horizontal=True)

st.sidebar.header("字体大小控制（Times New Roman）")
title_fontsize = st.sidebar.slider("图标题字体大小", 8, 64, 18, 1)
axis_label_fontsize = st.sidebar.slider("坐标轴标签字体大小 (tsne dim1/dim2)", 8, 48, 14, 1)
tick_fontsize = st.sidebar.slider("坐标刻度字体大小", 6, 40, 12, 1)
colorbar_label_fontsize = st.sidebar.slider("色条标签字体大小 (Category ID)", 8, 40, 12, 1)
colorbar_tick_fontsize = st.sidebar.slider("色条刻度字体大小", 6, 40, 10, 1)

# 绘图
fig, ax = plt.subplots(figsize=(12, 8))
if bg_scope == "仅绘图区":
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor(background_color)
else:
    fig.patch.set_facecolor(background_color)
    ax.set_facecolor(background_color)

unique_categories = np.unique(category_ids)
category_to_num = {cat: i for i, cat in enumerate(unique_categories)}
# 将可能的 numpy 类型转成可hash的 Python 标量
color_values = np.array([category_to_num.get((int(cat) if np.issubdtype(type(cat), np.integer) or str(cat).isdigit() else cat), 0)
                         for cat in category_ids])

# 侧边栏信息展示，按目标图片样式
total_samples = int(coordinates.shape[0])
num_categories = int(len(unique_categories))

def pretty_method(m):
    m = (m or '').lower()
    return {'pca':'PCA','tsne':'TSNE','umap':'UMAP'}.get(m, 'EMBEDDING')

def pretty_encoding(e):
    e = (e or '').lower()
    if e == 'sentence_bert':
        return 'SENTENCE BERT'
    if e == 'tfidf':
        return 'TFIDF'
    return e.upper() if e else ''

method_label = pretty_method(meta_method)
encoding_label = pretty_encoding(meta_encoding)

st.sidebar.markdown("### 按类别分组的描述散点图")
st.sidebar.markdown(f"方法：**{method_label}**  ")
st.sidebar.markdown(f"样本数：**{total_samples}**，类别数：**{num_categories}**")

scatter = ax.scatter(
    coordinates[:, 0],
    coordinates[:, 1],
    c=color_values,
    cmap=cmap,
    alpha=alpha,
    s=size,
    edgecolors=edge_color,
    linewidth=0.5
)

cbar = fig.colorbar(scatter, ax=ax, label='Category ID')
cbar.set_label('Category ID', fontsize=colorbar_label_fontsize)
if len(unique_categories) > 10:
    tick_positions = [0, len(unique_categories)//2, len(unique_categories)-1]
    tick_labels = [str(unique_categories[0]), str(unique_categories[len(unique_categories)//2]), str(unique_categories[-1])]
else:
    tick_positions = range(len(unique_categories))
    tick_labels = [str(cat) for cat in unique_categories]
cbar.set_ticks(tick_positions)
cbar.set_ticklabels(tick_labels)
cbar.ax.tick_params(labelsize=colorbar_tick_fontsize)

ax.set_xlabel(f"{method_label} Dim 1", fontsize=axis_label_fontsize)
ax.set_ylabel(f"{method_label} Dim 2", fontsize=axis_label_fontsize)
ax.tick_params(axis='both', which='major', labelsize=tick_fontsize)
ax.set_title(f"Caption Embeddings by Category\nSamples: {total_samples}, Categories: {num_categories}", fontsize=title_fontsize)
ax.grid(True, alpha=0.3)

st.pyplot(fig)

# —— 保存图片功能 ——
st.divider()
st.subheader("导出")
default_name = f"tuned_{(method_label or 'scatter').lower()}_{(encoding_label or '').replace(' ', '_').lower()}.png".replace('__','_')

# 下载按钮（内存中生成PNG和PDF）
buf_png = BytesIO()
fig.savefig(buf_png, format='png', dpi=300, bbox_inches='tight')
buf_png.seek(0)

buf_pdf = BytesIO()
fig.savefig(buf_pdf, format='pdf', bbox_inches='tight')
buf_pdf.seek(0)

col1, col2 = st.columns(2)
with col1:
    st.download_button(
        label="下载 PNG",
        data=buf_png,
        file_name=default_name,
        mime="image/png"
    )
with col2:
    pdf_name = default_name.replace('.png', '.pdf')
    st.download_button(
        label="下载 PDF (矢量图)",
        data=buf_pdf,
        file_name=pdf_name,
        mime="application/pdf"
    )

# 保存到磁盘（data_dir）
with st.sidebar.expander("保存到磁盘", expanded=False):
    save_name = st.text_input("文件名", value=default_name, key="save_name")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("保存PNG", use_container_width=True):
            try:
                out_path = os.path.join(data_dir, save_name)
                fig.savefig(out_path, dpi=300, bbox_inches='tight')
                st.success(f"PNG已保存：{out_path}")
            except Exception as e:
                st.error(f"保存失败：{e}")
    with col2:
        if st.button("保存PDF", use_container_width=True):
            try:
                pdf_save_name = save_name.replace('.png', '.pdf')
                out_path = os.path.join(data_dir, pdf_save_name)
                fig.savefig(out_path, format='pdf', bbox_inches='tight')
                st.success(f"PDF已保存：{out_path}")
            except Exception as e:
                st.error(f"保存失败：{e}")

st.info("可在侧边栏实时调整颜色映射、透明度、点大小、边缘与背景色；图中的轴标题与标题保持英文。")