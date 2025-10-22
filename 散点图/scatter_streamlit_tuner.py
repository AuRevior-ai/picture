import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import os
import glob
import json

st.set_page_config(page_title="散点图可视化微调", layout="wide")
st.title("二维降维结果可视化微调工具")

# 数据加载
st.sidebar.header("数据加载")
data_dir = st.sidebar.text_input("数据文件夹路径", value="scatter_plots_category")

# 支持多种数据格式
category_ids = None
coordinates = None

# 1) 优先查找以方法命名的 *.npy 成对文件
pair_options = []  # (label, coord_path, cate_path)

# 通用最新文件（无后缀）
coord_default = os.path.join(data_dir, "coordinates.npy")
cate_default = os.path.join(data_dir, "category_ids.npy")
if os.path.exists(coord_default) and os.path.exists(cate_default):
    pair_options.append(("最新结果 (coordinates.npy)", coord_default, cate_default))

# 其他成对文件
for coord_path in sorted(glob.glob(os.path.join(data_dir, "coordinates_*.npy"))):
    suffix = os.path.basename(coord_path).replace("coordinates_", "")
    cate_path = os.path.join(data_dir, f"category_ids_{suffix}")
    if os.path.exists(cate_path):
        label = suffix.replace('.npy', '')
        pair_options.append((label, coord_path, cate_path))

load_mode = st.sidebar.radio("选择数据来源", ["npy文件", "目录中的JSON", "上传JSON文件"], index=0 if pair_options else 2)

if load_mode == "npy文件" and pair_options:
    labels = [opt[0] for opt in pair_options]
    choice = st.sidebar.selectbox("选择结果集", labels)
    sel = pair_options[labels.index(choice)]
    coordinates = np.load(sel[1])
    category_ids = np.load(sel[2])
    st.success(f"已加载 numpy 结果集: {choice}")
elif load_mode == "目录中的JSON":
    # 2) 退回到 json 文件（仅当包含所需字段时）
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
        jf = st.sidebar.selectbox("选择包含坐标与类别的JSON", valid_json)
        with open(os.path.join(data_dir, jf), 'r', encoding='utf-8') as f:
            data = json.load(f)
        coordinates = np.array(data.get('coordinates') or data.get('coords_2d'))
        category_ids = np.array(data.get('category_ids'))
        st.success(f"已加载 {jf} 降维结果！")
elif load_mode == "上传JSON文件":
    uploaded = st.sidebar.file_uploader("上传包含 coordinates/category_ids 的 JSON 文件", type=["json"])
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
                st.success(f"已从上传文件加载 {len(category_ids)} 个样本！")
                # 可选：保存到当前目录，便于后续复用
                if st.sidebar.checkbox("将上传数据保存为 .npy 到当前目录"):
                    try:
                        np.save(os.path.join(data_dir, "coordinates.npy"), coordinates)
                        np.save(os.path.join(data_dir, "category_ids.npy"), category_ids)
                        st.sidebar.success("已保存为 coordinates.npy / category_ids.npy！")
                    except Exception as e:
                        st.sidebar.error(f"保存失败: {e}")
            else:
                st.error("该JSON未包含有效的 coordinates/category_ids 数组字段，请检查文件结构。")
        except Exception as e:
            st.error(f"解析JSON失败: {e}")

if coordinates is None or category_ids is None:
    st.warning("未找到可用数据。请先运行 image_caption_scatter1.py 生成 scatter_plots_category 目录下的 *.npy 文件，或提供包含 coordinates/category_ids 的 JSON 文件。")
    st.stop()

# 形状与有效性检查
coordinates = np.asarray(coordinates)
category_ids = np.asarray(category_ids)
if coordinates.ndim != 2 or coordinates.shape[1] != 2:
    st.error(f"坐标数据形状无效: {coordinates.shape}，期望 (N, 2)")
    st.stop()
if category_ids.ndim == 0:
    st.error("类别ID读取到标量（0维数组），该JSON不包含有效的 category_ids 列表。请改用 *.npy 文件或正确的JSON格式。")
    st.stop()
category_ids = category_ids.reshape(-1)
if coordinates.shape[0] != category_ids.shape[0]:
    n = min(coordinates.shape[0], category_ids.shape[0])
    st.warning(f"坐标与类别数量不一致，已自动对齐前 {n} 个样本。")
    coordinates = coordinates[:n]
    category_ids = category_ids[:n]

# 参数微调区
st.sidebar.header("可视化参数微调")
cmap = st.sidebar.selectbox("颜色渐变方案", ['viridis', 'plasma', 'magma', 'cividis', 'inferno', 'turbo', 'rainbow'])
alpha = st.sidebar.slider("点的透明度 (alpha)", 0.1, 1.0, 0.8, 0.05)
size = st.sidebar.slider("点的大小 (s)", 10, 200, 60, 5)
edge_color = st.sidebar.color_picker("边框颜色", value="#FFFFFF")
background_color = st.sidebar.color_picker("背景色", value="#F8F8F8")

# 绘图
fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor(background_color)
ax.set_facecolor(background_color)

unique_categories = np.unique(category_ids)
category_to_num = {cat: i for i, cat in enumerate(unique_categories)}
# 将可能的 numpy 类型转成可hash的 Python 标量
color_values = np.array([category_to_num.get((int(cat) if np.issubdtype(type(cat), np.integer) or str(cat).isdigit() else cat), 0)
                         for cat in category_ids])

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

cbar = fig.colorbar(scatter, ax=ax, label='类别ID')
if len(unique_categories) > 10:
    tick_positions = [0, len(unique_categories)//2, len(unique_categories)-1]
    tick_labels = [str(unique_categories[0]), str(unique_categories[len(unique_categories)//2]), str(unique_categories[-1])]
else:
    tick_positions = range(len(unique_categories))
    tick_labels = [str(cat) for cat in unique_categories]
cbar.set_ticks(tick_positions)
cbar.set_ticklabels(tick_labels)

ax.set_xlabel("降维第一维", fontsize=14)
ax.set_ylabel("降维第二维", fontsize=14)
ax.set_title("降维结果散点图 (可交互微调)", fontsize=16)
ax.grid(True, alpha=0.3)

st.pyplot(fig)

st.info("你可以在左侧栏实时调整颜色、透明度、点大小等参数，观察不同可视化效果！")