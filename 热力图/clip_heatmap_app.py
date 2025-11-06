#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit 界面：图像×文本相似度热力图（CLIP）可视化调参
- 覆盖 clip_heatmap.py 中的所有关键参数
- 支持“读取文件直接生成”（similarity.npy 或 embeddings）与“重新编码生成”两种模式
- 支持类别去重/路径配置/对比度增强/百分位裁剪等
- 结果保存到 ./outputs，与 CLI 版本保持一致

运行：
    streamlit run clip_heatmap_app.py
"""
from __future__ import annotations

import io
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Optional

import numpy as np
import streamlit as st
from PIL import Image

# 复用核心逻辑
from clip_heatmap import (
    DEFAULT_IMG_DIR,
    DEFAULT_JSON_DIR,
    OUTPUT_DIR,
    ClipBackend,
    scan_images_and_captions,
    l2_normalize,
    plot_heatmap,
    setup_fonts_times,
)


@dataclass
class UIArgs:
    mode: str  # 'encode' | 'read'
    # 读取模式设置
    read_source: str  # 'similarity' | 'embeddings'
    sim_path: Optional[Path]
    img_emb_path: Optional[Path]
    txt_emb_path: Optional[Path]
    meta_path: Optional[Path]

    json_dir: Path
    img_dir: Path
    limit: int
    sample: int
    seed: int
    device: str
    backend: str
    openclip_arch: str
    openclip_pretrained: str
    st_model: str
    prompt_templates: str
    allow_duplicate_category: bool
    category_source: str
    category_field: str
    on_missing_category: str
    cmap: str
    dpi: int
    plot_transform: str
    gamma: float
    cbar_percentiles: str
    # 字体大小控制
    title_fontsize: int
    axis_label_fontsize: int
    tick_fontsize: int
    colorbar_label_fontsize: int
    tick_interval: int
    use_sequential_labels: bool


def _enhance_for_plot(m: np.ndarray, transform: str, gamma: float) -> np.ndarray:
    m = np.clip(m, 0.0, 1.0).astype(np.float32)
    if transform == 'none':
        return m
    if transform == 'gamma':
        g = max(gamma, 1e-6)
        return np.power(m, g)
    if transform == 'log':
        eps = 1e-6
        num = np.log(eps + m) - math.log(eps)
        den = math.log(1.0 + eps) - math.log(eps)
        return np.clip(num / max(den, 1e-12), 0.0, 1.0)
    if transform == 'row-minmax':
        rmin = m.min(axis=1, keepdims=True)
        rmax = m.max(axis=1, keepdims=True)
        return np.clip((m - rmin) / np.maximum(rmax - rmin, 1e-8), 0.0, 1.0)
    return m


def _simplify_label(s: str) -> str:
    """将如 'img_0007688' / 'img_0007688.jpg' 简化为 5 位数字，如 '07688'；无数字则原样返回。
    规则：提取最后一段连续数字，去掉前导零后按至少 5 位左侧补零（不截断超过 5 位的情况）。"""
    try:
        nums = re.findall(r"\d+", str(s))
        if not nums:
            return str(s)
        num = int(nums[-1])  # 去掉前导零
        return f"{num:05d}"
    except Exception:
        return str(s)


def _simplify_labels(labels: List[str]) -> List[str]:
    return [_simplify_label(x) for x in labels]


def _compute_and_plot(args: UIArgs):
    """重新编码生成模式。"""
    rng = np.random.default_rng(args.seed)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 扫描数据
    imgs, caps, cats = scan_images_and_captions(
        args.img_dir, args.json_dir,
        category_source=args.category_source,
        category_field=args.category_field,
    )
    if not imgs:
        st.error('未找到有效 (图片, caption) 对，请检查目录与 image_caption 字段。')
        return

    # 类别去重与抽样
    if not args.allow_duplicate_category:
        cats_proc = list(cats)
        if args.on_missing_category in ('fallback-parent', 'fallback-stem'):
            for i, c in enumerate(cats_proc):
                if not isinstance(c, str) or not c.strip():
                    cats_proc[i] = imgs[i].parent.name if args.on_missing_category == 'fallback-parent' else imgs[i].stem
        indices_with_cat = [i for i, c in enumerate(cats_proc) if isinstance(c, str) and len(c) > 0]
        if len(indices_with_cat) == 0:
            st.warning('类别去重后唯一类别数为 0，请调整类别来源/字段或允许重复类别。')
            return
        groups: Dict[str, List[int]] = {}
        for i in indices_with_cat:
            groups.setdefault(str(cats_proc[i]), []).append(i)
        unique_indices = [rng.choice(idxs) for idxs in groups.values()]
        selected = list(unique_indices)
        if args.limit and len(selected) > args.limit:
            selected = list(rng.choice(selected, size=args.limit, replace=False))
        if args.sample and len(selected) > args.sample:
            selected = list(rng.choice(selected, size=args.sample, replace=False))
        imgs = [imgs[i] for i in selected]
        caps = [caps[i] for i in selected]
        cats = [cats_proc[i] for i in selected]
    else:
        all_idx = np.arange(len(imgs))
        if args.limit and len(all_idx) > args.limit:
            all_idx = rng.choice(all_idx, size=args.limit, replace=False)
        if args.sample and len(all_idx) > args.sample:
            all_idx = rng.choice(all_idx, size=args.sample, replace=False)
        imgs = [imgs[i] for i in all_idx]
        caps = [caps[i] for i in all_idx]
        cats = [cats[i] for i in all_idx]

    labels = [p.stem for p in imgs]
    labels = _simplify_labels(labels)

    # 加载图片
    pil_images: List[Image.Image] = []
    for p in imgs:
        try:
            pil_images.append(Image.open(p).convert('RGB'))
        except Exception:
            pil_images.append(Image.new('RGB', (224, 224), color=(0, 0, 0)))

    # 编码
    with st.spinner('加载/初始化模型并编码...'):
        backend = ClipBackend(
            device=args.device,
            backend=args.backend,
            openclip_arch=args.openclip_arch,
            openclip_pretrained=args.openclip_pretrained,
            st_model=args.st_model,
        )
        img_emb = backend.encode_images(pil_images)

        # prompt ensembling
        def parse_templates(s: str) -> list[str]:
            raw_map = {
                'raw': '{caption}',
                'photo': 'a photo of {caption}',
                'image': 'an image of {caption}',
                'detailed': 'a detailed photo of {caption}',
            }
            items = [x.strip() for x in (s or '').split(',') if x.strip()]
            out = []
            for it in items:
                out.append(raw_map.get(it, it))
            return out or ['{caption}']

        templates = parse_templates(args.prompt_templates)
        if len(templates) == 1 and templates[0] == '{caption}':
            txt_emb = backend.encode_texts(caps)
        else:
            emb_stack = []
            for tpl in templates:
                texts = [tpl.format(caption=c) for c in caps]
                emb = backend.encode_texts(texts)
                emb = l2_normalize(emb.astype(np.float32))
                emb_stack.append(emb)
            txt_emb = np.mean(np.stack(emb_stack, axis=0), axis=0)

    # 相似度
    img_emb = l2_normalize(img_emb.astype(np.float32))
    txt_emb = l2_normalize(txt_emb.astype(np.float32))
    n = img_emb.shape[0]
    S = np.dot(img_emb, txt_emb.T).astype(np.float32)
    S_norm = (S + 1.0) / 2.0

    # 绘图矩阵变换
    S_plot = _enhance_for_plot(S_norm, args.plot_transform, args.gamma)

    # 色条范围
    vmin, vmax = 0.0, 1.0
    if isinstance(args.cbar_percentiles, str) and args.cbar_percentiles.strip():
        try:
            p1, p2 = [float(x) for x in args.cbar_percentiles.split(',')]
            p1 = max(0.0, min(100.0, p1)); p2 = max(0.0, min(100.0, p2))
            if p2 < p1:
                p1, p2 = p2, p1
            vmin = float(np.percentile(S_plot, p1))
            vmax = float(np.percentile(S_plot, p2))
            if abs(vmax - vmin) < 1e-6:
                vmin, vmax = 0.0, 1.0
        except Exception:
            vmin, vmax = 0.0, 1.0

    # 保存输出并展示
    out_png = OUTPUT_DIR / 'heatmap.png'
    out_pdf = OUTPUT_DIR / 'heatmap.pdf'
    plot_heatmap(
        S_plot,
        labels,
        out_png,
        out_pdf,
        cmap=args.cmap,
        dpi=args.dpi,
        vmin=vmin,
        vmax=vmax,
        title='Cosine Similarity Matrix',
        title_fontsize=args.title_fontsize,
        axis_label_fontsize=args.axis_label_fontsize,
        tick_fontsize=args.tick_fontsize,
        colorbar_label_fontsize=args.colorbar_label_fontsize,
        tick_interval=args.tick_interval,
        use_sequential_labels=args.use_sequential_labels
    )

    # 保存矩阵与统计、设置
    (OUTPUT_DIR / 'embeddings').mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / 'embeddings' / 'image_emb.npy', img_emb)
    np.save(OUTPUT_DIR / 'embeddings' / 'text_emb.npy', txt_emb)
    np.save(OUTPUT_DIR / 'similarity.npy', S)
    np.save(OUTPUT_DIR / 'similarity_norm01.npy', S_norm)

    # 质量评估
    diag_n = np.diag(S_norm)
    offdiag_n = S_norm.copy(); np.fill_diagonal(offdiag_n, np.nan)
    off_n = offdiag_n[~np.isnan(offdiag_n)]
    adv = float(diag_n.mean() - (off_n.mean() if off_n.size else 0.0))
    ratio = float(diag_n.mean() / max((off_n.mean() if off_n.size else 1e-8), 1e-8))

    stats = {
        'n': int(n),
        'diag_norm_mean': float(diag_n.mean()),
        'off_norm_mean': float(off_n.mean()) if off_n.size else None,
        'advantage_mean': adv,
        'advantage_ratio': ratio,
    }
    with open(OUTPUT_DIR / 'plot_settings.json', 'w', encoding='utf-8') as f:
        json.dump({
            'cmap': args.cmap,
            'plot_transform': args.plot_transform,
            'gamma': args.gamma,
            'cbar_percentiles': args.cbar_percentiles,
            'vmin': vmin,
            'vmax': vmax,
        }, f, ensure_ascii=False, indent=2)

    # 展示
    st.subheader('Heatmap')
    st.image(str(out_png))

    st.subheader('统计摘要')
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('样本数 N', stats['n'])
    col2.metric('对角线均值(归一化)', f"{stats['diag_norm_mean']:.3f}")
    col3.metric('非对角线均值(归一化)', 'N/A' if stats['off_norm_mean'] is None else f"{stats['off_norm_mean']:.3f}")
    col4.metric('平均优势(对角-非对角)', f"{stats['advantage_mean']:.3f}")

    # 下载
    with open(out_png, 'rb') as f:
        st.download_button('下载 heatmap.png', f, file_name='heatmap.png', mime='image/png')
    
    # 矢量图下载
    with open(out_pdf, 'rb') as f:
        st.download_button('下载 heatmap.pdf (矢量图)', f, file_name='heatmap.pdf', mime='application/pdf')

    # 元数据
    meta = [
        {
            "index": i,
            "image": str(p),
            "label": labels[i],
            "caption": caps[i],
            "category_name": cats[i],
            "json": str((args.json_dir / f"{Path(p).stem}.json")),
        }
        for i, p in enumerate(imgs)
    ]
    with open(OUTPUT_DIR / 'image_filenames.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with st.expander('样本明细（image/caption/category）'):
        st.dataframe(meta)


def _plot_from_files(args: UIArgs):
    """读取现有文件直接生成热力图。
    支持：
      - read_source == 'similarity'：直接读取 similarity.npy
      - read_source == 'embeddings'：读取 image_emb.npy 与 text_emb.npy 计算相似度
    标签来源：优先读取 meta_path 指定的 image_filenames.json 中的 label；若不存在则使用索引编号。
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    labels: List[str]

    if args.read_source == 'similarity':
        if not args.sim_path or not Path(args.sim_path).exists():
            st.error('未找到 similarity.npy，请检查路径。')
            return
        S = np.load(str(args.sim_path)).astype(np.float32)
        # 标签
        labels = []
        if args.meta_path and Path(args.meta_path).exists():
            try:
                meta = json.loads(Path(args.meta_path).read_text(encoding='utf-8'))
                # 兼容列表/字典两种结构
                if isinstance(meta, list) and meta and 'label' in meta[0]:
                    labels = [str(x.get('label', i)) for i, x in enumerate(meta)]
                elif isinstance(meta, list) and meta and 'image' in meta[0]:
                    # 退化用文件名 stem
                    labels = [Path(str(x.get('image'))).stem for x in meta]
            except Exception:
                labels = []
        if not labels:
            labels = [str(i) for i in range(S.shape[0])]
        labels = _simplify_labels(labels)
    else:
        # embeddings 路径
        if not args.img_emb_path or not args.txt_emb_path:
            st.error('请提供 image_emb.npy 与 text_emb.npy 的路径。')
            return
        if not Path(args.img_emb_path).exists() or not Path(args.txt_emb_path).exists():
            st.error('embeddings 文件不存在，请检查路径。')
            return
        img_emb = np.load(str(args.img_emb_path)).astype(np.float32)
        txt_emb = np.load(str(args.txt_emb_path)).astype(np.float32)
        # 防御性归一化
        img_emb = l2_normalize(img_emb)
        txt_emb = l2_normalize(txt_emb)
        S = np.dot(img_emb, txt_emb.T).astype(np.float32)
        # 标签
        labels = []
        if args.meta_path and Path(args.meta_path).exists():
            try:
                meta = json.loads(Path(args.meta_path).read_text(encoding='utf-8'))
                if isinstance(meta, list) and meta and 'label' in meta[0]:
                    labels = [str(x.get('label', i)) for i, x in enumerate(meta)]
                elif isinstance(meta, list) and meta and 'image' in meta[0]:
                    labels = [Path(str(x.get('image'))).stem for x in meta]
            except Exception:
                labels = []
        if not labels:
            labels = [str(i) for i in range(S.shape[0])]
        labels = _simplify_labels(labels)

    # 归一化到 [0,1]
    S_norm = (S + 1.0) / 2.0
    # 变换（复用本文件实现）
    S_plot = _enhance_for_plot_local(S_norm, args.plot_transform, args.gamma)

    # 色条范围
    vmin, vmax = 0.0, 1.0
    if isinstance(args.cbar_percentiles, str) and args.cbar_percentiles.strip():
        try:
            p1, p2 = [float(x) for x in args.cbar_percentiles.split(',')]
            p1 = max(0.0, min(100.0, p1)); p2 = max(0.0, min(100.0, p2))
            if p2 < p1:
                p1, p2 = p2, p1
            vmin = float(np.percentile(S_plot, p1))
            vmax = float(np.percentile(S_plot, p2))
            if abs(vmax - vmin) < 1e-6:
                vmin, vmax = 0.0, 1.0
        except Exception:
            vmin, vmax = 0.0, 1.0

    out_png = OUTPUT_DIR / 'heatmap.png'
    out_pdf = OUTPUT_DIR / 'heatmap.pdf'
    plot_heatmap(
        S_plot,
        labels,
        out_png,
        out_pdf,
        cmap=args.cmap,
        dpi=args.dpi,
        vmin=vmin,
        vmax=vmax,
        title='Cosine Similarity Matrix',
        title_fontsize=args.title_fontsize,
        axis_label_fontsize=args.axis_label_fontsize,
        tick_fontsize=args.tick_fontsize,
        colorbar_label_fontsize=args.colorbar_label_fontsize,
        tick_interval=args.tick_interval,
        use_sequential_labels=args.use_sequential_labels
    )

    with open(OUTPUT_DIR / 'plot_settings.json', 'w', encoding='utf-8') as f:
        json.dump({
            'mode': 'read',
            'read_source': args.read_source,
            'sim_path': str(args.sim_path) if args.sim_path else None,
            'img_emb_path': str(args.img_emb_path) if args.img_emb_path else None,
            'txt_emb_path': str(args.txt_emb_path) if args.txt_emb_path else None,
            'meta_path': str(args.meta_path) if args.meta_path else None,
            'cmap': args.cmap,
            'plot_transform': args.plot_transform,
            'gamma': args.gamma,
            'cbar_percentiles': args.cbar_percentiles,
            'vmin': vmin,
            'vmax': vmax,
        }, f, ensure_ascii=False, indent=2)

    st.subheader('热力图')
    st.image(str(out_png))

    st.success('已根据现有文件生成热力图，并保存到 outputs。')
    
    # 下载按钮
    with open(out_png, 'rb') as f:
        st.download_button('下载 heatmap.png', f, file_name='heatmap.png', mime='image/png')
    
    # 矢量图下载
    with open(out_pdf, 'rb') as f:
        st.download_button('下载 heatmap.pdf (矢量图)', f, file_name='heatmap.pdf', mime='application/pdf')


# 为 _plot_from_files 复用：本文件中的增强函数（避免闭包命名冲突）
def _enhance_for_plot_local(m: np.ndarray, transform: str, gamma: float) -> np.ndarray:
    return _enhance_for_plot(m, transform, gamma)


# ---------------- UI ----------------
st.set_page_config(page_title='图像×文本相似度热力图（调参）', layout='wide')
setup_fonts_times()  # 确保 Times New Roman

st.title('图像×文本相似度热力图 — 可视化调参')

with st.sidebar:
    st.header('模式')
    mode = st.radio('生成方式', ['读取文件直接生成', '重新编码生成'], index=0)

    # 读取模式设置
    if mode == '读取文件直接生成':
        st.divider()
        st.subheader('读取设置')
        read_source = st.radio('读取来源', ['similarity 矩阵（similarity.npy）', 'embeddings（image_emb.npy + text_emb.npy）'], index=0)
        if read_source.startswith('similarity'):
            sim_path = Path(st.text_input('similarity.npy 路径', str(OUTPUT_DIR / 'similarity.npy')))
            img_emb_path = None
            txt_emb_path = None
        else:
            sim_path = None
            img_emb_path = Path(st.text_input('image_emb.npy 路径', str(OUTPUT_DIR / 'embeddings' / 'image_emb.npy')))
            txt_emb_path = Path(st.text_input('text_emb.npy 路径', str(OUTPUT_DIR / 'embeddings' / 'text_emb.npy')))
        meta_path = Path(st.text_input('元数据（image_filenames.json）路径（可选）', str(OUTPUT_DIR / 'image_filenames.json')))

    st.header('数据与抽样（仅重新编码模式有效）')
    json_dir = Path(st.text_input('JSON 目录', str(DEFAULT_JSON_DIR)))
    img_dir = Path(st.text_input('图片目录', str(DEFAULT_IMG_DIR)))
    limit = st.number_input('limit（第一次下采样）', min_value=0, value=25, step=1)
    sample = st.number_input('sample（第二次下采样）', min_value=0, value=0, step=1)
    seed = st.number_input('随机种子', min_value=0, value=42, step=1)

    st.header('类别策略（仅重新编码模式有效）')
    allow_dup = st.checkbox('允许重复类别（关闭去重）', value=False)
    category_source = st.selectbox('类别来源', ['json','parent','stem'], index=0)
    category_field = st.text_input('JSON 路径（当来源为 json 时）', 'auto')
    on_missing = st.selectbox('缺失类别策略', ['skip','fallback-parent','fallback-stem','allow-empty'], index=0)

    st.header('模型与后端（仅重新编码模式有效）')
    device = st.selectbox('设备 device', ['cpu','cuda'], index=0)
    backend = st.selectbox('编码后端 backend', ['auto','open_clip','st'], index=0)
    openclip_arch = st.text_input('open_clip 架构', 'ViT-B-16')
    openclip_pretrained = st.text_input('open_clip 预训练权重', 'openai')
    st_model = st.text_input('sentence-transformers 模型名', 'clip-ViT-B-32')
    prompt_templates = st.text_input('文本提示模板（逗号分隔）', 'raw,a photo of {caption}')

    st.header('绘图')
    cmap = st.selectbox('色带 colormap', ['blue-white-darkred','rocket','magma','inferno','viridis'], index=0)
    dpi = st.number_input('PNG 分辨率 dpi', min_value=72, value=300, step=1)
    plot_transform = st.selectbox('对比度变换', ['none','log','gamma','row-minmax'], index=1)
    gamma = st.slider('gamma（用于 gamma 变换）', min_value=0.1, max_value=3.0, value=0.5, step=0.1)
    p_low = st.number_input('色条下百分位 p1', min_value=0.0, max_value=100.0, value=2.0, step=0.5)
    p_high = st.number_input('色条上百分位 p2', min_value=0.0, max_value=100.0, value=98.0, step=0.5)
    cbar_percentiles = f"{p_low:.2f},{p_high:.2f}"

    st.header('字体大小（Times New Roman）')
    title_fontsize = st.slider('图标题字体大小', min_value=8, max_value=64, value=16, step=1)
    axis_label_fontsize = st.slider('坐标轴标签字体大小 (Image/Text)', min_value=8, max_value=48, value=12, step=1)
    tick_fontsize = st.slider('坐标刻度字体大小', min_value=6, max_value=40, value=10, step=1)
    colorbar_label_fontsize = st.slider('色条标签字体大小', min_value=8, max_value=40, value=12, step=1)
    
    st.header('坐标显示间隔')
    tick_interval = st.number_input('坐标标签显示间隔（每几个显示一个）', min_value=1, max_value=10, value=1, step=1)
    use_sequential_labels = st.checkbox('使用序号标签 (01, 02, 03...)', value=False, help='勾选后坐标轴显示为 01, 02, 03... 而非图片名称代号')

    run = st.button('生成热力图', type='primary')

if run:
    args = UIArgs(
        mode='读取文件直接生成' if mode == '读取文件直接生成' else '重新编码生成',
        read_source=('similarity' if mode == '读取文件直接生成' and 'similarity' in read_source else ('embeddings' if mode == '读取文件直接生成' else 'similarity')),
        sim_path=(sim_path if mode == '读取文件直接生成' else None),
        img_emb_path=(img_emb_path if mode == '读取文件直接生成' else None),
        txt_emb_path=(txt_emb_path if mode == '读取文件直接生成' else None),
        meta_path=(meta_path if mode == '读取文件直接生成' else None),
        json_dir=json_dir,
        img_dir=img_dir,
        limit=int(limit),
        sample=int(sample),
        seed=int(seed),
        device=device,
        backend=backend,
        openclip_arch=openclip_arch,
        openclip_pretrained=openclip_pretrained,
        st_model=st_model,
        prompt_templates=prompt_templates,
        allow_duplicate_category=allow_dup,
        category_source=category_source,
        category_field=category_field,
        on_missing_category=on_missing,
        cmap=cmap,
        dpi=int(dpi),
        plot_transform=plot_transform,
        gamma=float(gamma),
        cbar_percentiles=cbar_percentiles,
        # 字体大小控制
        title_fontsize=int(title_fontsize),
        axis_label_fontsize=int(axis_label_fontsize),
        tick_fontsize=int(tick_fontsize),
        colorbar_label_fontsize=int(colorbar_label_fontsize),
        tick_interval=int(tick_interval),
        use_sequential_labels=use_sequential_labels,
    )
    if args.mode == '读取文件直接生成':
        _plot_from_files(args)
    else:
        _compute_and_plot(args)
else:
    st.info('请在左侧设置参数后点击“生成热力图”。')
