#!/usr/bin/env python3
"""
图像-文本相似度热力图（CLIP）

- 扫描 当前目录下 `img/` 文件夹中的图片
- 为每张图片在 `../json/` 中查找同名 .json，取键 `image_caption` 作为文本
- 为空的 caption 跳过
- 使用 CLIP 编码图像与文本，计算 N×N 余弦相似度矩阵
- 输出至 `./outputs/`：
  - image_filenames.json：参与计算的图片文件名与caption
  - image_emb.npy / text_emb.npy
  - similarity.npy（N×N）
  - heatmap.png / heatmap.pdf
  - stats.json（对角线/非对角线统计、低对角样本）

依赖：
- 首选：sentence-transformers（模型 clip-ViT-B-32）
- 备选：open_clip_torch（ViT-B-32 openai）

使用：
  python clip_heatmap.py
可选参数：
  --json-dir d:/.../json  指定 json 目录（默认：脚本所在目录的上级 `../json`）
  --img-dir  ./img        指定 图片目录（默认：./img）
    --limit    0            从所有“有 image_caption 的样本”中随机抽取N张（默认0表示不限、全用）
    --cmap     rocket       热力图配色（rocket/magma/inferno/viridis 等），默认 rocket（黑→红→橙→浅）
  --dpi      300          导出PNG dpi
    --seed     42           随机种子（控制抽样复现）
    --backend  auto         编码后端：auto|open_clip|st（sentence-transformers）
    --openclip-arch ViT-B-16   open_clip 架构（如 ViT-B-16, ViT-B-32, ViT-L-14）
    --openclip-pretrained openai  open_clip 预训练权重（如 openai）
    --st-model clip-ViT-B-32  sentence-transformers 模型名
    --prompt-templates raw,a photo of {caption}
                                                文本提示模板（逗号分隔）；支持关键字 raw/photo/image/detailed 或自定义含 {caption} 的模板；会对多模板编码后取平均
"""

from __future__ import annotations

import os
import json
import math
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

# -------------- 配置 --------------
DEFAULT_IMG_DIR = Path(__file__).parent / "img"
DEFAULT_JSON_DIR = (Path(__file__).parent.parent / "json")
OUTPUT_DIR = Path(__file__).parent / "outputs"

# -------------- 字体 --------------

def setup_fonts_times():
    """强制使用 Times New Roman。
    提示：请将图中所有文本保持英文，避免 Times 不含的中文字符触发字体回退。
    """
    mpl.rcParams['path.simplify'] = False
    # 直接将主字体设为 Times New Roman，避免被 seaborn 覆盖到 sans-serif
    mpl.rcParams['font.family'] = ['Times New Roman']
    # 同时把 serif 与 sans-serif 备选的第一项也放 Times，增强稳健性
    mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams.get('font.serif', [])
    mpl.rcParams['font.sans-serif'] = ['Times New Roman'] + mpl.rcParams.get('font.sans-serif', [])
    mpl.rcParams['axes.unicode_minus'] = False
    # 放大字号
    mpl.rcParams.update({
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
    })

# -------------- 编码后端 --------------

class ClipBackend:
    def __init__(self, device: str = "cpu", *, backend: str = 'auto', openclip_arch: str = 'ViT-B-16', openclip_pretrained: str = 'openai', st_model: str = 'clip-ViT-B-32') -> None:
        self.device = device
        self.backend = None
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self.openclip_arch = openclip_arch
        self.openclip_pretrained = openclip_pretrained
        self.st_model = st_model
        self._init_backend(backend)

    def _init_backend(self, prefer: str = 'auto'):
        # 优先顺序：用户指定 > auto(open_clip优先)
        tried = []
        if prefer in ('open_clip', 'auto'):
            try:
                import open_clip
                self.backend = 'open_clip'
                self.model, self.preprocess, _ = open_clip.create_model_and_transforms(self.openclip_arch, pretrained=self.openclip_pretrained, device=self.device)
                self.tokenizer = open_clip.get_tokenizer(self.openclip_arch)
                return
            except Exception as e:
                tried.append(f"open_clip({self.openclip_arch},{self.openclip_pretrained}): {e}")
        if prefer in ('st', 'auto'):
            try:
                from sentence_transformers import SentenceTransformer
                self.backend = 'st'
                self.model = SentenceTransformer(self.st_model, device=self.device)
                return
            except Exception as e:
                tried.append(f"sentence-transformers({self.st_model}): {e}")
        raise RuntimeError("未找到可用的 CLIP 后端，请安装 sentence-transformers 或 open_clip_torch。尝试：\n" + "\n".join(tried))

    def encode_images(self, pil_images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        import torch
        if self.backend == 'st':
            # Sentence-Transformers 直接编码 PIL 列表
            embs = self.model.encode(pil_images, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=False)
            return np.asarray(embs, dtype=np.float32)
        else:  # open_clip
            self.model.eval()
            xs = []
            for img in pil_images:
                xs.append(self.preprocess(img).unsqueeze(0))
            x = torch.cat(xs, dim=0).to(self.device)
            with torch.no_grad():
                embs = self.model.encode_image(x)
            return embs.cpu().numpy().astype(np.float32)

    def encode_texts(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        import torch
        if self.backend == 'st':
            embs = self.model.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True, normalize_embeddings=False)
            return np.asarray(embs, dtype=np.float32)
        else:
            self.model.eval()
            toks = self.tokenizer(texts)
            toks = toks.to(self.device)
            with torch.no_grad():
                embs = self.model.encode_text(toks)
            return embs.cpu().numpy().astype(np.float32)

# -------------- 数据扫描与过滤 --------------

def _get_by_path(data: Any, path: str) -> Any:
    """支持简单路径访问：
    - key.key 形式
    - list 索引：annotations[0].category_name
    - list 通配：annotations[].category_name（返回第一个非空字符串）
    返回 None 或 找到的值。
    """
    cur: Any = data
    parts = [p for p in path.split('.') if p]
    try:
        for i, p in enumerate(parts):
            if p.endswith('[]'):
                key = p[:-2]
                cur = cur.get(key, [])
                if isinstance(cur, list):
                    # 找到第一个非空字符串或非 None 的下一级值
                    rest = '.'.join(parts[i + 1:])
                    for item in cur:
                        if not rest:
                            if item:
                                return item
                            continue
                        val = _get_by_path(item, rest)
                        if isinstance(val, str) and val.strip():
                            return val
                        if val is not None:
                            return val
                    return None
                return None
            elif '[' in p and p.endswith(']'):
                key, idx_str = p[:-1].split('[', 1)
                idx = int(idx_str)
                cur = cur.get(key, [])
                cur = cur[idx]
            else:
                # 普通 dict 访问
                if isinstance(cur, dict):
                    cur = cur.get(p, None)
                else:
                    return None
        return cur
    except Exception:
        return None


def scan_images_and_captions(
    img_dir: Path,
    json_dir: Path,
    *,
    category_source: str = 'json',
    category_field: str = 'auto',
) -> Tuple[List[Path], List[str], List[str]]:
    img_dir = Path(img_dir)
    json_dir = Path(json_dir)
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    files = [p for p in sorted(img_dir.glob('*')) if p.suffix.lower() in exts]
    kept_imgs: List[Path] = []
    captions: List[str] = []
    categories: List[str] = []
    for p in files:
        base = p.stem
        j = json_dir / f"{base}.json"
        if not j.exists():
            continue
        try:
            data = json.loads(j.read_text(encoding='utf-8'))
            cap = str(data.get('image_caption', '')).strip()
            if not cap:
                continue
            # 类别提取
            cat = ''
            if category_source == 'json':
                if category_field and category_field != 'auto':
                    val = _get_by_path(data, category_field)
                    if isinstance(val, str):
                        cat = val.strip()
                    elif val is not None:
                        cat = str(val).strip()
                else:
                    # auto: 先尝试顶层，再尝试 annotations[].category_name
                    val = data.get('category_name', None)
                    if isinstance(val, str) and val.strip():
                        cat = val.strip()
                    else:
                        val = _get_by_path(data, 'annotations[].category_name')
                        if isinstance(val, str) and val.strip():
                            cat = val.strip()
                        else:
                            # 再尝试 annotations[0].category_name
                            val = _get_by_path(data, 'annotations[0].category_name')
                            if isinstance(val, str) and val.strip():
                                cat = val.strip()
            elif category_source == 'parent':
                cat = p.parent.name
            elif category_source == 'stem':
                cat = p.stem

            kept_imgs.append(p)
            captions.append(cap)
            categories.append(cat)
        except Exception:
            continue
    return kept_imgs, captions, categories

# -------------- 相似度计算 --------------

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

# -------------- 作图 --------------

def _build_cmap(name: str):
    """构建色带；支持自定义 'blue-white-darkred'（深蓝→白→暗红）。"""
    name = (name or '').strip()
    if name in {'rocket','mako','flare','crest'}:
        return sns.color_palette(name, as_cmap=True)
    # 自定义：深蓝 → 白色 → 暗红
    if name in {'blue-white-darkred', 'bwrd', 'deepblue-white-darkred'}:
        colors = ['#08306b', '#ffffff', '#7f0000']
        return LinearSegmentedColormap.from_list('blue_white_darkred', colors, N=256)
    # 退回到 matplotlib 现有注册名
    return name


def plot_heatmap(
    S: np.ndarray,
    labels: List[str],
    out_png: Path,
    out_pdf: Path | None = None,
    cmap: str = 'rocket',
    dpi: int = 300,
    *,
    vmin: float = 0.0,
    vmax: float = 1.0,
    title: str | None = None,
    title_fontsize: int = 16,
    axis_label_fontsize: int = 12,
    tick_fontsize: int = 10,
    colorbar_label_fontsize: int = 12,
    tick_interval: int = 1,
    use_sequential_labels: bool = False,
):
    # 先应用 seaborn 主题，再强制字体为 Times New Roman（避免被主题覆盖）
    sns.set_theme(style='white')
    setup_fonts_times()
    fig, ax = plt.subplots(figsize=(10, 8), dpi=dpi)
    # 归一化到 [0,1] 的矩阵直接绘制；色条范围可调
    cm = _build_cmap(cmap)
    im = ax.imshow(S, cmap=cm, vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    # 根据需求移除右侧竖排的色条标签文字
    # 原为：cbar.set_label('Cosine similarity (normalized)', rotation=270, labelpad=18, fontsize=colorbar_label_fontsize)
    ticks = np.linspace(vmin, vmax, 6)
    cbar.set_ticks(ticks)
    cbar.set_ticklabels([f"{t:.2f}" for t in ticks])
    cbar.ax.tick_params(labelsize=tick_fontsize)

    ax.set_title(title or 'Image × Text Similarity Heatmap (CLIP)', fontsize=title_fontsize)
    n = len(labels)
    if n <= 40:
        # 应用间隔显示避免重叠
        tick_indices = list(range(0, n, max(1, tick_interval)))
        
        if use_sequential_labels:
            # 使用序号标签 01, 02, 03...
            tick_labels = [f"{i+1:02d}" for i in tick_indices]
        else:
            # 使用原始标签
            tick_labels = [labels[i] for i in tick_indices]
            
        ax.set_xticks(tick_indices)
        ax.set_yticks(tick_indices)
        ax.set_xticklabels(tick_labels, rotation=45, ha='right', fontsize=tick_fontsize)
        ax.set_yticklabels(tick_labels, fontsize=tick_fontsize)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_xlabel('Text (caption)', fontsize=axis_label_fontsize)
    ax.set_ylabel('Image', fontsize=axis_label_fontsize)
    fig.tight_layout()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight', dpi=dpi)
    if out_pdf is not None:
        fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)

# -------------- 主流程 --------------

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--json-dir', type=str, default=str(DEFAULT_JSON_DIR))
    parser.add_argument('--img-dir', type=str, default=str(DEFAULT_IMG_DIR))
    parser.add_argument('--limit', type=int, default=0, help='从所有有效样本中随机抽取 N 张（0 表示不限，全量）')
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--cmap', type=str, default='blue-white-darkred', help='colormap for heatmap; 支持 rocket/magma/inferno/viridis 以及自定义 blue-white-darkred（深蓝→白→暗红）')
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--sample', type=int, default=200, help='随机抽样数量；0 表示使用全部')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（控制抽样复现）')
    parser.add_argument('--backend', type=str, default='auto', choices=['auto','open_clip','st'], help='编码后端')
    parser.add_argument('--openclip-arch', type=str, default='ViT-B-16', help='open_clip 模型架构')
    parser.add_argument('--openclip-pretrained', type=str, default='openai', help='open_clip 预训练权重')
    parser.add_argument('--st-model', type=str, default='clip-ViT-B-32', help='sentence-transformers 模型名')
    parser.add_argument('--prompt-templates', type=str, default='raw,a photo of {caption}', help='逗号分隔模板，含 {caption} 或关键字 raw/photo/image/detailed')
    parser.add_argument('--allow-duplicate-category', action='store_true', help='允许同一类别出现多次；默认不允许（按 category_name 去重抽样）')
    parser.add_argument('--category-source', type=str, default='json', choices=['json','parent','stem'], help='类别来源：json(默认)/parent/ stem')
    parser.add_argument('--category-field', type=str, default='auto', help='当来源为 json 时，从 JSON 中提取类别的路径；示例：annotations[].category_name 或 annotations[0].name；auto 为自动探测')
    parser.add_argument('--on-missing-category', type=str, default='skip', choices=['skip','fallback-parent','fallback-stem','allow-empty'], help='启用类别去重时，若类别缺失的处理策略')
    # 可视化增强/对比度控制
    parser.add_argument('--plot-transform', type=str, default='none', choices=['none','log','gamma','row-minmax'], help='在绘图前对相似度矩阵进行变换以增强对比度')
    parser.add_argument('--gamma', type=float, default=0.5, help='plot-transform=gamma 时的幂指数（<1 增强高值差异）')
    parser.add_argument('--cbar-percentiles', type=str, default='', help='例如 2,98 表示将色条范围设置为矩阵的第2~98百分位，增强对比度；留空表示使用 [0,1]')
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    json_dir = Path(args.json_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"扫描图片：{img_dir}")
    print(f"匹配 JSON：{json_dir}")
    imgs, caps, cats = scan_images_and_captions(
        img_dir,
        json_dir,
        category_source=args.category_source,
        category_field=args.category_field,
    )
    if not imgs:
        print("未找到有效的 (图片, caption) 对。请确认 img 目录与 json 目录对应，并且 image_caption 非空。")
        return
    # 类别去重逻辑：默认不允许重复类别（根据 category_name），可用 --allow-duplicate-category 关闭
    rng = np.random.default_rng(args.seed)
    if not args.allow_duplicate_category:
        # 仅保留具有非空类别名的样本
        # 缺失类别时根据策略补充
        cats_proc = list(cats)
        if args.on_missing_category in ('fallback-parent', 'fallback-stem'):
            for i, c in enumerate(cats_proc):
                if not isinstance(c, str) or not c.strip():
                    if args.on_missing_category == 'fallback-parent':
                        cats_proc[i] = imgs[i].parent.name
                    else:
                        cats_proc[i] = imgs[i].stem
        elif args.on_missing_category == 'allow-empty':
            # 保留空类别，后续会聚到一个组
            pass
        else:
            # skip: 保持为空，后续跳过
            pass

        indices_with_cat = [i for i, c in enumerate(cats_proc) if isinstance(c, str) and len(c) > 0]
        if len(indices_with_cat) < len(imgs):
            missing = len(imgs) - len(indices_with_cat)
            action = {
                'skip': '已跳过',
                'fallback-parent': '已用上级文件夹名回填',
                'fallback-stem': '已用文件名回填',
                'allow-empty': '保留为空（将被视为同一组）',
            }.get(args.on_missing_category, '已跳过')
            print(f"提示：{missing} 个样本缺少类别，根据策略（{args.on_missing_category}）{action}。")
        # 按类别分组，然后每个类别随机挑 1 个代表
        groups: Dict[str, List[int]] = {}
        for i in indices_with_cat:
            groups.setdefault(str(cats_proc[i]), []).append(i)
        unique_indices = []
        for cat, idxs in groups.items():
            pick = rng.choice(idxs)
            unique_indices.append(pick)
        # 根据 limit/sample 进一步下采样
        selected = unique_indices
        # 若设置了 limit，则从 unique 中再随机取 limit 个
        if args.limit and args.limit > 0 and len(selected) > args.limit:
            selected = list(rng.choice(selected, size=args.limit, replace=False))
        # 若设置了 sample，则继续下采样
        if args.sample and args.sample > 0 and len(selected) > args.sample:
            selected = list(rng.choice(selected, size=args.sample, replace=False))
        # 若 unique 类别数量少于 limit/sample，直接使用全部 unique
        if len(selected) == 0:
            print(f"类别去重后：可用唯一类别数 0，已无法继续。请检查 --category-source/--category-field 设置，或使用 --allow-duplicate-category。")
            return
        imgs = [imgs[i] for i in selected]
        caps = [caps[i] for i in selected]
        cats = [cats_proc[i] for i in selected]
        print(f"类别去重后：可用唯一类别数 {len(unique_indices)}，最终选择 {len(imgs)}。")
    else:
        # 旧逻辑：从所有有效样本随机抽取
        if args.limit and args.limit > 0 and len(imgs) > args.limit:
            idx = rng.choice(len(imgs), size=args.limit, replace=False)
            imgs = [imgs[i] for i in idx]
            caps = [caps[i] for i in idx]
            cats = [cats[i] for i in idx]
        if args.sample and args.sample > 0 and len(imgs) > args.sample:
            idx = rng.choice(len(imgs), size=args.sample, replace=False)
            imgs = [imgs[i] for i in idx]
            caps = [caps[i] for i in idx]
            cats = [cats[i] for i in idx]
    labels = [p.stem for p in imgs]
    print(f"有效样本数：{len(labels)}")

    # 加载图片
    pil_images: List[Image.Image] = []
    for p in imgs:
        try:
            img = Image.open(p).convert('RGB')
            pil_images.append(img)
        except Exception as e:
            print(f"警告：无法打开图片 {p}: {e}")
            pil_images.append(Image.new('RGB', (224, 224), color=(0, 0, 0)))

    # 编码
    print("加载/初始化 CLIP 模型…")
    backend = ClipBackend(
        device=args.device,
        backend=args.backend,
        openclip_arch=args.openclip_arch,
        openclip_pretrained=args.openclip_pretrained,
        st_model=args.st_model,
    )
    print(f"编码 {len(pil_images)} 张图片…")
    img_emb = backend.encode_images(pil_images)
    print(f"编码 {len(caps)} 条文本…")
    # 文本提示模板集成：对多模板编码后平均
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
        # 对每个模板编码并平均（先对每个模板结果 L2 归一化，再做逐样本平均，最后再归一化）
        emb_stack = []
        for tpl in templates:
            texts = [tpl.format(caption=c) for c in caps]
            emb = backend.encode_texts(texts)
            emb = l2_normalize(emb.astype(np.float32))
            emb_stack.append(emb)
        txt_emb = np.mean(np.stack(emb_stack, axis=0), axis=0)

    # 归一化到单位向量
    img_emb = l2_normalize(img_emb.astype(np.float32))
    txt_emb = l2_normalize(txt_emb.astype(np.float32))

    # 计算相似度矩阵（分块避免内存峰值）
    n = img_emb.shape[0]
    S = np.empty((n, n), dtype=np.float32)
    block = 1024 if n > 1024 else n
    for i in range(0, n, block):
        i_end = min(i + block, n)
        S[i:i_end, :] = np.dot(img_emb[i:i_end, :], txt_emb.T)

    # 将 [-1,1] 映射到 [0,1]，满足“渐变条最高到 1”的要求
    S_norm = (S + 1.0) / 2.0

    # 用于绘图的对比度增强变换（不影响保存的原始矩阵与统计）
    def enhance_for_plot(M: np.ndarray) -> np.ndarray:
        m = np.clip(M, 0.0, 1.0).astype(np.float32)
        if args.plot_transform == 'none':
            return m
        if args.plot_transform == 'gamma':
            g = max(args.gamma, 1e-6)
            return np.power(m, g)
        if args.plot_transform == 'log':
            eps = 1e-6
            # 映射到 [0,1]：y = [log(eps+x) - log(eps)] / [log(1+eps) - log(eps)]
            num = np.log(eps + m) - math.log(eps)
            den = math.log(1.0 + eps) - math.log(eps)
            y = num / max(den, 1e-12)
            return np.clip(y, 0.0, 1.0)
        if args.plot_transform == 'row-minmax':
            rmin = m.min(axis=1, keepdims=True)
            rmax = m.max(axis=1, keepdims=True)
            y = (m - rmin) / np.maximum(rmax - rmin, 1e-8)
            return np.clip(y, 0.0, 1.0)
        return m

    S_plot = enhance_for_plot(S_norm)

    # 计算色条范围
    vmin, vmax = 0.0, 1.0
    if isinstance(args.cbar_percentiles, str) and args.cbar_percentiles.strip():
        try:
            p1, p2 = [float(x) for x in args.cbar_percentiles.split(',')]
            p1 = max(0.0, min(100.0, p1))
            p2 = max(0.0, min(100.0, p2))
            if p2 < p1:
                p1, p2 = p2, p1
            vmin = float(np.percentile(S_plot, p1))
            vmax = float(np.percentile(S_plot, p2))
            if abs(vmax - vmin) < 1e-6:
                vmin, vmax = 0.0, 1.0
        except Exception:
            vmin, vmax = 0.0, 1.0

    # 保存输出
    meta = [
        {"index": i, "image": str(p), "label": labels[i], "caption": caps[i], "category_name": cats[i] if i < len(cats) else '', "json": str((json_dir / f"{labels[i]}.json"))}
        for i, p in enumerate(imgs)
    ]
    (OUTPUT_DIR / 'embeddings').mkdir(parents=True, exist_ok=True)
    np.save(OUTPUT_DIR / 'embeddings' / 'image_emb.npy', img_emb)
    np.save(OUTPUT_DIR / 'embeddings' / 'text_emb.npy', txt_emb)
    np.save(OUTPUT_DIR / 'similarity.npy', S)
    np.save(OUTPUT_DIR / 'similarity_norm01.npy', S_norm)
    with open(OUTPUT_DIR / 'image_filenames.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 统计与诊断
    diag = np.diag(S)
    offdiag = S.copy()
    np.fill_diagonal(offdiag, np.nan)
    off = offdiag[~np.isnan(offdiag)]
    stats = {
        "n": int(n),
        "diag_mean": float(diag.mean()),
        "diag_median": float(np.median(diag)),
        "diag_min": float(diag.min()),
        "diag_max": float(diag.max()),
        "off_mean": float(off.mean()) if off.size else None,
        "off_median": float(np.median(off)) if off.size else None,
        "off_min": float(off.min()) if off.size else None,
        "off_max": float(off.max()) if off.size else None,
    }
    k = min(20, n)
    worst_idx = np.argsort(diag)[:k]
    stats["lowest_diag_samples"] = [
        {"index": int(i), "image": labels[int(i)], "caption": caps[int(i)], "diag": float(diag[int(i)])}
        for i in worst_idx
    ]
    with open(OUTPUT_DIR / 'stats.json', 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # 作图
    out_png = OUTPUT_DIR / 'heatmap.png'
    out_pdf = OUTPUT_DIR / 'heatmap.pdf'
    title_suffix = '' if args.plot_transform == 'none' else f" (transform: {args.plot_transform})"
    plot_heatmap(S_plot, labels, out_png, out_pdf, cmap=args.cmap, dpi=args.dpi, vmin=vmin, vmax=vmax, title=f'Image × Text Similarity Heatmap (CLIP){title_suffix}')

    # 质量评估报告（基于归一化矩阵 S_norm 与统计 stats）
    diag_n = np.diag(S_norm)
    offdiag_n = S_norm.copy()
    np.fill_diagonal(offdiag_n, np.nan)
    off_n = offdiag_n[~np.isnan(offdiag_n)]
    adv = float(diag_n.mean() - (off_n.mean() if off_n.size else 0.0))
    ratio = float(diag_n.mean() / max((off_n.mean() if off_n.size else 1e-8), 1e-8))
    frac_strong = float((diag_n >= 0.7).mean())
    frac_weak = float((diag_n <= 0.5).mean())
    verdict = 'Strong' if adv >= 0.15 and frac_strong >= 0.6 else ('Moderate' if adv >= 0.08 else 'Weak')
    verdict_cn = {'Strong': '强', 'Moderate': '中等', 'Weak': '较弱'}.get(verdict, verdict)

    quality = {
        'n': int(n),
        'diag_norm_mean': float(diag_n.mean()),
        'diag_norm_median': float(np.median(diag_n)),
        'off_norm_mean': float(off_n.mean()) if off_n.size else None,
        'off_norm_median': float(np.median(off_n)) if off_n.size else None,
        'advantage_mean': adv,
        'advantage_ratio': ratio,
        'fraction_diag_ge_0.7': frac_strong,
        'fraction_diag_le_0.5': frac_weak,
        'verdict': verdict,
        'verdict_cn': verdict_cn,
        'notes': [
            '结论基于归一化余弦相似度中“对角线 vs 非对角线”的分离度。',
            '如果结论为较弱，建议提升 caption 质量或尝试更强的 CLIP 模型。',
        ],
    }
    with open(OUTPUT_DIR / 'quality_summary.json', 'w', encoding='utf-8') as f:
        json.dump(quality, f, ensure_ascii=False, indent=2)
    # 保存绘图设置，便于复现实验
    with open(OUTPUT_DIR / 'plot_settings.json', 'w', encoding='utf-8') as f:
        json.dump({
            'cmap': args.cmap,
            'plot_transform': args.plot_transform,
            'gamma': args.gamma,
            'cbar_percentiles': args.cbar_percentiles,
            'vmin': vmin,
            'vmax': vmax,
        }, f, ensure_ascii=False, indent=2)
    # Markdown 人类可读报告（中文）
    md_lines = [
        '# 热力图质量评估报告',
        '',
        f'- 样本数（N）：{n}',
        f'- 对角线均值（归一化）：{quality["diag_norm_mean"]:.3f}',
        (f'- 非对角线均值（归一化）：{quality["off_norm_mean"]:.3f}' if quality['off_norm_mean'] is not None else '- 非对角线均值（归一化）：N/A'),
        f'- 平均优势（对角线 − 非对角线）：{adv:.3f}',
        f'- 比值（对角线/非对角线）：{ratio:.2f}',
        f'- 对角线 ≥ 0.70 的比例：{frac_strong:.2%}',
        f'- 对角线 ≤ 0.50 的比例：{frac_weak:.2%}',
        f'- 结论：**{verdict_cn}**（{verdict}）',
        '',
        '建议：',
        '- 若结论较弱：检查 caption 质量（长度、名词/动词信息），尝试提示词集成（prompt ensembling）或更强的 CLIP 变体（如 ViT-B/16）。',
        '- 可选：对行/列进行聚类重排以显现块结构，或在对角线上叠加数值以便人工排查。',
    ]
    (OUTPUT_DIR / 'quality_report.md').write_text('\n'.join(md_lines), encoding='utf-8')

    print(f"完成：\n - 相似度矩阵：{OUTPUT_DIR / 'similarity.npy'}\n - 热力图：{out_png}\n - 统计：{OUTPUT_DIR / 'stats.json'}\n - 质量报告：{OUTPUT_DIR / 'quality_report.md'}")

if __name__ == '__main__':
    main()