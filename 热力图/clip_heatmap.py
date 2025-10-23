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
  --limit    0            限制处理前N张（默认0表示不限）
  --cmap     viridis      热力图配色（viridis/cividis/magma/inferno 等）
  --dpi      300          导出PNG dpi
"""

from __future__ import annotations

import os
import json
import math
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

# -------------- 配置 --------------
DEFAULT_IMG_DIR = Path(__file__).parent / "img"
DEFAULT_JSON_DIR = (Path(__file__).parent.parent / "json")
OUTPUT_DIR = Path(__file__).parent / "outputs"

# -------------- 字体 --------------

def setup_fonts_times():
    """统一使用 Times New Roman，避免中文方框，整体字号稍微放大。
    注：若标题/轴标签包含中文，Times New Roman 可能无法显示中文，请改为英文。
    """
    mpl.rcParams['path.simplify'] = False
    mpl.rcParams['font.family'] = 'serif'
    mpl.rcParams['font.serif'] = ['Times New Roman'] + mpl.rcParams.get('font.serif', [])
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
    def __init__(self, device: str = "cpu") -> None:
        self.device = device
        self.backend = None
        self.model = None
        self.preprocess = None
        self.tokenizer = None
        self._init_backend()

    def _init_backend(self):
        # 优先使用 open_clip（更贴近原生 CLIP）
        try:
            import open_clip
            self.backend = 'open_clip'
            self.model, self.preprocess, _ = open_clip.create_model_and_transforms('ViT-B-32', pretrained='openai', device=self.device)
            self.tokenizer = open_clip.get_tokenizer('ViT-B-32')
            return
        except Exception:
            pass
        # 备选：sentence-transformers
        try:
            from sentence_transformers import SentenceTransformer
            self.backend = 'st'
            self.model = SentenceTransformer('clip-ViT-B-32', device=self.device)
            return
        except Exception:
            pass
        raise RuntimeError("未找到可用的 CLIP 后端，请安装 sentence-transformers 或 open_clip_torch。\n"
                           "pip install sentence-transformers  或  pip install open-clip-torch")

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

def scan_images_and_captions(img_dir: Path, json_dir: Path, limit: int = 0) -> Tuple[List[Path], List[str]]:
    img_dir = Path(img_dir)
    json_dir = Path(json_dir)
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
    files = [p for p in sorted(img_dir.glob('*')) if p.suffix.lower() in exts]
    if limit and limit > 0:
        files = files[:limit]
    kept_imgs: List[Path] = []
    captions: List[str] = []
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
            kept_imgs.append(p)
            captions.append(cap)
        except Exception:
            continue
    return kept_imgs, captions

# -------------- 相似度计算 --------------

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n = np.maximum(n, eps)
    return x / n

# -------------- 作图 --------------

def plot_heatmap(S: np.ndarray, labels: List[str], out_png: Path, out_pdf: Path | None = None, cmap: str = 'bwr', dpi: int = 300):
    setup_fonts_times()
    sns.set_theme(style='white')
    fig, ax = plt.subplots(figsize=(10, 8), dpi=dpi)
    # 归一化到 [0,1] 的矩阵直接绘制；色条范围固定 0-1
    vmin, vmax = 0.0, 1.0
    im = ax.imshow(S, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal', interpolation='nearest')
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Cosine similarity (normalized)', rotation=270, labelpad=18)
    cbar.ax.tick_params(labelsize=11)

    ax.set_title('Image × Text Similarity Heatmap (CLIP)')
    n = len(labels)
    if n <= 40:
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.set_yticklabels(labels)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    ax.set_xlabel('Text (caption)')
    ax.set_ylabel('Image')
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
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--cmap', type=str, default='bwr', help='colormap: blue→red')
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--sample', type=int, default=200, help='随机抽样数量；0 表示使用全部')
    args = parser.parse_args()

    img_dir = Path(args.img_dir)
    json_dir = Path(args.json_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"扫描图片：{img_dir}")
    print(f"匹配 JSON：{json_dir}")
    imgs, caps = scan_images_and_captions(img_dir, json_dir, limit=args.limit)
    if not imgs:
        print("未找到有效的 (图片, caption) 对。请确认 img 目录与 json 目录对应，并且 image_caption 非空。")
        return
    # 随机抽样 200（或指定）
    if args.sample and args.sample > 0 and len(imgs) > args.sample:
        rng = np.random.default_rng()
        idx = rng.choice(len(imgs), size=args.sample, replace=False)
        imgs = [imgs[i] for i in idx]
        caps = [caps[i] for i in idx]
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
    backend = ClipBackend(device=args.device)
    print(f"编码 {len(pil_images)} 张图片…")
    img_emb = backend.encode_images(pil_images)
    print(f"编码 {len(caps)} 条文本…")
    txt_emb = backend.encode_texts(caps)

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

    # 保存输出
    meta = [
        {"index": i, "image": str(p), "label": labels[i], "caption": caps[i], "json": str((json_dir / f"{labels[i]}.json"))}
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
    plot_heatmap(S_norm, labels, out_png, out_pdf, cmap=args.cmap, dpi=args.dpi)

    print(f"完成：\n - 相似度矩阵：{OUTPUT_DIR / 'similarity.npy'}\n - 热力图：{out_png}\n - 统计：{OUTPUT_DIR / 'stats.json'}")

if __name__ == '__main__':
    main()