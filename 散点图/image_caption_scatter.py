#!/usr/bin/env python3
"""
图像描述文本向量化散点图生成器

功能：
1. 读取JSON文件中的image_caption字段
2. 使用预训练模型将文本编码为向量
3. 降维到二维空间
4. 生成散点图可视化数据分布均匀性

技术栈：
- sentence-transformers: 文本编码
- scikit-learn: PCA/t-SNE降维  
- umap-learn: UMAP降维（可选）
- matplotlib/seaborn: 可视化
"""

import json
import os
import numpy as np


class NumpyEncoder(json.JSONEncoder):
    """处理numpy类型的JSON编码器"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

# 尝试导入所需库，提供降级方案
try:
    from sentence_transformers import SentenceTransformer
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    print("警告: sentence-transformers未安装，将使用TF-IDF作为替代方案")
    HAS_SENTENCE_TRANSFORMERS = False
    from sklearn.feature_extraction.text import TfidfVectorizer

try:
    import umap.umap_ as umap
    HAS_UMAP = True
except ImportError:
    print("提示: umap-learn未安装，将仅使用PCA和t-SNE")
    HAS_UMAP = False

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def setup_chinese_fonts():
    """设置中文字体支持"""
    import matplotlib as mpl
    mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    mpl.rcParams['axes.unicode_minus'] = False


def load_image_captions(json_dir: str, max_files: Optional[int] = None) -> List[Tuple[str, str]]:
    """
    加载JSON文件中的image_caption字段
    
    Args:
        json_dir: JSON文件目录路径
        max_files: 最大文件数限制（用于测试）
    
    Returns:
        List of (file_name, caption) tuples
    """
    captions = []
    json_path = Path(json_dir)
    
    if not json_path.exists():
        raise FileNotFoundError(f"目录不存在: {json_dir}")
    
    json_files = list(json_path.glob("*.json"))
    if max_files:
        json_files = json_files[:max_files]
    
    print(f"正在处理 {len(json_files)} 个JSON文件...")
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            caption = data.get('image_caption', '').strip()
            if caption:  # 只保留非空caption
                captions.append((json_file.name, caption))
                
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            continue
    
    print(f"成功加载 {len(captions)} 个有效图像描述")
    return captions


def encode_texts(texts: List[str], method: str = 'sentence_bert') -> np.ndarray:
    """
    将文本编码为向量
    
    Args:
        texts: 文本列表
        method: 编码方法 ('sentence_bert', 'tfidf')
    
    Returns:
        编码后的向量矩阵 (n_samples, n_features)
    """
    print(f"使用 {method} 方法编码 {len(texts)} 个文本...")
    
    if method == 'sentence_bert' and HAS_SENTENCE_TRANSFORMERS:
        # 使用Sentence-BERT编码
        model = SentenceTransformer('all-MiniLM-L6-v2')  # 轻量级模型
        embeddings = model.encode(texts, show_progress_bar=True)
        print(f"Sentence-BERT编码完成，向量维度: {embeddings.shape}")
        return embeddings
    
    elif method == 'tfidf':
        # 使用TF-IDF编码（降级方案）
        vectorizer = TfidfVectorizer(
            max_features=1000,  # 限制特征数量
            stop_words='english',
            ngram_range=(1, 2)
        )
        embeddings = vectorizer.fit_transform(texts).toarray()
        print(f"TF-IDF编码完成，向量维度: {embeddings.shape}")
        return embeddings
    
    else:
        # 默认使用TF-IDF
        return encode_texts(texts, 'tfidf')


def reduce_dimensions(embeddings: np.ndarray, method: str = 'umap', random_state: int = 42) -> np.ndarray:
    """
    将高维向量降维到二维
    
    Args:
        embeddings: 高维向量矩阵
        method: 降维方法 ('umap', 'tsne', 'pca')
        random_state: 随机种子
    
    Returns:
        二维向量矩阵 (n_samples, 2)
    """
    print(f"使用 {method} 方法进行降维...")
    
    # 标准化特征（对t-SNE和UMAP有帮助）
    if method != 'pca':
        scaler = StandardScaler()
        embeddings = scaler.fit_transform(embeddings)
    
    if method == 'umap' and HAS_UMAP:
        reducer = umap.UMAP(
            n_components=2,
            random_state=random_state,
            n_neighbors=15,
            min_dist=0.1
        )
        reduced = reducer.fit_transform(embeddings)
        
    elif method == 'tsne':
        # 对于大数据集，先用PCA预降维
        if embeddings.shape[1] > 50:
            pca = PCA(n_components=50, random_state=random_state)
            embeddings = pca.fit_transform(embeddings)
            print(f"PCA预降维到 {embeddings.shape[1]} 维")
        
        tsne = TSNE(
            n_components=2,
            random_state=random_state,
            perplexity=min(30, len(embeddings) - 1),
            max_iter=1000
        )
        reduced = tsne.fit_transform(embeddings)
        
    elif method == 'pca':
        pca = PCA(n_components=2, random_state=random_state)
        reduced = pca.fit_transform(embeddings)
        print(f"PCA解释方差比: {pca.explained_variance_ratio_}")
        
    else:
        # 默认使用PCA
        return reduce_dimensions(embeddings, 'pca', random_state)
    
    print(f"降维完成，输出维度: {reduced.shape}")
    return reduced


def create_scatter_plot(
    coordinates: np.ndarray, 
    labels: List[str], 
    method_name: str,
    output_path: str,
    title: str = "图像描述文本分布散点图"
):
    """
    创建散点图
    
    Args:
        coordinates: 二维坐标矩阵
        labels: 数据点标签
        method_name: 降维方法名称
        output_path: 输出文件路径
        title: 图表标题
    """
    plt.figure(figsize=(12, 8))
    
    # 基础散点图
    scatter = plt.scatter(
        coordinates[:, 0], 
        coordinates[:, 1],
        alpha=0.6,
        s=50,
        c=range(len(coordinates)),
        cmap='viridis',
        edgecolors='black',
        linewidth=0.5
    )
    
    plt.colorbar(scatter, label='样本索引')
    plt.xlabel(f'{method_name.upper()} 第一维')
    plt.ylabel(f'{method_name.upper()} 第二维')
    plt.title(f'{title}\n降维方法: {method_name.upper()}, 样本数: {len(coordinates)}')
    plt.grid(True, alpha=0.3)
    
    # 添加密度轮廓线
    try:
        from scipy.stats import gaussian_kde
        x, y = coordinates[:, 0], coordinates[:, 1]
        
        # 创建网格用于绘制轮廓
        xx = np.linspace(x.min(), x.max(), 100)
        yy = np.linspace(y.min(), y.max(), 100)
        XX, YY = np.meshgrid(xx, yy)
        positions = np.vstack([XX.ravel(), YY.ravel()])
        
        # 计算密度
        kernel = gaussian_kde(np.vstack([x, y]))
        density = np.reshape(kernel(positions).T, XX.shape)
        
        # 绘制轮廓线
        contour = plt.contour(XX, YY, density, levels=5, alpha=0.6, colors='red')
        plt.clabel(contour, inline=True, fontsize=8, fmt='%.2f')
        
    except ImportError:
        print("注意: scipy未安装，跳过密度轮廓线绘制")
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"散点图已保存至: {output_path}")
    plt.show()


def analyze_distribution(coordinates: np.ndarray) -> dict:
    """
    分析数据分布的均匀性
    
    Args:
        coordinates: 二维坐标矩阵
    
    Returns:
        分析结果字典
    """
    x, y = coordinates[:, 0], coordinates[:, 1]
    
    # 基础统计
    stats = {
        'x_mean': np.mean(x),
        'x_std': np.std(x),
        'y_mean': np.mean(y),
        'y_std': np.std(y),
        'correlation': np.corrcoef(x, y)[0, 1]
    }
    
    # 四象限分布
    x_center, y_center = np.median(x), np.median(y)
    q1 = np.sum((x < x_center) & (y < y_center))  # 左下
    q2 = np.sum((x >= x_center) & (y < y_center)) # 右下
    q3 = np.sum((x < x_center) & (y >= y_center)) # 左上
    q4 = np.sum((x >= x_center) & (y >= y_center)) # 右上
    
    stats.update({
        'quadrant_1': q1,
        'quadrant_2': q2, 
        'quadrant_3': q3,
        'quadrant_4': q4,
        'uniformity_score': 1 - np.std([q1, q2, q3, q4]) / np.mean([q1, q2, q3, q4])
    })
    
    return stats


def main():
    """主函数"""
    setup_chinese_fonts()
    
    # 配置参数
    json_dir = "../json"  # JSON文件目录
    output_dir = "."      # 输出目录
    max_files = None      # 处理所有文件（设置为None）
    
    # 可选择的编码和降维方法
    encoding_method = 'sentence_bert' if HAS_SENTENCE_TRANSFORMERS else 'tfidf'
    reduction_methods = ['pca', 'tsne']  # 暂时移除UMAP避免numba兼容性问题
    
    # 仅在环境支持且稳定时添加UMAP
    # if HAS_UMAP:
    #     reduction_methods.append('umap')
    
    print("=== 图像描述文本散点图生成器 ===")
    print(f"编码方法: {encoding_method}")
    print(f"降维方法: {reduction_methods}")
    print()
    
    # 1. 加载数据
    captions_data = load_image_captions(json_dir, max_files)
    if len(captions_data) < 10:
        print("警告: 有效样本数量太少，建议检查数据")
        return
    
    filenames, captions = zip(*captions_data)
    
    # 2. 文本编码
    embeddings = encode_texts(list(captions), encoding_method)
    
    # 3. 降维和可视化
    for method in reduction_methods:
        print(f"\n--- 使用 {method.upper()} 降维 ---")
        
        try:
            # 降维
            coords_2d = reduce_dimensions(embeddings, method)
            
            # 生成散点图
            output_file = os.path.join(output_dir, f"image_caption_scatter_{method}_{encoding_method}.png")
            create_scatter_plot(
                coords_2d, 
                list(filenames),
                method,
                output_file,
                f"图像描述文本分布散点图 ({encoding_method.upper()})"
            )
            
            # 分析分布
            stats = analyze_distribution(coords_2d)
            print(f"分布分析:")
            print(f"  X轴: 均值={stats['x_mean']:.3f}, 标准差={stats['x_std']:.3f}")
            print(f"  Y轴: 均值={stats['y_mean']:.3f}, 标准差={stats['y_std']:.3f}")
            print(f"  相关系数: {stats['correlation']:.3f}")
            print(f"  四象限分布: Q1={stats['quadrant_1']}, Q2={stats['quadrant_2']}, Q3={stats['quadrant_3']}, Q4={stats['quadrant_4']}")
            print(f"  均匀性评分: {stats['uniformity_score']:.3f} (1.0为完全均匀)")
            
            # 保存分析结果
            stats_file = os.path.join(output_dir, f"distribution_stats_{method}_{encoding_method}.json")
            with open(stats_file, 'w', encoding='utf-8') as f:
                json.dump(stats, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
            print(f"分析结果已保存至: {stats_file}")
            
        except Exception as e:
            print(f"处理 {method} 时出错: {e}")
            continue
    
    print("\n=== 处理完成 ===")
    print(f"共处理 {len(captions_data)} 个图像描述")
    print("建议:")
    print("1. 观察散点图中的聚类情况，判断描述的多样性")
    print("2. 均匀性评分接近1表示分布均匀，接近0表示分布不均")
    print("3. 可以调整max_files参数处理更多数据")


if __name__ == "__main__":
    main()