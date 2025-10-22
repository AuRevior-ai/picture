#!/usr/bin/env python3
"""
图像描述文本向量化散点图生成器 - 按category_id分组版本

功能：
1. 读取JSON文件中的image_caption和category_id字段
2. 按category_id对数据进行分组排序
3. 使用预训练模型将文本编码为向量
4. 降维到二维空间
5. 生成按类别着色的散点图，展示类别间的聚类效果

改进点：
- 数据按category_id分组，相同类别的描述聚集在一起
- 颜色渐变按类别进行，而非按样本索引
- 增加类别标签和统计信息
- 分析类别间的分离度和类别内的聚合度

技术栈：
- sentence-transformers: 文本编码
- scikit-learn: PCA/t-SNE降维  
- umap-learn: UMAP降维（可选）
- matplotlib/seaborn: 可视化
"""

import json
import os
import numpy as np
from collections import defaultdict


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
from typing import List, Tuple, Optional, Dict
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
    print("警告: umap-learn未安装，将跳过UMAP降维")
    HAS_UMAP = False

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def setup_chinese_fonts():
    """设置中文字体支持"""
    import matplotlib as mpl
    mpl.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    mpl.rcParams['axes.unicode_minus'] = False


def load_image_captions_by_category(json_dir: str, max_files: Optional[int] = None) -> Tuple[List[str], List[int], List[str], Dict]:
    """
    按category_id加载并分组图像描述
    
    Args:
        json_dir: JSON文件目录
        max_files: 最大处理文件数
    
    Returns:
        captions: 按category_id排序的描述列表
        category_ids: 对应的category_id列表
        filenames: 对应的文件名列表
        category_stats: 类别统计信息
    """
    print(f"从 {json_dir} 加载JSON文件...")
    
    json_files = list(Path(json_dir).glob("*.json"))
    if max_files is not None:
        json_files = json_files[:max_files]
        print(f"找到 {len(json_files)} 个JSON文件")
    else:
        print(f"找到 {len(json_files)} 个JSON文件，将处理全部")
    
    # 按category_id分组收集数据
    category_data = defaultdict(list)
    
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            caption = data.get('image_caption', '').strip()
            
            # category_id在annotations中，取第一个annotation的category_id
            category_id = None
            if 'annotations' in data and len(data['annotations']) > 0:
                category_id = data['annotations'][0].get('category_id')
            
            if caption and category_id is not None:
                category_data[category_id].append({
                    'caption': caption,
                    'filename': json_file.name,
                    'category_id': category_id
                })
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {e}")
            continue
    
    # 按category_id排序并组织数据
    captions: List[str] = []
    category_ids: List[int] = []
    filenames: List[str] = []
    
    # 统计信息
    category_stats: Dict = {}
    
    for category_id in sorted(category_data.keys()):
        items = category_data[category_id]
        category_stats[category_id] = {
            'count': len(items),
            'start_index': len(captions),
            'end_index': len(captions) + len(items) - 1
        }
        
        for item in items:
            captions.append(item['caption'])
            category_ids.append(item['category_id'])
            filenames.append(item['filename'])
    
    print(f"成功加载 {len(captions)} 个有效图像描述")
    print(f"包含 {len(category_stats)} 个类别:")
    for cat_id, stats in category_stats.items():
        print(f"  类别 {cat_id}: {stats['count']} 个样本")
    
    return captions, category_ids, filenames, category_stats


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
        method: 降维方法 ('pca', 'tsne', 'umap')
        random_state: 随机种子
    
    Returns:
        二维坐标矩阵 (n_samples, 2)
    """
    print(f"使用 {method.upper()} 进行降维...")
    
    # 标准化数据
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    if method == 'pca':
        reducer = PCA(n_components=2, random_state=random_state)
        coords_2d = reducer.fit_transform(embeddings_scaled)
        print(f"PCA降维完成，解释方差比: {reducer.explained_variance_ratio_}")
        
    elif method == 'tsne':
        reducer = TSNE(
            n_components=2, 
            random_state=random_state,
            perplexity=min(30, len(embeddings_scaled)//4),  # 动态调整perplexity
            max_iter=1000
        )
        coords_2d = reducer.fit_transform(embeddings_scaled)
        print(f"t-SNE降维完成")
        
    elif method == 'umap' and HAS_UMAP:
        try:
            reducer = umap.UMAP(
                n_components=2,
                random_state=random_state,
                n_neighbors=min(15, len(embeddings_scaled)//3),
                min_dist=0.1
            )
            coords_2d = reducer.fit_transform(embeddings_scaled)
            print(f"UMAP降维完成")
        except Exception as e:
            print(f"UMAP降维失败: {e}")
            print("降级使用PCA...")
            return reduce_dimensions(embeddings, 'pca', random_state)
    else:
        print(f"不支持的降维方法或UMAP未安装: {method}，使用PCA替代")
        return reduce_dimensions(embeddings, 'pca', random_state)
    
    return coords_2d


def create_category_scatter_plot(
    coordinates: np.ndarray, 
    category_ids: List[int],
    category_stats: Dict,
    method_name: str,
    output_path: str,
    title: str = "按类别分组的图像描述文本分布散点图"
):
    """
    创建按类别着色的散点图
    
    Args:
        coordinates: 二维坐标矩阵
        category_ids: 类别ID列表
        category_stats: 类别统计信息
        method_name: 降维方法名称
        output_path: 输出文件路径
        title: 图表标题
    """
    plt.figure(figsize=(12, 8))
    
    # 获取唯一类别并创建类别到数值的映射
    unique_categories = sorted(set(category_ids))
    category_to_num = {cat: i for i, cat in enumerate(unique_categories)}
    
    # 将category_ids转换为数值用于颜色映射
    color_values = [category_to_num[cat] for cat in category_ids]
    
    # 使用连续渐变色绘制散点图
    scatter = plt.scatter(
        coordinates[:, 0], 
        coordinates[:, 1],
        alpha=0.8,
        s=60,
        c=color_values,
        cmap='viridis',  # 使用连续渐变的viridis配色方案
        edgecolors='white',
        linewidth=0.5
    )
    
    plt.xlabel(f'{method_name.upper()} 第一维')
    plt.ylabel(f'{method_name.upper()} 第二维')
    plt.title(f'{title}\n降维方法: {method_name.upper()}, 总样本数: {len(coordinates)}, 类别数: {len(unique_categories)}')
    plt.grid(True, alpha=0.3)
    
    # 添加颜色条，显示类别范围
    cbar = plt.colorbar(scatter, label='类别ID')
    
    # 只显示起始和结束的类别ID，避免过多标签
    if len(unique_categories) > 10:
        # 如果类别太多，只显示首、中、尾几个
        tick_positions = [0, len(unique_categories)//2, len(unique_categories)-1]
        tick_labels = [str(unique_categories[0]), 
                      str(unique_categories[len(unique_categories)//2]), 
                      str(unique_categories[-1])]
    else:
        # 类别较少时显示所有
        tick_positions = range(len(unique_categories))
        tick_labels = [str(cat) for cat in unique_categories]
    
    cbar.set_ticks(tick_positions)
    cbar.set_ticklabels(tick_labels)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"散点图已保存至: {output_path}")


def evaluate_data_quality(coordinates: np.ndarray, category_ids: List[int], embeddings: np.ndarray, method_name: str) -> Dict:
    """
    评估降维后数据的质量
    
    Args:
        coordinates: 二维坐标
        category_ids: 类别ID列表
        embeddings: 原始高维嵌入
        method_name: 降维方法名称
    
    Returns:
        质量评估结果
    """
    from sklearn.metrics import silhouette_score
    from scipy.spatial.distance import pdist, squareform
    
    print(f"评估 {method_name.upper()} 降维质量...")
    
    # 1. 轮廓系数 (Silhouette Score) - 衡量聚类质量
    try:
        silhouette_avg = silhouette_score(coordinates, category_ids)
    except:
        silhouette_avg = 0.0
    
    # 2. 距离保持性 - 比较高维和低维的距离关系
    # 随机采样避免计算量过大
    sample_size = min(500, len(coordinates))
    indices = np.random.choice(len(coordinates), sample_size, replace=False)
    
    high_dim_dist = pdist(embeddings[indices])
    low_dim_dist = pdist(coordinates[indices])
    
    # 计算距离的相关性
    dist_correlation = np.corrcoef(high_dim_dist, low_dim_dist)[0, 1]
    
    # 3. 方差解释比例（仅对PCA有意义）
    variance_explained = 0.0
    if method_name.lower() == 'pca':
        # PCA的方差解释比例在之前计算过，这里重新计算
        from sklearn.decomposition import PCA
        pca = PCA(n_components=2)
        pca.fit(embeddings)
        variance_explained = pca.explained_variance_ratio_.sum()
    
    # 4. 类别分离度
    unique_categories = sorted(set(category_ids))
    intra_class_distances = []
    inter_class_distances = []
    
    category_centers = {}
    for category in unique_categories:
        mask = np.array(category_ids) == category
        coords_cat = coordinates[mask]
        if len(coords_cat) > 1:
            center = coords_cat.mean(axis=0)
            category_centers[category] = center
            # 类内平均距离
            intra_dist = np.mean([np.linalg.norm(coords_cat[i] - center) for i in range(len(coords_cat))])
            intra_class_distances.append(intra_dist)
    
    # 类间距离
    centers_list = list(category_centers.values())
    if len(centers_list) > 1:
        for i in range(len(centers_list)):
            for j in range(i+1, len(centers_list)):
                inter_dist = np.linalg.norm(centers_list[i] - centers_list[j])
                inter_class_distances.append(inter_dist)
    
    avg_intra = np.mean(intra_class_distances) if intra_class_distances else 0
    avg_inter = np.mean(inter_class_distances) if inter_class_distances else 0
    separation_ratio = avg_inter / avg_intra if avg_intra > 0 else float('inf')
    
    # 5. 数据分布均匀性
    x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
    
    # 计算四象限分布
    x_center, y_center = x_coords.mean(), y_coords.mean()
    q1 = np.sum((x_coords >= x_center) & (y_coords >= y_center))
    q2 = np.sum((x_coords < x_center) & (y_coords >= y_center))
    q3 = np.sum((x_coords < x_center) & (y_coords < y_center))
    q4 = np.sum((x_coords >= x_center) & (y_coords < y_center))
    
    quadrant_counts = [q1, q2, q3, q4]
    uniformity_score = 1.0 - np.std(quadrant_counts) / np.mean(quadrant_counts)
    
    quality_metrics = {
        'method': method_name,
        'silhouette_score': float(silhouette_avg),
        'distance_correlation': float(dist_correlation),
        'variance_explained': float(variance_explained),
        'avg_intra_class_distance': float(avg_intra),
        'avg_inter_class_distance': float(avg_inter),
        'separation_ratio': float(separation_ratio),
        'uniformity_score': float(uniformity_score),
        'quadrant_distribution': quadrant_counts,
        'total_samples': len(coordinates),
        'num_categories': len(unique_categories)
    }
    
    return quality_metrics


def print_quality_assessment(quality_metrics: Dict):
    """
    打印数据质量评估结果
    """
    print(f"\n📊 {quality_metrics['method'].upper()} 数据质量评估报告:")
    print("=" * 50)
    
    # 轮廓系数评估
    silhouette = quality_metrics['silhouette_score']
    if silhouette > 0.7:
        silhouette_grade = "优秀 ⭐⭐⭐"
    elif silhouette > 0.5:
        silhouette_grade = "良好 ⭐⭐"
    elif silhouette > 0.3:
        silhouette_grade = "一般 ⭐"
    else:
        silhouette_grade = "较差"
    
    print(f"聚类质量 (轮廓系数): {silhouette:.3f} - {silhouette_grade}")
    
    # 距离保持性评估
    dist_corr = quality_metrics['distance_correlation']
    if dist_corr > 0.8:
        dist_grade = "优秀 ⭐⭐⭐"
    elif dist_corr > 0.6:
        dist_grade = "良好 ⭐⭐"
    elif dist_corr > 0.4:
        dist_grade = "一般 ⭐"
    else:
        dist_grade = "较差"
    
    print(f"距离保持性: {dist_corr:.3f} - {dist_grade}")
    
    # PCA方差解释比例
    if quality_metrics['variance_explained'] > 0:
        print(f"方差解释比例: {quality_metrics['variance_explained']:.3f} ({quality_metrics['variance_explained']*100:.1f}%)")
    
    # 类别分离度评估
    sep_ratio = quality_metrics['separation_ratio']
    if sep_ratio > 3.0:
        sep_grade = "优秀 ⭐⭐⭐"
    elif sep_ratio > 2.0:
        sep_grade = "良好 ⭐⭐"
    elif sep_ratio > 1.5:
        sep_grade = "一般 ⭐"
    else:
        sep_grade = "较差"
    
    print(f"类别分离度: {sep_ratio:.3f} - {sep_grade}")
    
    # 分布均匀性
    uniformity = quality_metrics['uniformity_score']
    if uniformity > 0.8:
        uniform_grade = "优秀 ⭐⭐⭐"
    elif uniformity > 0.6:
        uniform_grade = "良好 ⭐⭐"
    elif uniformity > 0.4:
        uniform_grade = "一般 ⭐"
    else:
        uniform_grade = "较差"
    
    print(f"分布均匀性: {uniformity:.3f} - {uniform_grade}")
    
    print(f"\n数据概况:")
    print(f"  • 总样本数: {quality_metrics['total_samples']}")
    print(f"  • 类别数量: {quality_metrics['num_categories']}")
    print(f"  • 四象限分布: {quality_metrics['quadrant_distribution']}")
    
    # 总体评价
    overall_scores = [
        min(silhouette * 2, 1.0),  # 轮廓系数权重
        dist_corr,  # 距离保持性
        min(sep_ratio / 3.0, 1.0),  # 分离度权重
        uniformity  # 均匀性
    ]
    overall_score = np.mean(overall_scores)
    
    if overall_score > 0.8:
        overall_grade = "优秀 🎯"
        recommendation = "数据降维效果很好，类别区分明显，适合进一步分析"
    elif overall_score > 0.6:
        overall_grade = "良好 👍"
        recommendation = "数据降维效果良好，有一定的类别聚集效果"
    elif overall_score > 0.4:
        overall_grade = "一般 ⚡"
        recommendation = "数据降维效果一般，可能需要调整参数或尝试其他方法"
    else:
        overall_grade = "较差 ⚠️"
        recommendation = "数据降维效果不理想，建议尝试其他降维方法或检查数据质量"
    
    print(f"\n🎯 综合评价: {overall_score:.3f} - {overall_grade}")
    print(f"💡 建议: {recommendation}")
    print("=" * 50)


def analyze_category_distribution(coordinates: np.ndarray, category_ids: List[int], category_stats: Dict) -> Dict:
    """
    分析类别分布特征
    
    Args:
        coordinates: 二维坐标
        category_ids: 类别ID列表
        category_stats: 类别统计信息
    
    Returns:
        分析结果字典
    """
    print("分析类别分布特征...")
    
    unique_categories = sorted(set(category_ids))
    category_centers = {}
    intra_distances = {}  # 类内距离
    inter_distances = {}  # 类间距离
    
    # 计算每个类别的中心点和类内方差
    for category in unique_categories:
        mask = np.array(category_ids) == category
        coords_cat = coordinates[mask]
        
        center = coords_cat.mean(axis=0)
        category_centers[category] = center
        
        # 计算类内平均距离
        if len(coords_cat) > 1:
            distances = []
            for i in range(len(coords_cat)):
                for j in range(i+1, len(coords_cat)):
                    dist = np.linalg.norm(coords_cat[i] - coords_cat[j])
                    distances.append(dist)
            intra_distances[category] = np.mean(distances) if distances else 0
        else:
            intra_distances[category] = 0
    
    # 计算类间距离
    for i, cat1 in enumerate(unique_categories):
        for j, cat2 in enumerate(unique_categories):
            if i < j:
                dist = np.linalg.norm(category_centers[cat1] - category_centers[cat2])
                inter_distances[f"{cat1}-{cat2}"] = dist
    
    # 计算聚类质量指标
    total_intra = np.mean(list(intra_distances.values()))
    total_inter = np.mean(list(inter_distances.values()))
    separation_score = total_inter / total_intra if total_intra > 0 else float('inf')
    
    # 整体分布统计
    x_coords, y_coords = coordinates[:, 0], coordinates[:, 1]
    
    results = {
        'category_count': len(unique_categories),
        'total_samples': len(coordinates),
        'category_centers': {int(k): v.tolist() for k, v in category_centers.items()},
        'intra_class_distances': {int(k): float(v) for k, v in intra_distances.items()},
        'inter_class_distances': {k: float(v) for k, v in inter_distances.items()},
        'avg_intra_distance': float(total_intra),
        'avg_inter_distance': float(total_inter),
        'separation_score': float(separation_score),
        'overall_stats': {
            'x_mean': float(x_coords.mean()),
            'x_std': float(x_coords.std()),
            'y_mean': float(y_coords.mean()),
            'y_std': float(y_coords.std()),
            'correlation': float(np.corrcoef(x_coords, y_coords)[0, 1])
        },
        'category_stats': category_stats
    }
    
    return results


def main():
    """主函数"""
    # 设置中文字体支持
    setup_chinese_fonts()
    
    # 配置参数
    json_dir = "../json"  # JSON文件目录（上一级目录）
    output_dir = "scatter_plots_category"  # 输出目录
    max_files = None  # 处理全部文件
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载数据（按类别分组）
    captions_data, category_ids, filenames, category_stats = load_image_captions_by_category(
        json_dir, max_files
    )
    
    if not captions_data:
        print("未找到有效的图像描述数据")
        return
    
    # 编码方法
    encoding_methods = ['sentence_bert', 'tfidf'] if HAS_SENTENCE_TRANSFORMERS else ['tfidf']
    
    # 降维方法
    reduction_methods = ['pca', 'tsne']
    if HAS_UMAP:
        reduction_methods.append('umap')
    
    print(f"\n开始处理 {len(captions_data)} 个按类别分组的图像描述...")
    print(f"将使用编码方法: {encoding_methods}")
    print(f"将使用降维方法: {reduction_methods}")
    
    for encoding_method in encoding_methods:
        print(f"\n=== 使用 {encoding_method.upper()} 编码 ===")
        
        # 文本编码
        embeddings = encode_texts(captions_data, encoding_method)
        
        for method in reduction_methods:
            print(f"\n--- {method.upper()} 降维 ---")
            
            try:
                # 降维
                coords_2d = reduce_dimensions(embeddings, method)
                
                # 保存可供微调器和外部工具使用的结果（.npy 与 .json）
                try:
                    # .npy 成对文件（带方法与编码后缀）
                    np.save(os.path.join(output_dir, f"coordinates_{method}_{encoding_method}.npy"), coords_2d)
                    np.save(
                        os.path.join(output_dir, f"category_ids_{method}_{encoding_method}.npy"),
                        np.asarray(category_ids, dtype=np.int32)
                    )
                    # 最新快照（不带后缀）
                    np.save(os.path.join(output_dir, "coordinates.npy"), coords_2d)
                    np.save(os.path.join(output_dir, "category_ids.npy"), np.asarray(category_ids, dtype=np.int32))
                    
                    # JSON 版本（包含坐标与类别）
                    result_json = {
                        "method": method,
                        "encoding": encoding_method,
                        "coordinates": coords_2d.tolist(),
                        "category_ids": list(map(int, category_ids)),
                        "total_samples": int(len(category_ids))
                    }
                    json_path = os.path.join(output_dir, f"coordinates_{method}_{encoding_method}.json")
                    with open(json_path, 'w', encoding='utf-8') as jf:
                        json.dump(result_json, jf, ensure_ascii=False, indent=2)
                    with open(os.path.join(output_dir, "coordinates_latest.json"), 'w', encoding='utf-8') as jf:
                        json.dump(result_json, jf, ensure_ascii=False, indent=2)
                    print("已保存 .npy 与 .json 坐标/类别结果，便于可视化微调加载")
                except Exception as save_err:
                    print(f"保存坐标/类别结果失败: {save_err}")
                
                # 生成散点图
                output_file = os.path.join(
                    output_dir, 
                    f"category_scatter_{method}_{encoding_method}.png"
                )
                
                create_category_scatter_plot(
                    coords_2d,
                    category_ids,
                    category_stats,
                    method,
                    output_file,
                    f"按类别分组的图像描述文本分布散点图 ({encoding_method.upper()})"
                )
                
                # 分析类别分布
                analysis = analyze_category_distribution(coords_2d, category_ids, category_stats)
                
                # 评估数据质量
                quality_metrics = evaluate_data_quality(coords_2d, category_ids, embeddings, method)
                print_quality_assessment(quality_metrics)
                
                print(f"类别分布分析:")
                print(f"  类别数量: {analysis['category_count']}")
                print(f"  平均类内距离: {analysis['avg_intra_distance']:.3f}")
                print(f"  平均类间距离: {analysis['avg_inter_distance']:.3f}")
                print(f"  分离度评分: {analysis['separation_score']:.3f} (越大越好)")
                print(f"  整体相关系数: {analysis['overall_stats']['correlation']:.3f}")
                
                # 合并质量评估和分布分析结果
                combined_results = {**analysis, 'quality_metrics': quality_metrics}
                
                # 保存分析结果
                stats_file = os.path.join(output_dir, f"category_analysis_{method}_{encoding_method}.json")
                with open(stats_file, 'w', encoding='utf-8') as f:
                    json.dump(combined_results, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
                print(f"分析结果已保存至: {stats_file}")
                
            except Exception as e:
                print(f"处理 {method} 时出错: {e}")
                continue
    
    print("\n=== 处理完成 ===")
    print(f"共处理 {len(captions_data)} 个图像描述，包含 {len(category_stats)} 个类别")
    print("输出说明:")
    print("1. 散点图中不同颜色代表不同类别")
    print("2. 红色X标记表示各类别的中心点")
    print("3. 分离度评分越大表示类别间区分越明显")
    print("4. 可以观察同类别样本是否聚集，不同类别是否分离")


if __name__ == "__main__":
    main()