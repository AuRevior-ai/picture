# 图像描述散点图生成器

## 项目简介

这个项目用于分析图像描述文本的分布均匀性，通过文本向量化和降维技术生成散点图。

## 功能特性

- 📄 **数据加载**: 自动读取JSON文件中的`image_caption`字段
- 🧠 **文本编码**: 支持Sentence-BERT和TF-IDF两种编码方法
- 📉 **降维可视化**: 支持PCA、t-SNE、UMAP三种降维算法
- 📊 **分布分析**: 自动计算均匀性指标和四象限分布
- 🎨 **可视化**: 生成高质量散点图，包含密度轮廓线

## 技术栈

### 核心依赖
```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

### 可选依赖（推荐安装）
```
sentence-transformers    # 更好的文本编码
umap-learn              # 更好的降维效果
scipy                   # 密度轮廓线绘制
```

## 安装依赖

### 基础版本（使用TF-IDF + PCA/t-SNE）
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

### 完整版本（推荐）
```bash
pip install numpy pandas matplotlib seaborn scikit-learn sentence-transformers umap-learn scipy
```

## 使用方法

### 1. 基本使用
```bash
cd 散点图
python image_caption_scatter.py
```

### 2. 参数配置
编辑脚本中的配置部分：
```python
# 配置参数
json_dir = "../json"      # JSON文件目录
output_dir = "."          # 输出目录  
max_files = 1000          # 限制文件数量（None表示处理全部）
```

## 输出文件

### 散点图
- `image_caption_scatter_pca_[encoding].png` - PCA降维散点图
- `image_caption_scatter_tsne_[encoding].png` - t-SNE降维散点图  
- `image_caption_scatter_umap_[encoding].png` - UMAP降维散点图

### 分析报告
- `distribution_stats_[method]_[encoding].json` - 数值分析结果

## 算法说明

### 1. 文本编码方法

#### Sentence-BERT（推荐）
- **优点**: 语义理解能力强，向量质量高
- **模型**: all-MiniLM-L6-v2（轻量级）
- **输出**: 384维语义向量

#### TF-IDF（降级方案）
- **优点**: 计算简单，无需额外依赖
- **特征**: 1000维词频向量
- **适用**: 简单分析或测试

### 2. 降维方法对比

| 方法 | 优点 | 缺点 | 适用场景 |
|------|------|------|----------|
| **PCA** | 线性变换，速度快，结果稳定 | 可能丢失非线性结构 | 初步分析，大数据集 |
| **t-SNE** | 保持局部结构，聚类效果好 | 计算慢，结果不稳定 | 聚类可视化 |
| **UMAP** | 保持全局+局部结构，速度适中 | 参数敏感 | 综合分析（推荐） |

## 结果解读

### 散点图分析
- **聚集**: 描述内容相似度高
- **分散**: 描述内容多样性好
- **均匀分布**: 数据集覆盖面广

### 均匀性指标
- **1.0**: 完全均匀分布
- **0.8+**: 分布较为均匀
- **0.5-**: 存在明显聚集

### 四象限分布
观察数据在四个象限的分布是否均衡，理想情况下每个象限的样本数量应该接近。

## 常见问题

### Q: 散点图显示过于聚集怎么办？
A: 尝试：
1. 使用UMAP或t-SNE替代PCA
2. 调整降维算法参数
3. 检查文本内容是否确实相似

### Q: 内存不足怎么办？
A: 
1. 减少`max_files`参数
2. 使用TF-IDF替代Sentence-BERT
3. 对大数据集先用PCA预降维

### Q: 图像描述都是空的怎么办？
A: 检查JSON文件结构，确保`image_caption`字段存在且有内容。

## 扩展功能

### 1. 添加分类标签
可以根据`category_name`给散点图着色：
```python
# 提取类别信息进行着色
categories = [data.get('annotations', [{}])[0].get('category_name', 'unknown') for data in json_data]
```

### 2. 交互式可视化
使用plotly创建交互式散点图：
```python
import plotly.express as px
fig = px.scatter(df, x='dim1', y='dim2', hover_data=['filename'])
```

### 3. 批量处理
支持多个JSON目录的批量分析和对比。

## 参考资料

- [Sentence-BERT论文](https://arxiv.org/abs/1908.10084)
- [UMAP算法详解](https://arxiv.org/abs/1802.03426)
- [t-SNE可视化指南](https://distill.pub/2016/misread-tsne/)