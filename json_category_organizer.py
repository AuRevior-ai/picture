#!/usr/bin/env python3
"""
JSON文件分类整理脚本
功能：按照JSON文件中的 'category_name' 属性进行分类，重新命名并输出到指定目录
"""

import json
import os
import shutil
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Tuple


def load_json_file(file_path: str) -> Tuple[dict, bool]:
    """
    加载JSON文件
    
    Args:
        file_path: JSON文件路径
        
    Returns:
        tuple: (json数据, 是否成功)
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data, True
    except Exception as e:
        print(f"警告: 无法读取文件 {file_path}: {e}")
        return {}, False


def extract_category_name(json_data: dict) -> str:
    """
    从JSON数据中提取category_name
    
    Args:
        json_data: JSON数据字典
        
    Returns:
        str: category_name值，如果没有则返回'unknown'
    """
    return json_data.get('category_name', 'unknown')


def organize_files_by_category(input_dir: str, max_files: int = None) -> Dict[str, List[Tuple[str, dict]]]:
    """
    按category_name组织文件
    
    Args:
        input_dir: 输入目录路径
        max_files: 最大处理文件数，None表示处理所有文件
        
    Returns:
        dict: {category_name: [(原文件路径, json数据), ...]}
    """
    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"输入目录不存在: {input_dir}")
    
    # 获取所有JSON文件
    json_files = list(input_path.glob("*.json"))
    if max_files:
        json_files = json_files[:max_files]
    
    print(f"找到 {len(json_files)} 个JSON文件")
    
    # 按类别组织文件
    category_files = defaultdict(list)
    processed_count = 0
    error_count = 0
    
    for json_file in json_files:
        json_data, success = load_json_file(str(json_file))
        
        if success:
            category = extract_category_name(json_data)
            category_files[category].append((str(json_file), json_data))
            processed_count += 1
        else:
            error_count += 1
        
        # 进度显示
        if (processed_count + error_count) % 100 == 0:
            print(f"已处理: {processed_count + error_count}/{len(json_files)} 文件")
    
    print(f"处理完成:")
    print(f"  成功处理: {processed_count} 个文件")
    print(f"  处理失败: {error_count} 个文件")
    print(f"  发现类别: {len(category_files)} 个")
    
    # 显示各类别统计
    print("\n各类别文件数量:")
    for category, files in sorted(category_files.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"  {category}: {len(files)} 个文件")
    
    return dict(category_files)


def save_organized_files(category_files: Dict[str, List[Tuple[str, dict]]], output_dir: str):
    """
    保存按类别组织的文件
    
    Args:
        category_files: 按类别组织的文件字典
        output_dir: 输出目录路径
    """
    output_path = Path(output_dir)
    
    # 创建输出目录
    if output_path.exists():
        print(f"输出目录已存在，将清空: {output_dir}")
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)
    
    # 全局文件计数器
    global_counter = 1
    
    # 按类别名称排序，确保输出顺序一致
    sorted_categories = sorted(category_files.keys())
    
    print(f"\n开始保存文件到: {output_dir}")
    
    # 创建类别映射文件
    category_mapping = {}
    
    for category in sorted_categories:
        files = category_files[category]
        category_start = global_counter
        
        print(f"\n处理类别 '{category}': {len(files)} 个文件")
        
        for i, (original_path, json_data) in enumerate(files, 1):
            # 生成新的文件名
            new_filename = f"img_{global_counter:07d}.json"
            new_file_path = output_path / new_filename
            
            # 保存JSON文件
            try:
                with open(new_file_path, 'w', encoding='utf-8') as f:
                    json.dump(json_data, f, ensure_ascii=False, indent=2)
                
                if i % 50 == 0 or i == len(files):
                    print(f"  已保存: {i}/{len(files)} 个文件")
                
            except Exception as e:
                print(f"  错误: 无法保存文件 {new_filename}: {e}")
                continue
            
            global_counter += 1
        
        # 记录类别映射
        category_end = global_counter - 1
        category_mapping[category] = {
            "file_count": len(files),
            "start_index": category_start,
            "end_index": category_end,
            "file_range": f"img_{category_start:07d}.json - img_{category_end:07d}.json"
        }
    
    # 保存类别映射信息
    mapping_file = output_path / "category_mapping.json"
    with open(mapping_file, 'w', encoding='utf-8') as f:
        json.dump(category_mapping, f, ensure_ascii=False, indent=2)
    
    # 保存整理后的统计信息
    stats = {
        "total_files": global_counter - 1,
        "total_categories": len(category_files),
        "processing_timestamp": str(Path().cwd()),
        "categories": category_mapping
    }
    
    stats_file = output_path / "organization_stats.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    
    print(f"\n整理完成!")
    print(f"总共处理了 {global_counter - 1} 个文件")
    print(f"类别映射保存至: {mapping_file}")
    print(f"统计信息保存至: {stats_file}")


def main():
    """主函数"""
    print("=== JSON文件分类整理工具 ===")
    
    # 配置参数
    input_directory = "json"  # 输入目录
    output_directory = "json_category"  # 输出目录
    max_files_to_process = None  # None表示处理所有文件，可设置数字限制处理量
    
    print(f"输入目录: {input_directory}")
    print(f"输出目录: {output_directory}")
    
    try:
        # 步骤1: 按类别组织文件
        print("\n步骤1: 分析文件并按category_name分类...")
        category_files = organize_files_by_category(input_directory, max_files_to_process)
        
        if not category_files:
            print("错误: 没有找到有效的JSON文件")
            return
        
        # 步骤2: 保存整理后的文件
        print("\n步骤2: 保存分类整理后的文件...")
        save_organized_files(category_files, output_directory)
        
        print("\n=== 整理完成 ===")
        
    except Exception as e:
        print(f"错误: {e}")
        return


if __name__ == "__main__":
    main()