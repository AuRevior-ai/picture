#!/usr/bin/env python3
"""
JSON文件按category_name分类重命名 - 简化版
"""

import json
import os
from pathlib import Path
from collections import defaultdict


def main():
    # 配置
    input_dir = "json"
    output_dir = "json_category"
    
    print(f"开始整理 {input_dir} 中的JSON文件...")
    
    # 创建输出目录
    output_path = Path(output_dir)
    if output_path.exists():
        import shutil
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True)
    
    # 收集所有文件按类别分组
    categories = defaultdict(list)
    
    json_files = list(Path(input_dir).glob("*.json"))
    print(f"找到 {len(json_files)} 个JSON文件")
    
    # 分类
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            category = data.get('category_name', 'unknown')
            categories[category].append((json_file, data))
        except Exception as e:
            print(f"跳过文件 {json_file}: {e}")
    
    # 按类别名排序并重新编号
    counter = 1
    for category in sorted(categories.keys()):
        files = categories[category]
        print(f"处理类别 '{category}': {len(files)} 个文件")
        
        for original_file, json_data in files:
            new_filename = f"img_{counter:07d}.json"
            new_path = output_path / new_filename
            
            # 保存文件
            with open(new_path, 'w', encoding='utf-8') as f:
                json.dump(json_data, f, ensure_ascii=False, indent=2)
            
            counter += 1
    
    # 保存映射信息
    mapping = {}
    start_idx = 1
    for category in sorted(categories.keys()):
        count = len(categories[category])
        end_idx = start_idx + count - 1
        mapping[category] = {
            "count": count,
            "range": f"img_{start_idx:07d}.json - img_{end_idx:07d}.json"
        }
        start_idx += count
    
    with open(output_path / "category_mapping.json", 'w', encoding='utf-8') as f:
        json.dump(mapping, f, ensure_ascii=False, indent=2)
    
    print(f"\n完成! 共处理 {counter-1} 个文件")
    print(f"输出目录: {output_dir}")
    print(f"类别映射: {output_dir}/category_mapping.json")


if __name__ == "__main__":
    main()