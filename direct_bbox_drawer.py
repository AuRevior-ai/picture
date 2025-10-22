#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接绘制边界框脚本
根据指定的颜色和设置为图片添加标注框
"""

import cv2
import pandas as pd
import numpy as np
import os

def draw_bboxes_on_image():
    """根据CSV文件在图片上绘制边界框"""
    
    # 输入文件
    image_path = "new_target.png"
    csv_path = "new_target.csv"
    output_path = "new_target_with_bboxes.png"
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"错误: 找不到图片文件 {image_path}")
        return False
    
    if not os.path.exists(csv_path):
        print(f"错误: 找不到CSV文件 {csv_path}")
        return False
    
    # 读取图片
    try:
        img_array = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        if image is None:
            raise Exception("无法解码图片")
    except Exception as e:
        print(f"错误: 无法读取图片 {image_path}, {str(e)}")
        return False
    
    # 读取CSV文件
    try:
        df = pd.read_csv(csv_path)
        print(f"成功读取CSV文件，共{len(df)}条标注数据")
    except Exception as e:
        print(f"错误: 无法读取CSV文件 {csv_path}, {str(e)}")
        return False
    
    # 定义颜色映射 (BGR格式)
    color_map = {
        "hand": (0, 255, 0),             # 绿色 (原手的颜色)
        "target person": (0, 0, 255),   # 正红色 (原目标长颈鹿的颜色)
        "boat": (255, 255, 128),         # 浅蓝色 (原长颈鹿的颜色)
        "person": (255, 255, 128),       # 浅蓝色 (原长颈鹿的颜色)
        "bike": (255, 255, 128)          # 浅蓝色 (原长颈鹿的颜色)
    }
    
    # 定义线条粗细映射
    thickness_map = {
        "target person": 3,  # target person 使用粗细为3的线条
        "hand": 1,
        "boat": 1,
        "person": 1,
        "bike": 1
    }
    
    print(f"开始在图片上绘制边界框...")
    print(f"图片尺寸: {image.shape}")
    
    # 绘制每个边界框
    drawn_count = 0
    for index, row in df.iterrows():
        label_name = row['label_name']
        bbox_x = int(row['bbox_x'])
        bbox_y = int(row['bbox_y'])
        bbox_width = int(row['bbox_width'])
        bbox_height = int(row['bbox_height'])
        
        # 计算边界框的右下角坐标
        x2 = bbox_x + bbox_width
        y2 = bbox_y + bbox_height
        
        # 获取颜色和线条粗细
        color = color_map.get(label_name, (255, 255, 255))  # 默认白色
        thickness = thickness_map.get(label_name, 1)  # 默认粗细为1
        
        # 绘制矩形框
        cv2.rectangle(image, (bbox_x, bbox_y), (x2, y2), color, thickness)
        
        # 添加YOLO风格的文字标签
        # 设置字体参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        font_thickness = 2
        
        # 获取文字尺寸
        (text_width, text_height), baseline = cv2.getTextSize(label_name, font, font_scale, font_thickness)
        
        # 计算文字背景框位置
        text_x = bbox_x
        text_y = bbox_y - 10  # 文字在边界框上方
        
        # 如果文字超出图片上边界，则放在边界框内部上方
        if text_y - text_height < 0:
            text_y = bbox_y + text_height + 10
        
        # 绘制文字背景矩形（半透明效果）
        bg_x1 = text_x
        bg_y1 = text_y - text_height - 5
        bg_x2 = text_x + text_width + 10
        bg_y2 = text_y + 5
        
        # 确保背景框不超出图像边界
        bg_x1 = max(0, bg_x1)
        bg_y1 = max(0, bg_y1)
        bg_x2 = min(image.shape[1], bg_x2)
        bg_y2 = min(image.shape[0], bg_y2)
        
        # 创建半透明背景
        overlay = image.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
        alpha = 0.7  # 背景透明度
        cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        
        # 绘制文字标签
        text_color = (255, 255, 255)  # 白色文字
        cv2.putText(image, label_name, (text_x + 5, text_y), font, font_scale, text_color, font_thickness)
        
        print(f"绘制 {label_name}: ({bbox_x}, {bbox_y}) 到 ({x2}, {y2}), 颜色: {color}")
        drawn_count += 1
    
    print(f"共绘制了 {drawn_count} 个边界框")
    
    # 保存结果图片
    try:
        is_success, encoded_img = cv2.imencode('.png', image)
        if is_success:
            encoded_img.tofile(output_path)
            print(f"成功保存带边界框的图片到: {output_path}")
            return True
        else:
            raise Exception("图片编码失败")
    except Exception as e:
        print(f"错误: 保存图片失败 {str(e)}")
        return False

def main():
    """主函数"""
    print("开始处理图片标注...")
    print("=" * 50)
    
    success = draw_bboxes_on_image()
    
    print("=" * 50)
    if success:
        print("处理完成！")
        print("输出文件: anno_with_bboxes.png")
    else:
        print("处理失败！")

if __name__ == "__main__":
    main()