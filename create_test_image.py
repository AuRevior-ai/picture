#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创建测试图片，用于测试边界框绘制工具
"""

import cv2
import numpy as np

def create_test_image():
    """创建一个测试图片"""
    # 创建一个1176x783的图片
    width, height = 1176, 783
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 填充背景颜色（浅灰色）
    image.fill(200)
    
    # 绘制一些简单的形状来模拟内容
    # 绘制几个矩形区域来模拟长颈鹿和手
    
    # 模拟长颈鹿位置
    giraffe_positions = [
        (153, 121, 241, 617),  # 长颈鹿1
        (287, 74, 295, 648),   # 长颈鹿2  
        (494, 94, 164, 644),   # 长颈鹿3
        (660, 125, 308, 603),  # 长颈鹿4
    ]
    
    # 目标长颈鹿
    target_giraffe = (343, 228, 122, 493)
    
    # 手的位置
    hand = (0, 381, 380, 402)
    
    # 绘制长颈鹿区域（黄色）
    for x, y, w, h in giraffe_positions:
        cv2.rectangle(image, (x, y), (x+w, y+h), (100, 200, 200), -1)
        cv2.putText(image, "Giraffe", (x+10, y+30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # 绘制目标长颈鹿（橙色）
    x, y, w, h = target_giraffe
    cv2.rectangle(image, (x, y), (x+w, y+h), (50, 150, 255), -1)
    cv2.putText(image, "Target", (x+10, y+30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    # 绘制手的区域（绿色）
    x, y, w, h = hand
    cv2.rectangle(image, (x, y), (x+w, y+h), (100, 255, 100), -1)
    cv2.putText(image, "Hand", (x+10, y+30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    return image

if __name__ == "__main__":
    # 创建测试图片
    test_image = create_test_image()
    
    # 保存为CSV中指定的文件名
    filename = "微信图片_20251012205325_1156_1.png"
    
    # 使用cv2.imencode处理中文文件名
    is_success, encoded_img = cv2.imencode('.png', test_image)
    if is_success:
        encoded_img.tofile(filename)
        print(f"测试图片已创建: {filename}")
    else:
        print("创建图片失败")