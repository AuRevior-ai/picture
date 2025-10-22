#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手部骨架图生成器
使用MediaPipe识别手部21个关键点，生成两种类型的图片：
1. 仅包含手部21点的透明背景骨架图
2. 在原图上绘制手部骨架的图片
"""

import cv2
import mediapipe as mp
import numpy as np
import os
from typing import List, Tuple, Optional

class HandSkeletonGenerator:
    def __init__(self, 
                 line_color=(0, 255, 0),      # 线条颜色 (B, G, R)
                 point_color=(255, 0, 0),     # 点的颜色 (B, G, R)
                 line_thickness=3,            # 线条粗细
                 point_radius=5,              # 点的半径
                 overlay_line_thickness=2,    # 覆盖图中线条粗细
                 overlay_point_radius=4):     # 覆盖图中点的半径
        """初始化MediaPipe手部检测器和样式参数"""
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # 样式配置
        self.line_color = line_color
        self.point_color = point_color
        self.line_thickness = line_thickness
        self.point_radius = point_radius
        self.overlay_line_thickness = overlay_line_thickness
        self.overlay_point_radius = overlay_point_radius
        
        # 初始化手部检测器
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # 手部连接关系（21个点之间的连接线）
        self.hand_connections = [
            # 拇指
            (0, 1), (1, 2), (2, 3), (3, 4),
            # 食指
            (0, 5), (5, 6), (6, 7), (7, 8),
            # 中指
            (0, 9), (9, 10), (10, 11), (11, 12),
            # 无名指
            (0, 13), (13, 14), (14, 15), (15, 16),
            # 小指
            (0, 17), (17, 18), (18, 19), (19, 20)
        ]
    
    def detect_hand_landmarks(self, image: np.ndarray) -> List[List[Tuple[int, int]]]:
        """
        检测图片中的手部关键点
        
        Args:
            image: 输入图像
            
        Returns:
            List[List[Tuple[int, int]]]: 检测到的每只手的关键点坐标列表
        """
        # 转换颜色空间
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 检测手部
        results = self.hands.process(rgb_image)
        
        hands_landmarks = []
        
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                # 转换归一化坐标为像素坐标
                h, w, _ = image.shape
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    landmarks.append((x, y))
                hands_landmarks.append(landmarks)
        
        return hands_landmarks
    
    def create_skeleton_only(self, image_shape: Tuple[int, int, int], 
                           hands_landmarks: List[List[Tuple[int, int]]]) -> np.ndarray:
        """
        创建仅包含手部骨架的透明背景图片
        
        Args:
            image_shape: 原图像形状 (height, width, channels)
            hands_landmarks: 检测到的手部关键点
            
        Returns:
            np.ndarray: 透明背景的骨架图
        """
        # 创建透明背景图像 (BGRA格式)
        skeleton_img = np.zeros((image_shape[0], image_shape[1], 4), dtype=np.uint8)
        
        # 为每只手绘制骨架
        for landmarks in hands_landmarks:
            # 绘制连接线
            for connection in self.hand_connections:
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                # 使用BGRA格式的颜色 (B, G, R, A)
                line_color_bgra = (*self.line_color, 255)
                cv2.line(skeleton_img, start_point, end_point, line_color_bgra, self.line_thickness)
            
            # 绘制关键点
            for point in landmarks:
                # 使用BGRA格式的颜色 (B, G, R, A)
                point_color_bgra = (*self.point_color, 255)
                cv2.circle(skeleton_img, point, self.point_radius, point_color_bgra, -1)
        
        return skeleton_img
    
    def create_overlay_image(self, original_image: np.ndarray, 
                           hands_landmarks: List[List[Tuple[int, int]]],
                           use_multicolor_points=True) -> np.ndarray:
        """
        在原图上绘制手部骨架
        
        Args:
            original_image: 原始图像
            hands_landmarks: 检测到的手部关键点
            use_multicolor_points: 是否对不同类型的点使用不同颜色
            
        Returns:
            np.ndarray: 带有骨架标注的原图
        """
        overlay_img = original_image.copy()
        
        # 为每只手绘制骨架
        for landmarks in hands_landmarks:
            # 绘制连接线
            for connection in self.hand_connections:
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                cv2.line(overlay_img, start_point, end_point, self.line_color, self.overlay_line_thickness)
            
            # 绘制关键点
            for i, point in enumerate(landmarks):
                if use_multicolor_points:
                    # 不同类型的点用不同颜色
                    if i == 0:  # 手腕
                        color = (255, 0, 0)  # 蓝色
                    elif i in [4, 8, 12, 16, 20]:  # 指尖
                        color = (0, 0, 255)  # 红色
                    else:  # 其他关节点
                        color = (0, 255, 255)  # 黄色
                else:
                    # 使用统一颜色
                    color = self.point_color
                
                cv2.circle(overlay_img, point, self.overlay_point_radius, color, -1)
                # 添加点的编号
                cv2.putText(overlay_img, str(i), (point[0]+5, point[1]-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return overlay_img
    
    def process_image(self, input_path: str, output_dir: str = None, 
                     save_skeleton_only: bool = True, 
                     save_overlay: bool = True,
                     use_multicolor_points: bool = True) -> bool:
        """
        处理图片并生成两种输出
        
        Args:
            input_path: 输入图片路径
            output_dir: 输出目录，默认为输入图片所在目录
            save_skeleton_only: 是否保存透明背景的骨架图
            save_overlay: 是否保存带骨架的原图
            use_multicolor_points: 在覆盖图中是否对不同类型的点使用不同颜色
            
        Returns:
            bool: 处理是否成功
        """
        if not os.path.exists(input_path):
            print(f"错误：找不到输入图片 {input_path}")
            return False
        
        # 使用cv2.imdecode来读取含有中文路径的图片
        try:
            # 先用numpy读取文件数据
            with open(input_path, 'rb') as f:
                img_data = f.read()
            # 转换为numpy数组
            img_array = np.frombuffer(img_data, np.uint8)
            # 用cv2解码
            image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"错误：无法读取图片 {input_path}, 错误信息: {e}")
            return False
            
        if image is None:
            print(f"错误：无法解码图片 {input_path}")
            return False
        
        print(f"正在处理图片：{input_path}")
        print(f"图片尺寸：{image.shape}")
        
        # 检测手部关键点
        hands_landmarks = self.detect_hand_landmarks(image)
        
        if not hands_landmarks:
            print("警告：未检测到手部关键点")
            return False
        
        print(f"检测到 {len(hands_landmarks)} 只手")
        
        # 设置输出目录
        if output_dir is None:
            output_dir = os.path.dirname(input_path)
        
        # 创建输出文件名
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        
        saved_files = []
        
        # 生成仅骨架图（透明背景）
        if save_skeleton_only:
            skeleton_only_path = os.path.join(output_dir, f"{base_name}_skeleton_only.png")
            skeleton_img = self.create_skeleton_only(image.shape, hands_landmarks)
            # 使用cv2.imencode保存含中文路径的图片
            is_success, encoded_img = cv2.imencode('.png', skeleton_img)
            if is_success:
                with open(skeleton_only_path, 'wb') as f:
                    f.write(encoded_img.tobytes())
                print(f"已保存透明背景骨架图：{skeleton_only_path}")
                saved_files.append(skeleton_only_path)
        
        # 生成带骨架的原图
        if save_overlay:
            overlay_path = os.path.join(output_dir, f"{base_name}_with_overlay.jpg")
            overlay_img = self.create_overlay_image(image, hands_landmarks, use_multicolor_points)
            is_success, encoded_img = cv2.imencode('.jpg', overlay_img)
            if is_success:
                with open(overlay_path, 'wb') as f:
                    f.write(encoded_img.tobytes())
                print(f"已保存带骨架标注的原图：{overlay_path}")
                saved_files.append(overlay_path)
        
        print(f"共保存了 {len(saved_files)} 个文件")
        return True

def main():
    """主函数 - 可配置的手部骨架生成"""
    
    # ======= 配置区域 - 您可以修改以下参数 =======
    
    # 骨架样式配置
    line_color = (0, 255, 0)        # 线条颜色 (B, G, R) - 绿色
    point_color = (255, 0, 0)       # 点的颜色 (B, G, R) - 蓝色
    line_thickness = 3              # 线条粗细
    point_radius = 5                # 点的半径
    overlay_line_thickness = 2      # 覆盖图中线条粗细
    overlay_point_radius = 4        # 覆盖图中点的半径
    
    # 输出选项
    save_skeleton_only = True       # 是否保存透明背景骨架图
    save_overlay = True             # 是否保存原图+骨架
    use_multicolor_points = True    # 在覆盖图中是否对不同点使用不同颜色
    
    # 输入图片路径
    input_image_path = "需要获取骨架图的手部图片.jpg"
    
    # ======= 颜色预设 (取消注释来使用) =======
    
    # 预设1：经典绿色线条 + 蓝色点
    # line_color = (0, 255, 0)     # 绿色线条
    # point_color = (255, 0, 0)    # 蓝色点
    
    # 预设2：红色线条 + 黄色点
    # line_color = (0, 0, 255)     # 红色线条
    # point_color = (0, 255, 255)  # 黄色点
    
    # 预设3：蓝色线条 + 白色点
    # line_color = (255, 0, 0)     # 蓝色线条
    # point_color = (255, 255, 255) # 白色点
    
    # 预设4：紫色线条 + 橙色点
    # line_color = (255, 0, 128)   # 紫色线条
    # point_color = (0, 165, 255)  # 橙色点
    
    # 预设5：粗线条样式
    # line_thickness = 5
    # point_radius = 8
    # overlay_line_thickness = 4
    # overlay_point_radius = 6
    
    print("=" * 50)
    print("手部骨架图生成器")
    print("=" * 50)
    print(f"当前配置：")
    print(f"  线条颜色 (BGR): {line_color}")
    print(f"  点的颜色 (BGR): {point_color}")
    print(f"  线条粗细: {line_thickness}")
    print(f"  点的半径: {point_radius}")
    print(f"  保存透明背景骨架图: {save_skeleton_only}")
    print(f"  保存原图+骨架: {save_overlay}")
    print(f"  使用多彩点: {use_multicolor_points}")
    print("=" * 50)
    
    # 创建手部骨架生成器
    generator = HandSkeletonGenerator(
        line_color=line_color,
        point_color=point_color,
        line_thickness=line_thickness,
        point_radius=point_radius,
        overlay_line_thickness=overlay_line_thickness,
        overlay_point_radius=overlay_point_radius
    )
    
    # 检查文件是否存在
    if not os.path.exists(input_image_path):
        print(f"错误：找不到图片文件 {input_image_path}")
        print("请确保图片文件在当前目录下")
        return
    
    # 处理图片
    success = generator.process_image(
        input_path=input_image_path,
        save_skeleton_only=save_skeleton_only,
        save_overlay=save_overlay,
        use_multicolor_points=use_multicolor_points
    )
    
    if success:
        print("\n✅ 处理完成！")
        if save_skeleton_only:
            print("🎨 透明背景骨架图: [文件名]_skeleton_only.png")
        if save_overlay:
            print("📸 原图+骨架图: [文件名]_with_overlay.jpg")
        print("\n💡 提示：修改main()函数中的配置参数可以自定义颜色和粗细")
    else:
        print("❌ 处理失败！")

def demo_different_styles():
    """演示不同样式的函数"""
    input_path = "需要获取骨架图的手部图片.jpg"
    
    if not os.path.exists(input_path):
        print("找不到演示图片")
        return
    
    # 样式1：经典样式
    print("生成样式1：经典绿色...")
    gen1 = HandSkeletonGenerator(
        line_color=(0, 255, 0),     # 绿色
        point_color=(255, 0, 0),    # 蓝色
        line_thickness=2,
        point_radius=4
    )
    gen1.process_image(input_path, save_skeleton_only=True, save_overlay=False)
    
    # 样式2：粗线条红色
    print("生成样式2：粗线条红色...")
    gen2 = HandSkeletonGenerator(
        line_color=(0, 0, 255),     # 红色
        point_color=(0, 255, 255),  # 黄色
        line_thickness=5,
        point_radius=7
    )
    gen2.process_image(input_path, save_skeleton_only=True, save_overlay=False)
    
    print("演示完成！查看生成的不同样式图片。")

if __name__ == "__main__":
    # 运行主程序
    main()
    
    # 如果要演示不同样式，取消注释下面这行
    # demo_different_styles()