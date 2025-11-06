#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手部骨架图生成器 - 简化版本
提供图形化界面来手动添加点和线，全局调整颜色和粗细
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk

class HandSkeletonEasyGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("手部骨架图生成器 - 简化版")
        self.root.geometry("1200x800")
        
        # MediaPipe初始化
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.2,
            min_tracking_confidence=0.2
        )
        
        # 手部连接关系
        self.hand_connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),    # 拇指
            (0, 5), (5, 6), (6, 7), (7, 8),    # 食指
            (0, 9), (9, 10), (10, 11), (11, 12),  # 中指
            (0, 13), (13, 14), (14, 15), (15, 16),  # 无名指
            (0, 17), (17, 18), (18, 19), (19, 20)   # 小指
        ]
        # 当前图像和检测结果
        self.original_image = None
        self.hands_landmarks = []
        self.current_preview = None
        
        # 视图与缩放（用于鼠标滚轮放大/缩小）
        self.zoom = None           # 当前缩放倍数（像素到画布像素），None 表示尚未初始化（按窗口自适应）
                    # 始终“仅骨架”：不叠加原图背景
        h, w = self.original_image.shape[:2]
        transparent = bool(self.params['background_transparent'])
        if transparent:
            # 透明背景 RGBA
            save_img = np.zeros((h, w, 4), dtype=np.uint8)
            line_color = (*self.params['line_color'], 255)
            point_color = (*self.params['point_color'], 255)
            text_color = (255, 255, 255, 255)
        else:
            # 纯白背景 BGR
            save_img = np.full((h, w, 3), 255, dtype=np.uint8)
            line_color = self.params['line_color']
            point_color = self.params['point_color']
            text_color = (255, 255, 255)

        # 绘制自动检测的骨架
        for landmarks in self.hands_landmarks:
            for connection in self.hand_connections:
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                cv2.line(save_img, start_point, end_point, line_color, self.params['line_thickness'], lineType=cv2.LINE_AA)
            for i, point in enumerate(landmarks):
                cv2.circle(save_img, point, self.params['point_radius'], point_color, -1)
                cv2.circle(save_img, point, self.params['point_radius'], point_color, 1, lineType=cv2.LINE_AA)
                if self.params['show_point_numbers']:
                    cv2.putText(save_img, str(i), (point[0]+5, point[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)

        # 绘制手动添加的骨架
        for connection in self.manual_connections:
            if connection[0] < len(self.manual_points) and connection[1] < len(self.manual_points):
                start_point = self.manual_points[connection[0]]
                end_point = self.manual_points[connection[1]]
                cv2.line(save_img, start_point, end_point, line_color, self.params['line_thickness'], lineType=cv2.LINE_AA)
        for i, point in enumerate(self.manual_points):
            cv2.circle(save_img, point, self.params['point_radius'], point_color, -1)
            cv2.circle(save_img, point, self.params['point_radius'], point_color, 1, lineType=cv2.LINE_AA)
            if self.params['show_point_numbers']:
                cv2.putText(save_img, f"M{i}", (point[0]+5, point[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)

        # 图片加载
        ttk.Button(control_frame, text="加载图片", command=self.browse_image).pack(pady=5, fill=tk.X)
        
        # 分隔线
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # 全局颜色设置
        color_frame = ttk.LabelFrame(control_frame, text="全局颜色设置")
        color_frame.pack(fill=tk.X, pady=5)
        
        # 线条颜色
        line_color_frame = ttk.Frame(color_frame)
        line_color_frame.pack(fill=tk.X, pady=2)
        ttk.Label(line_color_frame, text="线条颜色:").pack(side=tk.LEFT)
        self.line_color_btn = tk.Button(line_color_frame, width=3, height=1, 
                                       bg=self.rgb_to_hex(self.params['line_color']),
                                       command=lambda: self.choose_color('line_color'))
        self.line_color_btn.pack(side=tk.RIGHT)
        
        # 点颜色
        point_color_frame = ttk.Frame(color_frame)
        point_color_frame.pack(fill=tk.X, pady=2)
        ttk.Label(point_color_frame, text="关键点颜色:").pack(side=tk.LEFT)
        self.point_color_btn = tk.Button(point_color_frame, width=3, height=1,
                                        bg=self.rgb_to_hex(self.params['point_color']),
                                        command=lambda: self.choose_color('point_color'))
        self.point_color_btn.pack(side=tk.RIGHT)
        
        # 粗细设置
        thickness_frame = ttk.LabelFrame(control_frame, text="全局粗细设置")
        thickness_frame.pack(fill=tk.X, pady=5)
        
        # 线条粗细
        ttk.Label(thickness_frame, text="线条粗细:").pack(anchor=tk.W)
        self.line_thickness_var = tk.IntVar(value=self.params['line_thickness'])
        line_thickness_scale = ttk.Scale(thickness_frame, from_=1, to=10, 
                                        variable=self.line_thickness_var,
                                        orient=tk.HORIZONTAL,
                                        command=self.on_thickness_change)
        line_thickness_scale.pack(fill=tk.X)
        self.line_thickness_label = ttk.Label(thickness_frame, text=f"当前: {self.params['line_thickness']}")
        self.line_thickness_label.pack()
        
        # 关键点大小
        ttk.Label(thickness_frame, text="关键点大小:").pack(anchor=tk.W)
        self.point_radius_var = tk.IntVar(value=self.params['point_radius'])
        point_radius_scale = ttk.Scale(thickness_frame, from_=1, to=15,
                                      variable=self.point_radius_var,
                                      orient=tk.HORIZONTAL,
                                      command=self.on_radius_change)
        point_radius_scale.pack(fill=tk.X)
        self.point_radius_label = ttk.Label(thickness_frame, text=f"当前: {self.params['point_radius']}")
        self.point_radius_label.pack()
        
        # 显示选项
        options_frame = ttk.LabelFrame(control_frame, text="显示选项")
        options_frame.pack(fill=tk.X, pady=5)
        
        self.show_numbers_var = tk.BooleanVar(value=self.params['show_point_numbers'])
        ttk.Checkbutton(options_frame, text="显示点编号", 
                       variable=self.show_numbers_var,
                       command=self.on_option_change).pack(anchor=tk.W)
        
        self.transparent_bg_var = tk.BooleanVar(value=self.params['background_transparent'])
        ttk.Checkbutton(options_frame, text="透明背景", 
                       variable=self.transparent_bg_var,
                       command=self.on_option_change).pack(anchor=tk.W)
        
        # 手动编辑功能
        edit_frame = ttk.LabelFrame(control_frame, text="手动编辑")
        edit_frame.pack(fill=tk.X, pady=5)
        
        self.edit_mode_var = tk.BooleanVar(value=self.edit_mode)
        self.edit_mode_checkbox = ttk.Checkbutton(edit_frame, text="编辑模式", 
                                                 variable=self.edit_mode_var,
                                                 command=self.toggle_edit_mode)
        self.edit_mode_checkbox.pack(anchor=tk.W)
        
        edit_buttons_frame = ttk.Frame(edit_frame)
        edit_buttons_frame.pack(fill=tk.X, pady=2)
        
        ttk.Button(edit_buttons_frame, text="删除上一点", command=self.delete_last_point).pack(side=tk.LEFT, padx=2)
        ttk.Button(edit_buttons_frame, text="撤销连接", command=self.undo_last_connection).pack(side=tk.LEFT, padx=2)
        
        edit_buttons_frame2 = ttk.Frame(edit_frame)
        edit_buttons_frame2.pack(fill=tk.X, pady=2)
        
        ttk.Button(edit_buttons_frame2, text="清除所有点", command=self.clear_manual_points).pack(side=tk.LEFT, padx=2)
        
        self.edit_status_label = ttk.Label(edit_frame, text="点击图片添加点，点击两个点连线")
        self.edit_status_label.pack()
        
        # 保存选项
        save_frame = ttk.LabelFrame(control_frame, text="保存选项")
        save_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(save_frame, text="保存仅骨架图", command=self.save_skeleton_only).pack(fill=tk.X, pady=1)
        ttk.Button(save_frame, text="保存叠加图", command=self.save_overlay).pack(fill=tk.X, pady=1)
        ttk.Button(save_frame, text="保存两种图片", command=self.save_both).pack(fill=tk.X, pady=1)
        
        # 右侧预览区域
        preview_frame = ttk.LabelFrame(main_frame, text="预览区域")
        preview_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # 创建滚动区域
        canvas_frame = ttk.Frame(preview_frame)
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.canvas = tk.Canvas(canvas_frame, bg='white')
        scrollbar_v = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        scrollbar_h = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=scrollbar_v.set, xscrollcommand=scrollbar_h.set)
        
        scrollbar_v.pack(side=tk.RIGHT, fill=tk.Y)
        scrollbar_h.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # 绑定鼠标事件
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<Motion>", self.on_canvas_motion)
        # 鼠标滚轮缩放（Windows）
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        
        # 状态栏
        self.status_var = tk.StringVar(value="请加载图片")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def rgb_to_hex(self, rgb):
        """RGB转十六进制"""
        return f"#{rgb[2]:02x}{rgb[1]:02x}{rgb[0]:02x}"
    
    def hex_to_rgb(self, hex_color):
        """十六进制转RGB (BGR格式)"""
        hex_color = hex_color.lstrip('#')
        rgb = tuple(int(hex_color[i:i+2], 16) for i in (0, 2, 4))
        return (rgb[2], rgb[1], rgb[0])  # 转为BGR
    
    def choose_color(self, color_type):
        """选择颜色"""
        current_color = self.params[color_type]
        hex_color = self.rgb_to_hex(current_color)
        
        color = colorchooser.askcolor(initialcolor=hex_color)
        if color[1]:  # 如果用户选择了颜色
            new_rgb = self.hex_to_rgb(color[1])
            self.params[color_type] = new_rgb
            
            # 更新按钮颜色
            if color_type == 'line_color':
                self.line_color_btn.config(bg=color[1])
            else:
                self.point_color_btn.config(bg=color[1])
            
            self.update_preview()
    
    def on_thickness_change(self, value):
        """线条粗细改变"""
        self.params['line_thickness'] = int(float(value))
        self.line_thickness_label.config(text=f"当前: {self.params['line_thickness']}")
        self.update_preview()
    
    def on_radius_change(self, value):
        """关键点大小改变"""
        self.params['point_radius'] = int(float(value))
        self.point_radius_label.config(text=f"当前: {self.params['point_radius']}")
        self.update_preview()
    
    def on_option_change(self):
        """显示选项改变"""
        self.params['show_point_numbers'] = self.show_numbers_var.get()
        self.params['background_transparent'] = self.transparent_bg_var.get()
        self.update_preview()
    
    def browse_image(self):
        """浏览选择图片"""
        file_path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        if file_path:
            self.load_image(file_path)
    
    def load_image(self, file_path):
        """加载图片"""
        try:
            # 使用cv2.imdecode处理中文路径
            img_array = np.fromfile(file_path, dtype=np.uint8)
            self.original_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            
            if self.original_image is None:
                raise Exception("无法读取图片")
            
            self.status_var.set(f"已加载: {os.path.basename(file_path)}")
            
            # 检测手部关键点
            self.detect_hands()
            self.update_preview()
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图片失败: {str(e)}")
    
    def detect_hands(self):
        """检测手部关键点"""
        if self.original_image is None:
            return
        
        rgb_image = cv2.cvtColor(self.original_image, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_image)
        
        self.hands_landmarks = []
        if results.multi_hand_landmarks:
            h, w, _ = self.original_image.shape
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = []
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    landmarks.append((x, y))
                self.hands_landmarks.append(landmarks)
        
        self.status_var.set(f"检测到 {len(self.hands_landmarks)} 只手")
    
    def create_preview_image(self):
        """创建预览图像"""
        if self.original_image is None:
            return None
        
        if self.params['background_transparent']:
            # 创建透明背景
            h, w, _ = self.original_image.shape
            preview_img = np.zeros((h, w, 4), dtype=np.uint8)
        else:
            # 使用原图
            preview_img = self.original_image.copy()
        
        # 绘制自动检测的手部骨架
        for landmarks in self.hands_landmarks:
            # 绘制连接线
            for connection in self.hand_connections:
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                if self.params['background_transparent']:
                    color = (*self.params['line_color'], 255)
                else:
                    color = self.params['line_color']
                cv2.line(preview_img, start_point, end_point, color, self.params['line_thickness'], lineType=cv2.LINE_AA)
            
            # 绘制关键点
            for i, point in enumerate(landmarks):
                if self.params['background_transparent']:
                    color = (*self.params['point_color'], 255)
                else:
                    color = self.params['point_color']
                # 先填充再画AA边缘，获得更平滑的圆点
                cv2.circle(preview_img, point, self.params['point_radius'], color, -1)
                cv2.circle(preview_img, point, self.params['point_radius'], color, 1, lineType=cv2.LINE_AA)
                
                # 显示点编号
                if self.params['show_point_numbers']:
                    text_color = (255, 255, 255) if not self.params['background_transparent'] else (255, 255, 255, 255)
                    cv2.putText(preview_img, str(i), (point[0]+5, point[1]-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
        
        # 绘制手动添加的连接线
        for connection in self.manual_connections:
            if connection[0] < len(self.manual_points) and connection[1] < len(self.manual_points):
                start_point = self.manual_points[connection[0]]
                end_point = self.manual_points[connection[1]]
                if self.params['background_transparent']:
                    color = (*self.params['line_color'], 255)
                else:
                    color = self.params['line_color']
                cv2.line(preview_img, start_point, end_point, color, self.params['line_thickness'], lineType=cv2.LINE_AA)
        
        # 绘制手动添加的关键点
        for i, point in enumerate(self.manual_points):
            # 使用全局点颜色
            if self.params['background_transparent']:
                color = (*self.params['point_color'], 255)
            else:
                color = self.params['point_color']
            
            # 如果是选中的点，使用高亮颜色
            if self.selected_point == i:
                if self.params['background_transparent']:
                    color = (255, 255, 0, 255)  # 黄色高亮
                else:
                    color = (0, 255, 255)  # 黄色高亮
            
            cv2.circle(preview_img, point, self.params['point_radius'], color, -1)
            cv2.circle(preview_img, point, self.params['point_radius'], color, 1, lineType=cv2.LINE_AA)
            
            # 显示手动点编号
            if self.params['show_point_numbers']:
                text_color = (255, 255, 255) if not self.params['background_transparent'] else (255, 255, 255, 255)
                cv2.putText(preview_img, f"M{i}", (point[0]+5, point[1]-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
        
        return preview_img
    
    def update_preview(self):
        """更新预览"""
        preview_img = self.create_preview_image()
        if preview_img is None:
            return
        
        self.current_preview = preview_img
        
        # 转换为PIL图像以便裁剪/缩放
        if len(preview_img.shape) == 3 and preview_img.shape[2] == 4:
            # RGBA图像
            img_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGRA2RGBA)
        else:
            # BGR图像
            img_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
        
        pil_img = Image.fromarray(img_rgb)
        
        # 计算视窗并进行裁剪/缩放后绘制到画布
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            img_width, img_height = pil_img.size
            # 初始化缩放：自适应窗口（整体可见，不放大）
            if self.zoom is None:
                fit = min(canvas_width / img_width, canvas_height / img_height)
                self.zoom = min(1.0, max(self.min_zoom, fit))
                self.view_cx = img_width // 2
                self.view_cy = img_height // 2
            
            # 视窗尺寸（以图像坐标为单位）
            view_w = max(1, int(canvas_width / self.zoom))
            view_h = max(1, int(canvas_height / self.zoom))
            
            # 由中心计算左上，确保在图像范围内
            left = int(self.view_cx - view_w / 2)
            top = int(self.view_cy - view_h / 2)
            left = max(0, min(left, img_width - view_w))
            top = max(0, min(top, img_height - view_h))
            right = left + view_w
            bottom = top + view_h
            
            # 存储当前视窗位置，供坐标换算使用
            self.view_left, self.view_top = left, top
            
            # 裁剪并缩放至画布大小
            crop = pil_img.crop((left, top, right, bottom))
            pil_img = crop.resize((canvas_width, canvas_height), Image.Resampling.LANCZOS)
        
        self.photo = ImageTk.PhotoImage(pil_img)
        
        # 清除画布并显示图像
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def on_mouse_wheel(self, event):
        """鼠标滚轮缩放，围绕鼠标位置放大/缩小当前视图"""
        if self.original_image is None or self.current_preview is None:
            return
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            return
        # 当前图像尺寸
        img_h, img_w = self.original_image.shape[:2]
        if self.zoom is None:
            self.zoom = min(1.0, max(self.min_zoom, min(canvas_w / img_w, canvas_h / img_h)))
            self.view_cx = img_w // 2
            self.view_cy = img_h // 2
        
        # 计算缩放因子（Windows: event.delta 为 120 的倍数）
        step = 1.1
        factor = step if event.delta > 0 else (1.0 / step)
        new_zoom = max(self.min_zoom, min(self.max_zoom, self.zoom * factor))
        if abs(new_zoom - self.zoom) < 1e-6:
            return
        
        # 使鼠标下的图像点在缩放后仍保持在相同的画布位置
        # 先求缩放前鼠标指向的图像坐标
        # 当前视窗尺寸
        view_w = max(1, int(canvas_w / self.zoom))
        view_h = max(1, int(canvas_h / self.zoom))
        left = int(self.view_cx - view_w / 2)
        top = int(self.view_cy - view_h / 2)
        left = max(0, min(left, img_w - view_w))
        top = max(0, min(top, img_h - view_h))
        img_x_under_cursor = left + event.x / self.zoom
        img_y_under_cursor = top + event.y / self.zoom
        
        # 计算新视窗使该点映射到相同画布坐标
        new_view_w = max(1, int(canvas_w / new_zoom))
        new_view_h = max(1, int(canvas_h / new_zoom))
        new_left = img_x_under_cursor - event.x / new_zoom
        new_top = img_y_under_cursor - event.y / new_zoom
        # 约束在图像范围内
        new_left = max(0, min(int(new_left), img_w - new_view_w))
        new_top = max(0, min(int(new_top), img_h - new_view_h))
        self.view_cx = new_left + new_view_w // 2
        self.view_cy = new_top + new_view_h // 2
        self.zoom = new_zoom
        
        # 刷新显示
        self.update_preview()
    
    def toggle_edit_mode(self):
        """切换编辑模式"""
        self.edit_mode = self.edit_mode_var.get()
        if self.edit_mode:
            self.status_var.set("编辑模式：点击添加关键点，点击两个点连线")
        else:
            self.status_var.set("预览模式")
            self.selected_point = None
    
    def delete_last_point(self):
        """删除最后一个手动添加的点"""
        if self.manual_points:
            # 获取要删除的点的索引
            last_point_idx = len(self.manual_points) - 1
            
            # 删除与该点相关的所有连接
            self.manual_connections = [
                conn for conn in self.manual_connections 
                if conn[0] != last_point_idx and conn[1] != last_point_idx
            ]
            
            # 更新剩余连接的索引（大于删除点索引的都要减1）
            updated_connections = []
            for conn in self.manual_connections:
                new_conn = (
                    conn[0] - 1 if conn[0] > last_point_idx else conn[0],
                    conn[1] - 1 if conn[1] > last_point_idx else conn[1]
                )
                updated_connections.append(new_conn)
            self.manual_connections = updated_connections
            
            # 删除点
            self.manual_points.pop()
            
            # 如果删除的是当前选中的点，清除选择
            if self.selected_point == last_point_idx:
                self.selected_point = None
            elif self.selected_point is not None and self.selected_point > last_point_idx:
                self.selected_point -= 1
            
            self.update_preview()
            self.status_var.set(f"已删除最后一个点 M{last_point_idx}")
        else:
            self.status_var.set("没有可删除的手动点")
    
    def clear_manual_points(self):
        """清除所有手动添加的点和连接"""
        self.manual_points = []
        self.manual_connections = []
        self.selected_point = None
        self.update_preview()
        self.status_var.set("已清除所有手动点和连接")
    
    def undo_last_connection(self):
        """撤销最后一条连接"""
        if self.manual_connections:
            self.manual_connections.pop()
            self.update_preview()
            self.status_var.set("已撤销最后一条连接")
        else:
            self.status_var.set("没有可撤销的连接")
    
    def on_canvas_click(self, event):
        """画布点击事件"""
        if not self.edit_mode or self.original_image is None:
            return
        
        # 转换画布坐标为图像坐标
        image_x, image_y = self.canvas_to_image_coords(event.x, event.y)
        
        if image_x is None or image_y is None:
            return
        
        # 检查是否点击了现有的点
        clicked_point_idx = self.find_nearest_point(image_x, image_y)
        
        if clicked_point_idx is not None:
            # 点击了现有的点，用于连接
            if self.selected_point is None:
                self.selected_point = clicked_point_idx
                self.status_var.set(f"已选择点 {clicked_point_idx}，请选择要连接的另一个点")
                self.update_preview()
            else:
                # 创建连接
                if self.selected_point != clicked_point_idx:
                    self.manual_connections.append((self.selected_point, clicked_point_idx))
                    self.status_var.set(f"已连接点 {self.selected_point} 和点 {clicked_point_idx}")
                    self.update_preview()
                self.selected_point = None
        else:
            # 添加新的点
            self.manual_points.append((image_x, image_y))
            new_point_idx = len(self.manual_points) - 1
            self.status_var.set(f"已添加点 {new_point_idx} 在 ({image_x}, {image_y})")
            self.update_preview()
    
    def on_canvas_motion(self, event):
        """鼠标移动事件"""
        if not self.edit_mode or self.original_image is None:
            return
        
        # 显示当前鼠标位置对应的图像坐标
        image_x, image_y = self.canvas_to_image_coords(event.x, event.y)
        if image_x is not None and image_y is not None:
            self.edit_status_label.config(text=f"位置: ({image_x}, {image_y})")
    
    def canvas_to_image_coords(self, canvas_x, canvas_y):
        """将画布坐标转换为图像坐标"""
        if self.original_image is None:
            return None, None
        
        # 使用当前缩放与视窗位置进行换算
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        if canvas_width <= 1 or canvas_height <= 1:
            return None, None
        if self.zoom is None:
            # 尚未初始化缩放，按默认适配
            img_h, img_w = self.original_image.shape[:2]
            fit = min(canvas_width / img_w, canvas_height / img_h)
            scale = min(1.0, max(self.min_zoom, fit))
            image_x = int(canvas_x / scale)
            image_y = int(canvas_y / scale)
            return image_x, image_y
        
        # 视窗左上（由 update_preview 维护）
        left = getattr(self, 'view_left', 0)
        top = getattr(self, 'view_top', 0)
        image_x = int(left + canvas_x / self.zoom)
        image_y = int(top + canvas_y / self.zoom)
        # 限制在图像范围
        img_h, img_w = self.original_image.shape[:2]
        image_x = max(0, min(image_x, img_w - 1))
        image_y = max(0, min(image_y, img_h - 1))
        return image_x, image_y
    
    def find_nearest_point(self, x, y, threshold=15):
        """查找最近的点"""
        min_distance = float('inf')
        nearest_idx = None
        
        # 检查手动添加的点
        for i, (px, py) in enumerate(self.manual_points):
            distance = ((x - px) ** 2 + (y - py) ** 2) ** 0.5
            if distance < threshold and distance < min_distance:
                min_distance = distance
                nearest_idx = i
        
        return nearest_idx
    
    def save_skeleton_only(self):
        """保存仅骨架图"""
        if self.current_preview is None:
            messagebox.showwarning("警告", "没有可保存的图像")
            return
        
        # 直接保存当前预览图像（包含所有点和线）
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG文件", "*.png"), ("JPEG文件", "*.jpg")],
            initialfile="hand_skeleton_only.png"
        )
        
        if file_path:
            try:
                # 如果需要透明背景，重新生成
                if self.params['background_transparent']:
                    h, w, _ = self.original_image.shape
                    skeleton_img = np.zeros((h, w, 4), dtype=np.uint8)
                    
                    # 绘制自动检测的骨架
                    for landmarks in self.hands_landmarks:
                        for connection in self.hand_connections:
                            start_point = landmarks[connection[0]]
                            end_point = landmarks[connection[1]]
                            color = (*self.params['line_color'], 255)
                            cv2.line(skeleton_img, start_point, end_point, color, self.params['line_thickness'], lineType=cv2.LINE_AA)
                        
                        for i, point in enumerate(landmarks):
                            color = (*self.params['point_color'], 255)
                            cv2.circle(skeleton_img, point, self.params['point_radius'], color, -1)
                            cv2.circle(skeleton_img, point, self.params['point_radius'], color, 1, lineType=cv2.LINE_AA)
                            
                            if self.params['show_point_numbers']:
                                cv2.putText(skeleton_img, str(i), (point[0]+5, point[1]-5),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255, 255), 1)
                    
                    # 绘制手动添加的骨架
                    for connection in self.manual_connections:
                        if connection[0] < len(self.manual_points) and connection[1] < len(self.manual_points):
                            start_point = self.manual_points[connection[0]]
                            end_point = self.manual_points[connection[1]]
                            color = (*self.params['line_color'], 255)
                            cv2.line(skeleton_img, start_point, end_point, color, self.params['line_thickness'], lineType=cv2.LINE_AA)
                    
                    for i, point in enumerate(self.manual_points):
                        color = (*self.params['point_color'], 255)
                        cv2.circle(skeleton_img, point, self.params['point_radius'], color, -1)
                        cv2.circle(skeleton_img, point, self.params['point_radius'], color, 1, lineType=cv2.LINE_AA)
                        
                        if self.params['show_point_numbers']:
                            cv2.putText(skeleton_img, f"M{i}", (point[0]+5, point[1]-5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255, 255), 1)
                    
                    save_img = skeleton_img
                else:
                    save_img = self.current_preview
                
                # 处理中文路径
                is_success, encoded_img = cv2.imencode(os.path.splitext(file_path)[1], save_img)
                if is_success:
                    encoded_img.tofile(file_path)
                    messagebox.showinfo("成功", f"图片已保存到: {file_path}")
                else:
                    raise Exception("编码失败")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
    def save_overlay(self):
        """保存叠加图"""
        if self.current_preview is None or self.params['background_transparent']:
            messagebox.showwarning("警告", "请关闭透明背景选项来保存叠加图")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG文件", "*.jpg"), ("PNG文件", "*.png")],
            initialfile="hand_overlay.jpg"
        )
        
        if file_path:
            try:
                # 处理中文路径
                is_success, encoded_img = cv2.imencode(os.path.splitext(file_path)[1], self.current_preview)
                if is_success:
                    encoded_img.tofile(file_path)
                    messagebox.showinfo("成功", f"图片已保存到: {file_path}")
                else:
                    raise Exception("编码失败")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
    def save_both(self):
        """保存两种图片"""
        self.save_skeleton_only()
        if not self.params['background_transparent']:
            self.save_overlay()
        else:
            messagebox.showinfo("提示", "已保存骨架图。要保存叠加图，请关闭透明背景选项。")

def main():
    root = tk.Tk()
    app = HandSkeletonEasyGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()