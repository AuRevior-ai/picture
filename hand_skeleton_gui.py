#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
手部骨架图生成器 - GUI版本
提供图形化界面来实时调整颜色、粗细等参数，并预览效果
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk
import threading

class HandSkeletonGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("手部骨架图生成器")
        self.root.geometry("1200x800")
        
        # MediaPipe初始化
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,
            min_detection_confidence=0.2,  # 降低检测置信度
            min_tracking_confidence=0.2    # 降低跟踪置信度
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
        
        # 手动编辑相关
        self.manual_points = []  # 手动添加的点
        self.manual_connections = []  # 手动添加的连接
        self.edit_mode = False  # 是否处于编辑模式
        self.selected_point = None  # 当前选中的点用于连接
        self.image_scale = 1.0  # 图像缩放比例
        self.image_offset = (0, 0)  # 图像偏移
        
        # 个别颜色设置
        self.auto_point_colors = {}  # 自动检测点的个别颜色 {point_index: color}
        self.manual_point_colors = {}  # 手动点的个别颜色 {point_index: color}
        self.auto_line_colors = {}  # 自动连线的个别颜色 {(start, end): color}
        self.manual_line_colors = {}  # 手动连线的个别颜色 {(start, end): color}
        
        # 默认参数
        self.params = {
            'auto_line_color': (0, 255, 0),      # 自动检测线条颜色 - 绿色
            'auto_point_color': (255, 0, 0),     # 自动检测点颜色 - 蓝色
            'manual_line_color': (0, 255, 255),  # 手动添加线条颜色 - 黄色
            'manual_point_color': (255, 165, 0), # 手动添加点颜色 - 橙色
            'line_thickness': 2,
            'point_radius': 4,
            'show_point_numbers': True,
            'background_transparent': False
        }
        
        self.setup_ui()
        
        # 默认加载图片
        default_image = "new.jpg"
        if os.path.exists(default_image):
            self.load_image(default_image)
    
    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", width=300)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)
        
        # 图片加载
        ttk.Button(control_frame, text="加载图片", command=self.browse_image).pack(pady=5, fill=tk.X)
        
        # 分隔线
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # 粗细设置
        thickness_frame = ttk.LabelFrame(control_frame, text="粗细设置")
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
        
        # 个别颜色设置
        color_mgr_frame = ttk.LabelFrame(control_frame, text="个别颜色设置")
        color_mgr_frame.pack(fill=tk.X, pady=5)
        
        # 使用说明
        instruction_label = ttk.Label(color_mgr_frame, text="说明：自动点用数字(如0,1,2)，手动点用M+数字(如M0,M1)", 
                                     font=("Arial", 8), foreground="gray")
        instruction_label.pack(pady=2)
        
        # 点颜色设置
        point_color_frame = ttk.Frame(color_mgr_frame)
        point_color_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(point_color_frame, text="点编号:").pack(side=tk.LEFT)
        self.point_index_var = tk.StringVar()
        point_index_entry = ttk.Entry(point_color_frame, textvariable=self.point_index_var, width=8)
        point_index_entry.pack(side=tk.LEFT, padx=2)
        
        ttk.Button(point_color_frame, text="设置点颜色", command=self.set_point_color).pack(side=tk.LEFT, padx=2)
        ttk.Button(point_color_frame, text="重置点颜色", command=self.reset_point_color).pack(side=tk.LEFT, padx=2)
        
        # 线颜色设置
        line_color_frame = ttk.Frame(color_mgr_frame)
        line_color_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(line_color_frame, text="线(点1-点2):").pack(side=tk.LEFT)
        self.line_start_var = tk.StringVar()
        line_start_entry = ttk.Entry(line_color_frame, textvariable=self.line_start_var, width=4)
        line_start_entry.pack(side=tk.LEFT, padx=1)
        
        ttk.Label(line_color_frame, text="-").pack(side=tk.LEFT)
        self.line_end_var = tk.StringVar()
        line_end_entry = ttk.Entry(line_color_frame, textvariable=self.line_end_var, width=4)
        line_end_entry.pack(side=tk.LEFT, padx=1)
        
        ttk.Button(line_color_frame, text="设置线颜色", command=self.set_line_color).pack(side=tk.LEFT, padx=2)
        ttk.Button(line_color_frame, text="重置线颜色", command=self.reset_line_color).pack(side=tk.LEFT, padx=2)
        
        # 重置所有个别设置
        ttk.Button(color_mgr_frame, text="重置所有个别设置", command=self.reset_all_individual_colors).pack(fill=tk.X, pady=2)
        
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
        point_counter = 0  # 全局点计数器
        for hand_idx, landmarks in enumerate(self.hands_landmarks):
            # 绘制连接线
            for connection in self.hand_connections:
                start_idx = point_counter + connection[0]
                end_idx = point_counter + connection[1]
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                
                # 检查是否有个别线颜色设置
                line_key = (start_idx, end_idx, "auto", "auto")
                line_color = self.params['auto_line_color']  # 默认自动线颜色
                
                # 查找匹配的线颜色
                for key, color in self.auto_line_colors.items():
                    if self.lines_match(key, line_key):
                        line_color = color
                        break
                
                if self.params['background_transparent']:
                    color = (*line_color, 255)
                else:
                    color = line_color
                cv2.line(preview_img, start_point, end_point, color, self.params['line_thickness'])
            
            # 绘制关键点
            for i, point in enumerate(landmarks):
                global_point_idx = point_counter + i
                
                # 检查是否有个别点颜色设置
                point_color = self.auto_point_colors.get(global_point_idx, self.params['auto_point_color'])
                
                if self.params['background_transparent']:
                    color = (*point_color, 255)
                else:
                    color = point_color
                cv2.circle(preview_img, point, self.params['point_radius'], color, -1)
                
                # 显示点编号
                if self.params['show_point_numbers']:
                    text_color = (255, 255, 255) if not self.params['background_transparent'] else (255, 255, 255, 255)
                    cv2.putText(preview_img, str(global_point_idx), (point[0]+5, point[1]-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, text_color, 1)
            
            point_counter += len(landmarks)
        
        # 绘制手动添加的连接线
        for connection in self.manual_connections:
            if connection[0] < len(self.manual_points) and connection[1] < len(self.manual_points):
                start_point = self.manual_points[connection[0]]
                end_point = self.manual_points[connection[1]]
                
                # 检查是否有个别线颜色设置
                line_key = (connection[0], connection[1], "manual", "manual")
                line_color = self.params['manual_line_color']  # 默认手动线颜色
                
                # 查找匹配的线颜色
                for key, color in self.manual_line_colors.items():
                    if self.lines_match(key, line_key):
                        line_color = color
                        break
                
                if self.params['background_transparent']:
                    color = (*line_color, 255)
                else:
                    color = line_color
                cv2.line(preview_img, start_point, end_point, color, self.params['line_thickness'])
        
        # 绘制手动添加的关键点
        for i, point in enumerate(self.manual_points):
            # 检查是否有个别点颜色设置
            point_color = self.manual_point_colors.get(i, self.params['manual_point_color'])
            
            # 如果是选中的点，使用高亮颜色
            if self.selected_point == i:
                if self.params['background_transparent']:
                    color = (255, 255, 0, 255)  # 黄色高亮
                else:
                    color = (0, 255, 255)  # 黄色高亮
            else:
                if self.params['background_transparent']:
                    color = (*point_color, 255)
                else:
                    color = point_color
            
            cv2.circle(preview_img, point, self.params['point_radius'], color, -1)
            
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
        
        # 转换为PIL图像并显示
        if len(preview_img.shape) == 3 and preview_img.shape[2] == 4:
            # RGBA图像
            img_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGRA2RGBA)
        else:
            # BGR图像
            img_rgb = cv2.cvtColor(preview_img, cv2.COLOR_BGR2RGB)
        
        pil_img = Image.fromarray(img_rgb)
        
        # 缩放图像以适应显示区域
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            img_width, img_height = pil_img.size
            scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
            
            new_width = int(img_width * scale)
            new_height = int(img_height * scale)
            
            pil_img = pil_img.resize((new_width, new_height), Image.Resampling.LANCZOS)
        
        self.photo = ImageTk.PhotoImage(pil_img)
        
        # 清除画布并显示图像
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo)
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))
    
    def save_skeleton_only(self):
        """保存仅骨架图"""
        if self.current_preview is None:
            messagebox.showwarning("警告", "没有可保存的图像")
            return
        
        # 如果当前是透明背景模式，直接保存当前预览
        if self.params['background_transparent']:
            self.save_image(self.current_preview, "skeleton_only", ".png")
            return
        
        # 如果不是透明背景，创建透明背景版本
        h, w, _ = self.original_image.shape
        skeleton_img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # 绘制自动检测的手部骨架
        for landmarks in self.hands_landmarks:
            # 绘制连接线
            for connection in self.hand_connections:
                start_point = landmarks[connection[0]]
                end_point = landmarks[connection[1]]
                color = (*self.params['auto_line_color'], 255)
                cv2.line(skeleton_img, start_point, end_point, color, self.params['line_thickness'])
            
            # 绘制关键点
            for i, point in enumerate(landmarks):
                color = (*self.params['auto_point_color'], 255)
                cv2.circle(skeleton_img, point, self.params['point_radius'], color, -1)
                
                if self.params['show_point_numbers']:
                    cv2.putText(skeleton_img, str(i), (point[0]+5, point[1]-5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255, 255), 1)
        
        # 绘制手动添加的连接线
        for connection in self.manual_connections:
            if connection[0] < len(self.manual_points) and connection[1] < len(self.manual_points):
                start_point = self.manual_points[connection[0]]
                end_point = self.manual_points[connection[1]]
                color = (*self.params['manual_line_color'], 255)
                cv2.line(skeleton_img, start_point, end_point, color, self.params['line_thickness'])
        
        # 绘制手动添加的关键点
        for i, point in enumerate(self.manual_points):
            color = (*self.params['manual_point_color'], 255)
            cv2.circle(skeleton_img, point, self.params['point_radius'], color, -1)
            
            # 显示手动点编号
            if self.params['show_point_numbers']:
                cv2.putText(skeleton_img, f"M{i}", (point[0]+5, point[1]-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255, 255), 1)
        
        self.save_image(skeleton_img, "skeleton_only", ".png")
    
    def save_overlay(self):
        """保存叠加图"""
        if self.current_preview is None or self.params['background_transparent']:
            messagebox.showwarning("警告", "请关闭透明背景选项来保存叠加图")
            return
        
        self.save_image(self.current_preview, "overlay", ".jpg")
    
    def save_both(self):
        """保存两种图片"""
        self.save_skeleton_only()
        if not self.params['background_transparent']:
            self.save_overlay()
        else:
            messagebox.showinfo("提示", "已保存骨架图。要保存叠加图，请关闭透明背景选项。")
    
    def save_image(self, image, suffix, extension):
        """保存图像"""
        file_path = filedialog.asksaveasfilename(
            defaultextension=extension,
            filetypes=[("PNG文件", "*.png"), ("JPEG文件", "*.jpg")],
            initialfile=f"hand_{suffix}{extension}"
        )
        
        if file_path:
            try:
                # 处理中文路径
                is_success, encoded_img = cv2.imencode(extension, image)
                if is_success:
                    encoded_img.tofile(file_path)
                    messagebox.showinfo("成功", f"图片已保存到: {file_path}")
                else:
                    raise Exception("编码失败")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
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
        
        # 获取画布的实际可见区域，考虑滚动条
        canvas_x += self.canvas.canvasx(0)
        canvas_y += self.canvas.canvasy(0)
        
        # 获取当前显示的图像信息
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()
        
        if canvas_width <= 1 or canvas_height <= 1:
            return None, None
        
        img_height, img_width = self.original_image.shape[:2]
        
        # 计算缩放比例（与update_preview中的计算保持一致）
        scale = min(canvas_width / img_width, canvas_height / img_height, 1.0)
        
        # 计算显示图像的实际尺寸
        display_width = int(img_width * scale)
        display_height = int(img_height * scale)
        
        # 图像在画布上的起始位置（左上角对齐，不居中）
        offset_x = 0
        offset_y = 0
        
        # 转换坐标
        if (canvas_x >= offset_x and canvas_x < offset_x + display_width and 
            canvas_y >= offset_y and canvas_y < offset_y + display_height):
            
            image_x = int((canvas_x - offset_x) / scale)
            image_y = int((canvas_y - offset_y) / scale)
            
            # 确保坐标在图像范围内
            image_x = max(0, min(image_x, img_width - 1))
            image_y = max(0, min(image_y, img_height - 1))
            
            return image_x, image_y
        
        return None, None
    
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
    
    def set_point_color(self):
        """设置指定点的颜色"""
        try:
            point_input = self.point_index_var.get().strip()
            if not point_input:
                messagebox.showwarning("警告", "请输入点编号")
                return
            
            # 解析点编号（支持如"M1"或"1"的格式）
            if point_input.startswith('M') or point_input.startswith('m'):
                # 手动点
                point_idx = int(point_input[1:])
                if point_idx < 0 or point_idx >= len(self.manual_points):
                    messagebox.showerror("错误", f"手动点 M{point_idx} 不存在")
                    return
                point_type = "manual"
            else:
                # 自动检测点
                point_idx = int(point_input)
                # 检查是否存在该自动点
                total_auto_points = sum(len(landmarks) for landmarks in self.hands_landmarks)
                if point_idx < 0 or point_idx >= total_auto_points:
                    messagebox.showerror("错误", f"自动检测点 {point_idx} 不存在")
                    return
                point_type = "auto"
            
            # 选择颜色
            if point_type == "manual":
                current_color = self.params['manual_point_color']
                if point_idx in self.manual_point_colors:
                    current_color = self.manual_point_colors[point_idx]
            else:
                current_color = self.params['auto_point_color']
                if point_idx in self.auto_point_colors:
                    current_color = self.auto_point_colors[point_idx]
            
            hex_color = self.rgb_to_hex(current_color)
            color = colorchooser.askcolor(initialcolor=hex_color)
            
            if color[1]:  # 如果用户选择了颜色
                new_rgb = self.hex_to_rgb(color[1])
                if point_type == "manual":
                    self.manual_point_colors[point_idx] = new_rgb
                    self.status_var.set(f"已设置手动点 M{point_idx} 的颜色")
                else:
                    self.auto_point_colors[point_idx] = new_rgb
                    self.status_var.set(f"已设置自动点 {point_idx} 的颜色")
                self.update_preview()
                
        except ValueError:
            messagebox.showerror("错误", "请输入有效的点编号")
    
    def reset_point_color(self):
        """重置指定点的颜色"""
        try:
            point_input = self.point_index_var.get().strip()
            if not point_input:
                messagebox.showwarning("警告", "请输入点编号")
                return
            
            if point_input.startswith('M') or point_input.startswith('m'):
                point_idx = int(point_input[1:])
                if point_idx in self.manual_point_colors:
                    del self.manual_point_colors[point_idx]
                    self.status_var.set(f"已重置手动点 M{point_idx} 的颜色")
                    self.update_preview()
            else:
                point_idx = int(point_input)
                if point_idx in self.auto_point_colors:
                    del self.auto_point_colors[point_idx]
                    self.status_var.set(f"已重置自动点 {point_idx} 的颜色")
                    self.update_preview()
                    
        except ValueError:
            messagebox.showerror("错误", "请输入有效的点编号")
    
    def set_line_color(self):
        """设置指定线的颜色"""
        try:
            start_input = self.line_start_var.get().strip()
            end_input = self.line_end_var.get().strip()
            
            if not start_input or not end_input:
                messagebox.showwarning("警告", "请输入起始点和结束点编号")
                return
            
            # 解析点编号
            start_idx, start_type = self.parse_point_input(start_input)
            end_idx, end_type = self.parse_point_input(end_input)
            
            if start_idx is None or end_idx is None:
                return
            
            # 选择颜色
            # 根据线的类型确定默认颜色
            if start_type == "auto" and end_type == "auto":
                current_color = self.params['auto_line_color']
            else:
                current_color = self.params['manual_line_color']
            
            line_key = (start_idx, end_idx, start_type, end_type)
            
            # 检查是否已有自定义颜色
            for key, color in {**self.auto_line_colors, **self.manual_line_colors}.items():
                if self.lines_match(key, line_key):
                    current_color = color
                    break
            
            hex_color = self.rgb_to_hex(current_color)
            color = colorchooser.askcolor(initialcolor=hex_color)
            
            if color[1]:  # 如果用户选择了颜色
                new_rgb = self.hex_to_rgb(color[1])
                
                # 确定保存到哪个字典
                if start_type == "manual" and end_type == "manual":
                    self.manual_line_colors[line_key] = new_rgb
                else:
                    self.auto_line_colors[line_key] = new_rgb
                
                self.status_var.set(f"已设置线 {start_input}-{end_input} 的颜色")
                self.update_preview()
                
        except ValueError:
            messagebox.showerror("错误", "请输入有效的点编号")
    
    def reset_line_color(self):
        """重置指定线的颜色"""
        try:
            start_input = self.line_start_var.get().strip()
            end_input = self.line_end_var.get().strip()
            
            if not start_input or not end_input:
                messagebox.showwarning("警告", "请输入起始点和结束点编号")
                return
            
            start_idx, start_type = self.parse_point_input(start_input)
            end_idx, end_type = self.parse_point_input(end_input)
            
            if start_idx is None or end_idx is None:
                return
            
            line_key = (start_idx, end_idx, start_type, end_type)
            
            # 从相应字典中删除
            removed = False
            for key in list(self.auto_line_colors.keys()):
                if self.lines_match(key, line_key):
                    del self.auto_line_colors[key]
                    removed = True
                    break
            
            for key in list(self.manual_line_colors.keys()):
                if self.lines_match(key, line_key):
                    del self.manual_line_colors[key]
                    removed = True
                    break
            
            if removed:
                self.status_var.set(f"已重置线 {start_input}-{end_input} 的颜色")
                self.update_preview()
            else:
                self.status_var.set(f"线 {start_input}-{end_input} 未找到自定义颜色")
                
        except ValueError:
            messagebox.showerror("错误", "请输入有效的点编号")
    
    def reset_all_individual_colors(self):
        """重置所有个别颜色设置"""
        self.auto_point_colors.clear()
        self.manual_point_colors.clear()
        self.auto_line_colors.clear()
        self.manual_line_colors.clear()
        self.update_preview()
        self.status_var.set("已重置所有个别颜色设置")
    
    def parse_point_input(self, point_input):
        """解析点输入，返回(索引, 类型)"""
        if point_input.startswith('M') or point_input.startswith('m'):
            try:
                point_idx = int(point_input[1:])
                if point_idx < 0 or point_idx >= len(self.manual_points):
                    messagebox.showerror("错误", f"手动点 M{point_idx} 不存在")
                    return None, None
                return point_idx, "manual"
            except ValueError:
                messagebox.showerror("错误", f"无效的手动点编号: {point_input}")
                return None, None
        else:
            try:
                point_idx = int(point_input)
                total_auto_points = sum(len(landmarks) for landmarks in self.hands_landmarks)
                if point_idx < 0 or point_idx >= total_auto_points:
                    messagebox.showerror("错误", f"自动检测点 {point_idx} 不存在")
                    return None, None
                return point_idx, "auto"
            except ValueError:
                messagebox.showerror("错误", f"无效的点编号: {point_input}")
                return None, None
    
    def lines_match(self, key1, key2):
        """检查两条线是否匹配（考虑方向）"""
        start1, end1, type1_start, type1_end = key1
        start2, end2, type2_start, type2_end = key2
        
        return ((start1 == start2 and end1 == end2 and type1_start == type2_start and type1_end == type2_end) or
                (start1 == end2 and end1 == start2 and type1_start == type2_end and type1_end == type2_start))

def main():
    root = tk.Tk()
    app = HandSkeletonGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()