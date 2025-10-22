#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
目标检测框绘制工具 - GUI版本
根据CSV标注数据在图片上绘制检测框，支持图形化界面调整样式
"""

import cv2
import numpy as np
import pandas as pd
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser
from PIL import Image, ImageTk
import threading

class BboxDrawerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("目标检测框绘制工具")
        self.root.geometry("1400x900")
        
        # 当前图像和标注数据
        self.original_image = None
        self.csv_data = None
        self.current_preview = None
        self.current_image_name = None
        
        # 默认参数
        self.params = {
            'bbox_color': (0, 255, 0),      # 绿色
            'bbox_thickness': 2,
            'text_color': (255, 255, 255),  # 白色
            'text_size': 0.6,
            'text_thickness': 2,
            'show_labels': True,
            'show_confidence': False,
            'background_alpha': 0.3
        }
        
        # 类别颜色映射
        self.class_colors = {}
        self.use_class_colors = False
        
        self.setup_ui()
        
        # 尝试自动加载CSV和图片
        self.auto_load_data()
    
    def setup_ui(self):
        """设置用户界面"""
        # 主框架
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 左侧控制面板
        control_frame = ttk.LabelFrame(main_frame, text="控制面板", width=350)
        control_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        control_frame.pack_propagate(False)
        
        # 数据加载区域
        data_frame = ttk.LabelFrame(control_frame, text="数据加载")
        data_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(data_frame, text="加载CSV文件", command=self.load_csv).pack(pady=2, fill=tk.X)
        ttk.Button(data_frame, text="加载图片", command=self.load_image).pack(pady=2, fill=tk.X)
        
        # 图片选择
        image_select_frame = ttk.LabelFrame(control_frame, text="图片选择")
        image_select_frame.pack(fill=tk.X, pady=5)
        
        self.image_var = tk.StringVar()
        self.image_combo = ttk.Combobox(image_select_frame, textvariable=self.image_var, 
                                       state="readonly", width=30)
        self.image_combo.pack(fill=tk.X, pady=2)
        self.image_combo.bind('<<ComboboxSelected>>', self.on_image_selected)
        
        # 分隔线
        ttk.Separator(control_frame, orient='horizontal').pack(fill=tk.X, pady=10)
        
        # 边框样式设置
        bbox_frame = ttk.LabelFrame(control_frame, text="边框样式")
        bbox_frame.pack(fill=tk.X, pady=5)
        
        # 边框颜色
        bbox_color_frame = ttk.Frame(bbox_frame)
        bbox_color_frame.pack(fill=tk.X, pady=2)
        ttk.Label(bbox_color_frame, text="边框颜色:").pack(side=tk.LEFT)
        self.bbox_color_btn = tk.Button(bbox_color_frame, width=3, height=1,
                                       bg=self.rgb_to_hex(self.params['bbox_color']),
                                       command=lambda: self.choose_color('bbox_color'))
        self.bbox_color_btn.pack(side=tk.RIGHT)
        
        # 边框粗细
        ttk.Label(bbox_frame, text="边框粗细:").pack(anchor=tk.W)
        self.bbox_thickness_var = tk.IntVar(value=self.params['bbox_thickness'])
        bbox_thickness_scale = ttk.Scale(bbox_frame, from_=1, to=10,
                                        variable=self.bbox_thickness_var,
                                        orient=tk.HORIZONTAL,
                                        command=self.on_thickness_change)
        bbox_thickness_scale.pack(fill=tk.X)
        self.bbox_thickness_label = ttk.Label(bbox_frame, text=f"当前: {self.params['bbox_thickness']}")
        self.bbox_thickness_label.pack()
        
        # 文字样式设置
        text_frame = ttk.LabelFrame(control_frame, text="文字样式")
        text_frame.pack(fill=tk.X, pady=5)
        
        # 文字颜色
        text_color_frame = ttk.Frame(text_frame)
        text_color_frame.pack(fill=tk.X, pady=2)
        ttk.Label(text_color_frame, text="文字颜色:").pack(side=tk.LEFT)
        self.text_color_btn = tk.Button(text_color_frame, width=3, height=1,
                                       bg=self.rgb_to_hex(self.params['text_color']),
                                       command=lambda: self.choose_color('text_color'))
        self.text_color_btn.pack(side=tk.RIGHT)
        
        # 文字大小
        ttk.Label(text_frame, text="文字大小:").pack(anchor=tk.W)
        self.text_size_var = tk.DoubleVar(value=self.params['text_size'])
        text_size_scale = ttk.Scale(text_frame, from_=0.3, to=2.0,
                                   variable=self.text_size_var,
                                   orient=tk.HORIZONTAL,
                                   command=self.on_text_size_change)
        text_size_scale.pack(fill=tk.X)
        self.text_size_label = ttk.Label(text_frame, text=f"当前: {self.params['text_size']:.1f}")
        self.text_size_label.pack()
        
        # 显示选项
        options_frame = ttk.LabelFrame(control_frame, text="显示选项")
        options_frame.pack(fill=tk.X, pady=5)
        
        self.show_labels_var = tk.BooleanVar(value=self.params['show_labels'])
        ttk.Checkbutton(options_frame, text="显示标签文字",
                       variable=self.show_labels_var,
                       command=self.on_option_change).pack(anchor=tk.W)
        
        self.use_class_colors_var = tk.BooleanVar(value=self.use_class_colors)
        ttk.Checkbutton(options_frame, text="不同类别不同颜色",
                       variable=self.use_class_colors_var,
                       command=self.on_class_color_change).pack(anchor=tk.W)
        
        # 类别颜色设置
        self.class_color_frame = ttk.LabelFrame(control_frame, text="类别颜色设置")
        self.class_color_frame.pack(fill=tk.X, pady=5)
        self.class_color_widgets = {}
        
        # 预设方案
        preset_frame = ttk.LabelFrame(control_frame, text="预设方案")
        preset_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(preset_frame, text="经典绿框", command=self.preset_green).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="红色警告", command=self.preset_red).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="蓝色专业", command=self.preset_blue).pack(fill=tk.X, pady=1)
        ttk.Button(preset_frame, text="黄色醒目", command=self.preset_yellow).pack(fill=tk.X, pady=1)
        
        # 统计信息
        stats_frame = ttk.LabelFrame(control_frame, text="统计信息")
        stats_frame.pack(fill=tk.X, pady=5)
        
        self.stats_text = tk.Text(stats_frame, height=6, width=30, font=("微软雅黑", 8))
        self.stats_text.pack(fill=tk.BOTH, expand=True)
        
        # 保存按钮
        save_frame = ttk.LabelFrame(control_frame, text="保存选项")
        save_frame.pack(fill=tk.X, pady=5)
        
        self.save_btn = ttk.Button(save_frame, text="保存带框图片", command=self.save_current, state=tk.DISABLED)
        self.save_btn.pack(fill=tk.X, pady=2)
        ttk.Button(save_frame, text="批量保存所有", command=self.save_all).pack(fill=tk.X, pady=1)
        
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
        
        # 状态栏
        self.status_var = tk.StringVar(value="请加载CSV文件和图片")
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
    
    def auto_load_data(self):
        """自动加载数据"""
        # 查找CSV文件
        csv_files = [f for f in os.listdir('.') if f.endswith('.csv')]
        print(f"找到CSV文件: {csv_files}")
        if csv_files:
            # 优先加载包含labels的CSV文件
            target_csv = None
            for csv_file in csv_files:
                if 'labels' in csv_file:
                    target_csv = csv_file
                    break
            if target_csv is None:
                target_csv = csv_files[0]
            
            print(f"尝试加载CSV: {target_csv}")
            self.load_csv(target_csv)
    
    def load_csv(self, file_path=None):
        """加载CSV文件"""
        if file_path is None:
            file_path = filedialog.askopenfilename(
                title="选择CSV文件",
                filetypes=[("CSV文件", "*.csv")]
            )
        
        if file_path:
            try:
                print(f"正在加载CSV文件: {file_path}")
                self.csv_data = pd.read_csv(file_path)
                print(f"CSV数据预览:\n{self.csv_data.head()}")
                
                self.status_var.set(f"已加载CSV: {os.path.basename(file_path)}")
                
                # 更新图片列表
                image_names = self.csv_data['image_name'].unique().tolist()
                print(f"图片列表: {image_names}")
                self.image_combo['values'] = image_names
                
                if image_names:
                    self.image_combo.set(image_names[0])
                    self.on_image_selected()
                
                # 更新类别颜色设置
                self.update_class_colors()
                self.update_stats()
                
            except Exception as e:
                print(f"加载CSV错误: {e}")
                messagebox.showerror("错误", f"加载CSV失败: {str(e)}")
    
    def load_image(self, file_path=None):
        """加载图片"""
        if file_path is None:
            file_path = filedialog.askopenfilename(
                title="选择图片",
                filetypes=[("图片文件", "*.jpg *.jpeg *.png *.bmp *.gif")]
            )
        
        if file_path:
            try:
                # 使用cv2.imdecode处理中文路径
                img_array = np.fromfile(file_path, dtype=np.uint8)
                self.original_image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                
                if self.original_image is None:
                    raise Exception("无法读取图片")
                
                self.current_image_name = os.path.basename(file_path)
                self.status_var.set(f"已加载图片: {self.current_image_name}")
                # 启用保存按钮
                self.save_btn.config(state=tk.NORMAL)
                self.update_preview()
                
            except Exception as e:
                messagebox.showerror("错误", f"加载图片失败: {str(e)}")
    
    def on_image_selected(self, event=None):
        """图片选择改变时"""
        selected_image = self.image_var.get()
        print(f"选择的图片: {selected_image}")
        
        if selected_image:
            # 尝试在当前目录找到图片
            if os.path.exists(selected_image):
                print(f"找到图片文件: {selected_image}")
                self.load_image(selected_image)
                # 启用保存按钮
                self.save_btn.config(state=tk.NORMAL)
            else:
                print(f"图片文件不存在: {selected_image}")
                # 如果找不到，只更新当前图片名，但不显示错误
                self.current_image_name = selected_image
                self.original_image = None
                
                # 创建一个示例图片供测试
                self.create_placeholder_image()
                self.status_var.set(f"图片 {selected_image} 不存在，显示占位图")
                # 仍然启用保存按钮（可以保存占位图）
                self.save_btn.config(state=tk.NORMAL)
            
            self.update_preview()
    
    def create_placeholder_image(self):
        """创建占位图像用于测试"""
        if self.csv_data is not None and self.current_image_name:
            # 从CSV获取图片尺寸
            image_data = self.csv_data[self.csv_data['image_name'] == self.current_image_name]
            if not image_data.empty:
                width = int(image_data.iloc[0]['image_width'])
                height = int(image_data.iloc[0]['image_height'])
                
                # 创建一个灰色占位图
                self.original_image = np.full((height, width, 3), 128, dtype=np.uint8)
                print(f"创建占位图: {width}x{height}")
            else:
                # 默认尺寸
                self.original_image = np.full((600, 800, 3), 128, dtype=np.uint8)
    
    def update_class_colors(self):
        """更新类别颜色设置"""
        if self.csv_data is None:
            return
        
        # 清除旧的颜色设置
        for widget in self.class_color_widgets.values():
            widget.destroy()
        self.class_color_widgets.clear()
        
        # 获取所有类别
        classes = self.csv_data['label_name'].unique().tolist()
        
        # 生成不同颜色
        colors = [
            (0, 255, 0),    # 绿色
            (255, 0, 0),    # 蓝色
            (0, 0, 255),    # 红色
            (255, 255, 0),  # 青色
            (255, 0, 255),  # 洋红
            (0, 255, 255),  # 黄色
            (128, 128, 128), # 灰色
            (255, 165, 0),  # 橙色
        ]
        
        for i, class_name in enumerate(classes):
            color = colors[i % len(colors)]
            self.class_colors[class_name] = color
            
            # 创建颜色选择控件
            frame = ttk.Frame(self.class_color_frame)
            frame.pack(fill=tk.X, pady=1)
            
            label = ttk.Label(frame, text=f"{class_name}:", width=12)
            label.pack(side=tk.LEFT)
            
            color_btn = tk.Button(frame, width=3, height=1,
                                 bg=self.rgb_to_hex(color),
                                 command=lambda c=class_name: self.choose_class_color(c))
            color_btn.pack(side=tk.RIGHT)
            
            self.class_color_widgets[class_name] = frame
    
    def choose_color(self, color_type):
        """选择颜色"""
        current_color = self.params[color_type]
        hex_color = self.rgb_to_hex(current_color)
        
        color = colorchooser.askcolor(initialcolor=hex_color)
        if color[1]:
            new_rgb = self.hex_to_rgb(color[1])
            self.params[color_type] = new_rgb
            
            # 更新按钮颜色
            if color_type == 'bbox_color':
                self.bbox_color_btn.config(bg=color[1])
            else:
                self.text_color_btn.config(bg=color[1])
            
            self.update_preview()
    
    def choose_class_color(self, class_name):
        """选择类别颜色"""
        current_color = self.class_colors[class_name]
        hex_color = self.rgb_to_hex(current_color)
        
        color = colorchooser.askcolor(initialcolor=hex_color)
        if color[1]:
            new_rgb = self.hex_to_rgb(color[1])
            self.class_colors[class_name] = new_rgb
            
            # 更新按钮颜色
            for widget in self.class_color_widgets[class_name].winfo_children():
                if isinstance(widget, tk.Button):
                    widget.config(bg=color[1])
            
            self.update_preview()
    
    def on_thickness_change(self, value):
        """边框粗细改变"""
        self.params['bbox_thickness'] = int(float(value))
        self.bbox_thickness_label.config(text=f"当前: {self.params['bbox_thickness']}")
        self.update_preview()
    
    def on_text_size_change(self, value):
        """文字大小改变"""
        self.params['text_size'] = float(value)
        self.text_size_label.config(text=f"当前: {self.params['text_size']:.1f}")
        self.update_preview()
    
    def on_option_change(self):
        """显示选项改变"""
        self.params['show_labels'] = self.show_labels_var.get()
        self.update_preview()
    
    def on_class_color_change(self):
        """类别颜色选项改变"""
        self.use_class_colors = self.use_class_colors_var.get()
        self.update_preview()
    
    def preset_green(self):
        """绿色预设"""
        self.params.update({
            'bbox_color': (0, 255, 0),
            'text_color': (255, 255, 255),
            'bbox_thickness': 2,
            'text_size': 0.6
        })
        self.apply_preset()
    
    def preset_red(self):
        """红色预设"""
        self.params.update({
            'bbox_color': (0, 0, 255),
            'text_color': (255, 255, 255),
            'bbox_thickness': 3,
            'text_size': 0.7
        })
        self.apply_preset()
    
    def preset_blue(self):
        """蓝色预设"""
        self.params.update({
            'bbox_color': (255, 0, 0),
            'text_color': (255, 255, 255),
            'bbox_thickness': 2,
            'text_size': 0.6
        })
        self.apply_preset()
    
    def preset_yellow(self):
        """黄色预设"""
        self.params.update({
            'bbox_color': (0, 255, 255),
            'text_color': (0, 0, 0),
            'bbox_thickness': 2,
            'text_size': 0.6
        })
        self.apply_preset()
    
    def apply_preset(self):
        """应用预设"""
        self.bbox_thickness_var.set(self.params['bbox_thickness'])
        self.text_size_var.set(self.params['text_size'])
        self.bbox_color_btn.config(bg=self.rgb_to_hex(self.params['bbox_color']))
        self.text_color_btn.config(bg=self.rgb_to_hex(self.params['text_color']))
        self.bbox_thickness_label.config(text=f"当前: {self.params['bbox_thickness']}")
        self.text_size_label.config(text=f"当前: {self.params['text_size']:.1f}")
        self.update_preview()
    
    def create_preview_image(self):
        """创建预览图像 - 总是显示原图+标注框"""
        if self.original_image is None:
            return None
        
        # 从原图开始
        preview_img = self.original_image.copy()
        
        # 如果有CSV数据和当前图片名，绘制标注框
        if self.csv_data is not None and self.current_image_name is not None:
            current_data = self.csv_data[self.csv_data['image_name'] == self.current_image_name]
            
            # 绘制每个边界框
            for _, row in current_data.iterrows():
                x, y, w, h = int(row['bbox_x']), int(row['bbox_y']), int(row['bbox_width']), int(row['bbox_height'])
                label = row['label_name']
                
                # 选择颜色
                if self.use_class_colors and label in self.class_colors:
                    bbox_color = self.class_colors[label]
                else:
                    bbox_color = self.params['bbox_color']
                
                # 绘制边界框
                cv2.rectangle(preview_img, (x, y), (x + w, y + h), bbox_color, self.params['bbox_thickness'])
                
                # 绘制标签文字
                if self.params['show_labels']:
                    # 计算文字位置和大小
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = self.params['text_size']
                    text_thickness = self.params['text_thickness']
                    
                    # 获取文字尺寸
                    (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
                    
                    # 绘制文字背景
                    cv2.rectangle(preview_img, (x, y - text_height - 10), 
                                (x + text_width, y), bbox_color, -1)
                    
                    # 绘制文字
                    cv2.putText(preview_img, label, (x, y - 5), font, font_scale, 
                               self.params['text_color'], text_thickness)
        
        return preview_img
    
    def update_preview(self):
        """更新预览"""
        preview_img = self.create_preview_image()
        if preview_img is None:
            self.canvas.delete("all")
            return
        
        self.current_preview = preview_img
        
        # 转换为PIL图像并显示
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
    
    def update_stats(self):
        """更新统计信息"""
        if self.csv_data is None:
            return
        
        stats_text = ""
        
        # 总体统计
        total_boxes = len(self.csv_data)
        total_images = self.csv_data['image_name'].nunique()
        stats_text += f"总边界框数: {total_boxes}\n"
        stats_text += f"总图片数: {total_images}\n\n"
        
        # 类别统计
        class_counts = self.csv_data['label_name'].value_counts()
        stats_text += "类别统计:\n"
        for class_name, count in class_counts.items():
            stats_text += f"  {class_name}: {count}\n"
        
        # 当前图片统计
        if self.current_image_name:
            current_data = self.csv_data[self.csv_data['image_name'] == self.current_image_name]
            stats_text += f"\n当前图片 '{self.current_image_name}':\n"
            stats_text += f"  边界框数: {len(current_data)}\n"
            
            if not current_data.empty:
                current_class_counts = current_data['label_name'].value_counts()
                for class_name, count in current_class_counts.items():
                    stats_text += f"  {class_name}: {count}\n"
        
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, stats_text)
    
    def save_current(self):
        """保存当前图片"""
        if self.current_preview is None:
            messagebox.showwarning("警告", "没有可保存的图像")
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".jpg",
            filetypes=[("JPEG文件", "*.jpg"), ("PNG文件", "*.png")],
            initialfile=f"{os.path.splitext(self.current_image_name)[0]}_annotated.jpg"
        )
        
        if file_path:
            try:
                is_success, encoded_img = cv2.imencode(os.path.splitext(file_path)[1], self.current_preview)
                if is_success:
                    encoded_img.tofile(file_path)
                    messagebox.showinfo("成功", f"图片已保存到: {file_path}")
                else:
                    raise Exception("编码失败")
            except Exception as e:
                messagebox.showerror("错误", f"保存失败: {str(e)}")
    
    def save_all(self):
        """批量保存所有图片"""
        if self.csv_data is None:
            messagebox.showwarning("警告", "没有加载CSV数据")
            return
        
        output_dir = filedialog.askdirectory(title="选择输出目录")
        if not output_dir:
            return
        
        image_names = self.csv_data['image_name'].unique()
        success_count = 0
        
        for image_name in image_names:
            # 尝试加载图片
            if os.path.exists(image_name):
                try:
                    img_array = np.fromfile(image_name, dtype=np.uint8)
                    image = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
                    
                    if image is not None:
                        # 临时设置当前图片
                        old_image = self.original_image
                        old_name = self.current_image_name
                        
                        self.original_image = image
                        self.current_image_name = image_name
                        
                        # 创建标注图片
                        annotated_img = self.create_preview_image()
                        
                        # 保存
                        output_path = os.path.join(output_dir, f"{os.path.splitext(image_name)[0]}_annotated.jpg")
                        is_success, encoded_img = cv2.imencode('.jpg', annotated_img)
                        if is_success:
                            encoded_img.tofile(output_path)
                            success_count += 1
                        
                        # 恢复原始设置
                        self.original_image = old_image
                        self.current_image_name = old_name
                        
                except Exception as e:
                    print(f"处理 {image_name} 时出错: {e}")
        
        messagebox.showinfo("完成", f"成功保存 {success_count}/{len(image_names)} 张图片到 {output_dir}")

def main():
    root = tk.Tk()
    app = BboxDrawerGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()