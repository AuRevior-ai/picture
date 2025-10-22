#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
读取 json_statistics/json_statistics/categories_count.csv，
将类别计数转换为“类别出现次数”的频率直方图（例如：1-10, 11-20 ...），
提供简洁GUI以调整：
- 区间大小（bin size）
- 最小计数阈值（小于该阈值的类别将被忽略）
- 坐标轴/标题字体大小
- 是否对 y 轴使用对数坐标
结果保存到 draw_picture/category_freq_hist.png
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DEFAULT_CSV = os.path.join('json_statistics', 'json_statistics', 'categories_count.csv')
DEFAULT_OUT = os.path.join('draw_picture', 'category_freq_hist.png')

class PlotGUI:
    def __init__(self, root):
        self.root = root
        root.title('类别频率直方图绘制器')
        root.geometry('520x380')

        # 路径设置
        path_frame = ttk.LabelFrame(root, text='数据与输出')
        path_frame.pack(fill=tk.X, padx=10, pady=8)
        ttk.Label(path_frame, text='CSV路径:').grid(row=0, column=0, sticky=tk.W, padx=5, pady=5)
        self.csv_var = tk.StringVar(value=DEFAULT_CSV)
        ttk.Entry(path_frame, textvariable=self.csv_var, width=50).grid(row=0, column=1, padx=5)
        ttk.Button(path_frame, text='浏览', command=self.browse_csv).grid(row=0, column=2, padx=5)

        ttk.Label(path_frame, text='输出图片:').grid(row=1, column=0, sticky=tk.W, padx=5, pady=5)
        self.out_var = tk.StringVar(value=DEFAULT_OUT)
        ttk.Entry(path_frame, textvariable=self.out_var, width=50).grid(row=1, column=1, padx=5)
        ttk.Button(path_frame, text='选择', command=self.choose_out).grid(row=1, column=2, padx=5)

        # 参数设置
        opt_frame = ttk.LabelFrame(root, text='绘图参数')
        opt_frame.pack(fill=tk.X, padx=10, pady=8)

        ttk.Label(opt_frame, text='区间大小（bin）:').grid(row=0, column=0, sticky=tk.W, padx=5, pady=4)
        self.bin_var = tk.IntVar(value=10)
        ttk.Spinbox(opt_frame, from_=1, to=1000, textvariable=self.bin_var, width=7).grid(row=0, column=1, padx=5)

        ttk.Label(opt_frame, text='最小计数阈值:').grid(row=0, column=2, sticky=tk.W, padx=5)
        self.min_count_var = tk.IntVar(value=1)
        ttk.Spinbox(opt_frame, from_=0, to=10000, textvariable=self.min_count_var, width=7).grid(row=0, column=3, padx=5)

        ttk.Label(opt_frame, text='标题字体:').grid(row=1, column=0, sticky=tk.W, padx=5, pady=4)
        self.title_fs = tk.IntVar(value=12)
        ttk.Spinbox(opt_frame, from_=6, to=48, textvariable=self.title_fs, width=7).grid(row=1, column=1, padx=5)

        ttk.Label(opt_frame, text='坐标轴字体:').grid(row=1, column=2, sticky=tk.W, padx=5)
        self.axis_fs = tk.IntVar(value=10)
        ttk.Spinbox(opt_frame, from_=6, to=36, textvariable=self.axis_fs, width=7).grid(row=1, column=3, padx=5)

        self.logy_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt_frame, text='Y 轴对数', variable=self.logy_var).grid(row=2, column=0, sticky=tk.W, padx=5, pady=4)

        # 操作
        btn_frame = ttk.Frame(root)
        btn_frame.pack(fill=tk.X, padx=10, pady=10)
        ttk.Button(btn_frame, text='生成直方图并保存', command=self.run).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text='关闭', command=root.destroy).pack(side=tk.RIGHT, padx=5)

        self.status = tk.StringVar(value='准备就绪')
        ttk.Label(root, textvariable=self.status).pack(fill=tk.X, padx=10, pady=5)

    def browse_csv(self):
        path = filedialog.askopenfilename(title='选择categories_count.csv', filetypes=[('CSV','*.csv')])
        if path:
            self.csv_var.set(path)

    def choose_out(self):
        path = filedialog.asksaveasfilename(title='保存输出图片', defaultextension='.png', filetypes=[('PNG','*.png')])
        if path:
            self.out_var.set(path)

    def run(self):
        try:
            csv_path = self.csv_var.get()
            out_path = self.out_var.get()
            binsize = max(1, int(self.bin_var.get()))
            min_count = max(0, int(self.min_count_var.get()))

            if not os.path.exists(csv_path):
                raise FileNotFoundError(f'CSV 不存在: {csv_path}')

            df = pd.read_csv(csv_path)
            if df.empty or 'count' not in df.columns:
                raise ValueError('CSV 无数据或缺少列: count')

            # 过滤小计数类别
            df2 = df[df['count'] >= min_count].copy()
            if df2.empty:
                raise ValueError('过滤后无数据，请降低最小计数阈值')

            counts = df2['count'].astype(int).values

            # 计算 bins 边界
            max_c = int(np.max(counts))
            edges = np.arange(0, ((max_c // binsize) + 2) * binsize, binsize)
            hist, edges = np.histogram(counts, bins=edges)

            # 绘图
            fig, ax = plt.subplots(figsize=(6,4), dpi=200)
            # 将边界转为区间标签
            labels = [f'{int(edges[i])+1}-{int(edges[i+1])}' for i in range(len(edges)-1)]
            # 注意第一档从1开始更贴近日常表达
            ax.bar(labels, hist, color='#3b82f6', edgecolor='black', linewidth=0.5)
            ax.set_xlabel('Category count range', fontsize=self.axis_fs.get())
            ax.set_ylabel('Number of Categories', fontsize=self.axis_fs.get())
            ax.set_title('Frequency of Category Counts', fontsize=self.title_fs.get())
            if self.logy_var.get():
                ax.set_yscale('log')

            # 视觉美化
            ax.tick_params(axis='x', labelrotation=45, labelsize=self.axis_fs.get()-1)
            ax.tick_params(axis='y', labelsize=self.axis_fs.get())
            plt.tight_layout()

            # 确保输出目录存在
            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            fig.savefig(out_path, bbox_inches='tight')
            plt.close(fig)

            self.status.set(f'已保存: {out_path}')
            messagebox.showinfo('完成', f'已保存直方图到:\n{out_path}')
        except Exception as e:
            self.status.set(f'失败: {e}')
            messagebox.showerror('错误', str(e))


def main():
    root = tk.Tk()
    app = PlotGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()
