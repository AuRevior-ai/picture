#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
绘制 categories_count.csv 中“数量最多的前K个类别”的可交互柱状图（带实时预览）。
- 默认读取: json_statistics/json_statistics/categories_count.csv
- 默认输出: draw_picture/top_categories.png
- 支持参数：Top-K、最小计数阈值、颜色、字体大小、Y轴对数、标签旋转、图尺寸、是否标注数值等
- 适合论文使用的清爽风格
"""

import os
import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, messagebox
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

DEFAULT_CSV = os.path.join('json_statistics', 'json_statistics', 'categories_count.csv')
DEFAULT_OUT = os.path.join('draw_picture', 'top_categories.png')

class TopCategoriesGUI:
    def __init__(self, root):
        self.root = root
        root.title('Top-K 类别柱状图（实时预览）')
        root.geometry('980x640')
        root.minsize(900, 600)

        # 左侧控制区
        ctrl = ttk.Frame(root)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=8, pady=8)

        # 右侧预览区
        right = ttk.Frame(root)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=8, pady=8)

        path_frame = ttk.LabelFrame(ctrl, text='数据与输出')
        path_frame.pack(fill=tk.X, pady=6)
        ttk.Label(path_frame, text='CSV路径:').grid(row=0, column=0, sticky=tk.W, padx=4, pady=4)
        self.csv_var = tk.StringVar(value=DEFAULT_CSV)
        ttk.Entry(path_frame, textvariable=self.csv_var, width=36).grid(row=0, column=1, padx=4)
        ttk.Button(path_frame, text='浏览', command=self.browse_csv).grid(row=0, column=2, padx=4)

        ttk.Label(path_frame, text='输出图片:').grid(row=1, column=0, sticky=tk.W, padx=4, pady=4)
        self.out_var = tk.StringVar(value=DEFAULT_OUT)
        ttk.Entry(path_frame, textvariable=self.out_var, width=36).grid(row=1, column=1, padx=4)
        ttk.Button(path_frame, text='选择', command=self.choose_out).grid(row=1, column=2, padx=4)

        opt = ttk.LabelFrame(ctrl, text='绘图参数')
        opt.pack(fill=tk.X, pady=6)

        # Top-K & min_count
        ttk.Label(opt, text='Top-K:').grid(row=0, column=0, sticky=tk.W, padx=4, pady=4)
        self.topk_var = tk.IntVar(value=5)
        self._spin(opt, self.topk_var, 1, 100, 0, 1)

        ttk.Label(opt, text='最小计数:').grid(row=0, column=2, sticky=tk.W, padx=4)
        self.min_count_var = tk.IntVar(value=1)
        self._spin(opt, self.min_count_var, 0, 100000, 2, 1)

        # 字体
        ttk.Label(opt, text='标题字体:').grid(row=1, column=0, sticky=tk.W, padx=4, pady=4)
        self.title_fs = tk.IntVar(value=14)
        self._spin(opt, self.title_fs, 6, 48, 0, 2)

        ttk.Label(opt, text='坐标轴字体:').grid(row=1, column=2, sticky=tk.W, padx=4)
        self.axis_fs = tk.IntVar(value=11)
        self._spin(opt, self.axis_fs, 6, 36, 2, 2)

        # Y 对数、标签旋转
        self.logy_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(opt, text='Y 轴对数', variable=self.logy_var, command=self.update_plot).grid(row=2, column=0, sticky=tk.W, padx=4, pady=4)

        ttk.Label(opt, text='标签旋转:').grid(row=2, column=2, sticky=tk.W, padx=4)
        self.rot_var = tk.IntVar(value=30)
        self._spin(opt, self.rot_var, 0, 90, 2, 3)

        # 颜色 & 标注
        color_frame = ttk.LabelFrame(ctrl, text='样式')
        color_frame.pack(fill=tk.X, pady=6)

        ttk.Label(color_frame, text='柱体颜色:').grid(row=0, column=0, sticky=tk.W, padx=4, pady=4)
        self.color_var = tk.StringVar(value='#3b82f6')
        self.color_btn = ttk.Button(color_frame, text='选择颜色', command=self.choose_color)
        self.color_btn.grid(row=0, column=1, padx=4)

        self.annotate_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(color_frame, text='在柱顶显示数值', variable=self.annotate_var, command=self.update_plot).grid(row=1, column=0, columnspan=2, sticky=tk.W, padx=4)

        size_frame = ttk.LabelFrame(ctrl, text='图尺寸与导出')
        size_frame.pack(fill=tk.X, pady=6)
        ttk.Label(size_frame, text='宽(in):').grid(row=0, column=0, sticky=tk.W, padx=4, pady=4)
        self.fig_w = tk.DoubleVar(value=7.0)
        self._spin(size_frame, self.fig_w, 4.0, 16.0, 0, 1, inc=0.5)
        ttk.Label(size_frame, text='高(in):').grid(row=0, column=2, sticky=tk.W, padx=4)
        self.fig_h = tk.DoubleVar(value=4.5)
        self._spin(size_frame, self.fig_h, 3.0, 12.0, 2, 1, inc=0.5)
        ttk.Label(size_frame, text='DPI:').grid(row=1, column=0, sticky=tk.W, padx=4)
        self.dpi_var = tk.IntVar(value=300)
        self._spin(size_frame, self.dpi_var, 72, 600, 0, 2)

        # 操作按钮
        btns = ttk.Frame(ctrl)
        btns.pack(fill=tk.X, pady=8)
        ttk.Button(btns, text='保存PNG', command=lambda: self.save_fig('png')).pack(side=tk.LEFT, padx=4)
        ttk.Button(btns, text='保存SVG', command=lambda: self.save_fig('svg')).pack(side=tk.LEFT, padx=4)

        self.status = tk.StringVar(value='准备就绪')
        ttk.Label(ctrl, textvariable=self.status, foreground='#555').pack(fill=tk.X, pady=4)

        # 右侧 Matplotlib 画布
        self.fig, self.ax = plt.subplots(figsize=(self.fig_w.get(), self.fig_h.get()), dpi=self.dpi_var.get())
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # 变量联动更新
        for v in (self.topk_var, self.min_count_var, self.title_fs, self.axis_fs, self.rot_var, self.fig_w, self.fig_h, self.dpi_var):
            v.trace_add('write', lambda *args: self.update_plot())

        # 初次绘制
        self.update_plot()

    def _spin(self, parent, var, frm, to, col, row, inc=1.0):
        sb = ttk.Spinbox(parent, from_=frm, to=to, textvariable=var, width=6, increment=inc)
        sb.grid(row=row, column=col+1, padx=4)
        # 失焦或回车时刷新
        sb.bind('<FocusOut>', lambda e: self.update_plot())
        sb.bind('<Return>', lambda e: self.update_plot())
        return sb

    def browse_csv(self):
        path = filedialog.askopenfilename(title='选择categories_count.csv', filetypes=[('CSV','*.csv')])
        if path:
            self.csv_var.set(path)
            self.update_plot()

    def choose_out(self):
        path = filedialog.asksaveasfilename(title='保存输出图片', defaultextension='.png', filetypes=[('PNG','*.png'),('SVG','*.svg')])
        if path:
            self.out_var.set(path)

    def choose_color(self):
        color = colorchooser.askcolor(color=self.color_var.get())
        if color and color[1]:
            self.color_var.set(color[1])
            self.update_plot()

    def load_data(self):
        csv_path = self.csv_var.get()
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f'CSV 不存在: {csv_path}')
        df = pd.read_csv(csv_path)
        if 'category' not in df.columns or 'count' not in df.columns:
            raise ValueError('CSV 缺少必要列: category, count')
        return df

    def get_topk(self, df):
        # 过滤最小计数
        min_c = max(0, int(self.min_count_var.get()))
        df2 = df[df['count'] >= min_c].copy()
        if df2.empty:
            return df2
        # 按 count 降序取 Top-K
        k = max(1, int(self.topk_var.get()))
        df2.sort_values('count', ascending=False, inplace=True)
        return df2.head(k)

    def update_plot(self):
        try:
            df = self.load_data()
            topdf = self.get_topk(df)

            self.fig.clf()
            self.ax = self.fig.add_subplot(111)

            if topdf.empty:
                self.ax.text(0.5, 0.5, '无数据，请降低“最小计数”或检查CSV', ha='center', va='center', fontsize=12)
            else:
                cats = topdf['category'].astype(str).tolist()
                vals = topdf['count'].astype(int).tolist()

                bars = self.ax.bar(cats, vals, color=self.color_var.get(), edgecolor='black', linewidth=0.6)

                if self.annotate_var.get():
                    for rect, v in zip(bars, vals):
                        self.ax.annotate(f'{v}', xy=(rect.get_x() + rect.get_width()/2, rect.get_height()),
                                         xytext=(0, 3), textcoords='offset points', ha='center', va='bottom',
                                         fontsize=self.axis_fs.get())

                self.ax.set_ylabel('Count', fontsize=self.axis_fs.get())
                self.ax.set_title(f'Top-{len(vals)} Categories by Count', fontsize=self.title_fs.get())
                self.ax.tick_params(axis='x', labelrotation=int(self.rot_var.get()), labelsize=self.axis_fs.get())
                self.ax.tick_params(axis='y', labelsize=self.axis_fs.get())
                if self.logy_var.get():
                    self.ax.set_yscale('log')

                self.fig.tight_layout()

            # 更新尺寸与dpi
            self.fig.set_size_inches(self.fig_w.get(), self.fig_h.get(), forward=True)
            self.fig.set_dpi(self.dpi_var.get())

            self.canvas.draw()
            self.status.set('预览已更新')
        except Exception as e:
            self.fig.clf()
            self.ax = self.fig.add_subplot(111)
            self.ax.text(0.5, 0.5, f'错误: {e}', ha='center', va='center', fontsize=12, color='red')
            self.fig.tight_layout()
            self.canvas.draw()
            self.status.set(f'失败: {e}')

    def save_fig(self, fmt: str):
        try:
            out_path = self.out_var.get()
            root, _ = os.path.splitext(out_path)
            out_path = root + ('.svg' if fmt == 'svg' else '.png')
            out_dir = os.path.dirname(out_path)
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            self.fig.savefig(out_path, bbox_inches='tight')
            messagebox.showinfo('已保存', f'导出成功:\n{out_path}')
        except Exception as e:
            messagebox.showerror('保存失败', str(e))


def main():
    root = tk.Tk()
    app = TopCategoriesGUI(root)
    root.mainloop()

if __name__ == '__main__':
    main()
