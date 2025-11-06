#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
司法行政智能体应用 - 污染扩散可视化系统
赛道二：非法倾倒工业废品污染波及范围图生成

功能：
1. 基于事件参数生成三个时间阶段的污染扩散图
2. 采用等高线风格，颜色从绿、黄、红、紫表示污染程度
3. 支持多种污染类型和地理环境参数
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Circle, Polygon
import streamlit as st
from datetime import datetime
import os
from pathlib import Path

# 强制使用Times New Roman字体
plt.rcParams['font.family'] = ['Times New Roman']
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

class PollutionSimulator:
    def __init__(self):
        # 污染扩散参数
        self.pollution_types = {
            "废酸": {"density": 1.2, "mobility": 0.8, "toxicity": 0.9, "persistence": 0.7},
            "重金属": {"density": 1.5, "mobility": 0.6, "toxicity": 0.95, "persistence": 0.95},
            "有机溶剂": {"density": 0.8, "mobility": 0.9, "toxicity": 0.8, "persistence": 0.6},
            "化学废料": {"density": 1.1, "mobility": 0.7, "toxicity": 0.85, "persistence": 0.8}
        }
        
        # 地理环境因子
        self.terrain_factors = {
            "平原": {"spread_rate": 1.0, "retention": 0.6},
            "丘陵": {"spread_rate": 0.7, "retention": 0.8},
            "河谷": {"spread_rate": 1.3, "retention": 0.4},
            "城市": {"spread_rate": 0.8, "retention": 0.9}
        }
        
        # 时间阶段参数 (天数)
        self.time_stages = {
            "即时爆发期": 30,
            "持续扩散期": 365,
            "长期修复期": 3650
        }
        
        # 扬州市邗江区竹西街道模拟边界 (简化的行政区划)
        self.region_boundary = np.array([
            [-12, -8], [-10, -12], [-5, -13], [0, -12], [5, -10],
            [10, -8], [12, -5], [13, 0], [12, 5], [10, 8],
            [8, 12], [5, 13], [0, 12], [-5, 10], [-8, 8],
            [-10, 5], [-12, 2], [-13, -2], [-12, -8]
        ])
        
        # 主要道路和水系 (模拟)
        self.roads = [
            np.array([[-15, -5], [15, -5]]),  # 主干道1
            np.array([[-15, 5], [15, 5]]),    # 主干道2
            np.array([[0, -15], [0, 15]])     # 主干道3
        ]
        
        self.rivers = [
            np.array([[-15, 0], [-10, 2], [-5, 3], [0, 2], [5, 4], [10, 3], [15, 5]]),  # 主河道
            np.array([[-8, -15], [-6, -10], [-4, -5], [-2, 0], [0, 5], [2, 10], [4, 15]])  # 支流
        ]

    def calculate_pollution_spread(self, location, pollution_type, amount, terrain, 
                                 wind_speed=3.0, rainfall=800, temperature=15, 
                                 population_density=500, wind_direction=45):
        """
        计算更真实的污染扩散模型，模拟复杂的环境影响
        
        参数:
        - location: (x, y) 污染源位置
        - pollution_type: 污染物类型
        - amount: 污染物总量（吨）
        - terrain: 地形类型
        - wind_speed: 风速 (m/s)
        - rainfall: 年降雨量 (mm)
        - temperature: 平均温度 (°C)
        - population_density: 人口密度 (人/km²)
        - wind_direction: 主风向 (度，0为北)
        """
        
        # 获取污染物和地形参数
        poll_params = self.pollution_types.get(pollution_type, self.pollution_types["化学废料"])
        terrain_params = self.terrain_factors.get(terrain, self.terrain_factors["平原"])
        
        # 创建更高分辨率的网格
        x = np.linspace(-15, 15, 150)
        y = np.linspace(-15, 15, 150)
        X, Y = np.meshgrid(x, y)
        
        # 污染源位置
        source_x, source_y = location
        
        # 添加噪声和随机性，模拟真实环境的复杂性
        np.random.seed(42)  # 确保结果可重现
        terrain_noise = 0.3 * np.sin(X * 0.8) * np.cos(Y * 0.6) + 0.2 * np.random.rand(*X.shape)
        
        results = {}
        
        for stage_name, days in self.time_stages.items():
            # 时间衰减因子
            time_factor = np.log10(days + 1) / np.log10(3651)  # 归一化到0-1
            
            # 扩散半径随时间增长
            base_radius = amount * 0.15 * poll_params["mobility"] * terrain_params["spread_rate"]
            radius = base_radius * (1 + time_factor * 3)
            
            # 环境影响因子
            wind_factor = wind_speed / 10.0
            rain_factor = rainfall / 1000.0
            temp_factor = (temperature + 10) / 30.0
            
            # 计算距离
            distance = np.sqrt((X - source_x)**2 + (Y - source_y)**2)
            
            # 风向影响 - 椭圆形扩散
            wind_rad = np.radians(wind_direction)
            rotated_x = (X - source_x) * np.cos(wind_rad) + (Y - source_y) * np.sin(wind_rad)
            rotated_y = -(X - source_x) * np.sin(wind_rad) + (Y - source_y) * np.cos(wind_rad)
            
            # 椭圆形扩散（风向拉长）
            ellipse_factor = 1 + wind_factor * 0.5
            elliptical_distance = np.sqrt((rotated_x / ellipse_factor)**2 + rotated_y**2)
            
            # 多层扩散模型 - 更复杂的浓度分布
            sigma1 = radius * 0.3  # 核心高浓度区
            sigma2 = radius * 0.8  # 中等浓度区
            sigma3 = radius * 1.5  # 低浓度扩散区
            
            concentration = (
                amount * poll_params["toxicity"] * 0.8 * np.exp(-elliptical_distance**2 / (2 * sigma1**2)) +
                amount * poll_params["toxicity"] * 0.5 * np.exp(-elliptical_distance**2 / (2 * sigma2**2)) +
                amount * poll_params["toxicity"] * 0.2 * np.exp(-elliptical_distance**2 / (2 * sigma3**2))
            )
            
            # 添加地形和环境复杂性
            if terrain == "丘陵":
                # 丘陵地形产生复杂的流动模式
                terrain_effect = (1 + 0.4 * np.sin(X * 0.5) * np.cos(Y * 0.4) + 
                                0.3 * np.sin(X * 0.8 + Y * 0.3))
                concentration *= np.maximum(terrain_effect, 0.2)
            elif terrain == "河谷":
                # 河谷地形沿河道扩散
                river_effect = np.exp(-((Y - source_y + 2*np.sin(X * 0.3)) * 0.4)**2)
                concentration *= (0.6 + 0.8 * river_effect)
            elif terrain == "城市":
                # 城市建筑物阻挡和通道效应
                building_effect = 1 + 0.3 * np.sin(X * 1.2) * np.sin(Y * 1.1)
                concentration *= np.maximum(building_effect, 0.4)
            
            # 降雨稀释效应
            rain_dilution = 1 - rain_factor * 0.3 * time_factor
            concentration *= np.maximum(rain_dilution, 0.3)
            
            # 添加地形噪声，增加真实感
            concentration *= (1 + terrain_noise * 0.2)
            
            # 温度影响蒸发和扩散
            temp_effect = 1 + (temp_factor - 0.5) * 0.3
            concentration *= temp_effect
            
            # 持久性随时间衰减
            persistence_factor = poll_params["persistence"] * np.exp(-time_factor * 0.5)
            concentration *= persistence_factor
            
            # 确保非负值
            concentration = np.maximum(concentration, 0)
            
            # 添加一些随机扩散点，模拟二次污染
            if time_factor > 0.3:  # 只在后期阶段添加
                secondary_sources = np.random.rand(5, 2) * 20 - 10  # 5个随机次要污染点
                for sx, sy in secondary_sources:
                    sec_dist = np.sqrt((X - sx)**2 + (Y - sy)**2)
                    sec_concentration = amount * 0.1 * np.exp(-sec_dist**2 / (2 * (radius * 0.5)**2))
                    concentration += sec_concentration
            
            results[stage_name] = {
                'X': X, 'Y': Y, 'concentration': concentration,
                'max_concentration': np.max(concentration),
                'affected_area': np.sum(concentration > 0.01) * 0.01  # km²
            }
        
        return results

    def create_pollution_map(self, stage_data, stage_name, location, save_path=None):
        """创建单个时间阶段的污染图 - 更真实的渐变效果"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        X = stage_data['X']
        Y = stage_data['Y']
        Z = stage_data['concentration']
        
        # 创建更细腻的等高线级别
        max_val = np.max(Z)
        if max_val > 0:
            # 使用对数分布创建更自然的等高线
            levels = np.logspace(np.log10(max_val/1000), np.log10(max_val), 25)
            levels = levels[levels > max_val/1000]  # 过滤掉太小的值
        else:
            levels = [0.001, 0.01, 0.1]
        
        # 定义更自然的颜色渐变 - 从蓝绿到黄到红到紫
        colors = [
            '#0066CC',  # 深蓝 (清洁区域)
            '#0099FF',  # 蓝色
            '#33CCFF',  # 浅蓝
            '#66FFCC',  # 青绿
            '#99FF99',  # 浅绿
            '#CCFF66',  # 黄绿
            '#FFFF33',  # 黄色
            '#FFCC00',  # 橙黄
            '#FF9900',  # 橙色
            '#FF6600',  # 深橙
            '#FF3300',  # 红色
            '#CC0000',  # 深红
            '#990033',  # 紫红
            '#660066',  # 紫色
            '#330033'   # 深紫 (高污染区)
        ]
        
        # 创建平滑的颜色映射
        n_colors = len(colors)
        cmap = mcolors.LinearSegmentedColormap.from_list(
            'pollution_smooth', colors, N=256
        )
        
        # 绘制平滑的填充等高线图
        contourf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.85, extend='max')
        
        # 绘制细致的等高线
        if len(levels) > 5:
            contour_levels = levels[::3]  # 减少等高线数量避免过于密集
        else:
            contour_levels = levels
            
        contour = ax.contour(X, Y, Z, levels=contour_levels, colors='white', 
                           alpha=0.6, linewidths=0.8)
        
        # 添加等高线标签
        ax.clabel(contour, inline=True, fontsize=9, fmt='%.3f', colors='white')
        
        # 标记污染源 - 使用更显眼的标记
        ax.plot(location[0], location[1], marker='*', markersize=20, 
                markerfacecolor='red', markeredgecolor='black', 
                markeredgewidth=2, label='Pollution Source', zorder=10)
        
        # 添加地理参考点（模拟城市、村庄等）
        np.random.seed(42)
        # 居民区
        residential_areas = [(-8, 3), (6, -4), (-3, 8), (9, 2)]
        for i, (cx, cy) in enumerate(residential_areas):
            ax.plot(cx, cy, 's', markersize=10, markerfacecolor='lightblue', 
                   markeredgecolor='navy', linewidth=2, alpha=0.9, zorder=6)
            ax.text(cx+0.8, cy+0.5, f'Residential {i+1}', fontsize=9, 
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='lightblue', alpha=0.8),
                   family='Times New Roman')
        
        # 工业区
        industrial_areas = [(4, 6), (-6, -7)]
        for i, (cx, cy) in enumerate(industrial_areas):
            ax.plot(cx, cy, 'D', markersize=12, markerfacecolor='gray', 
                   markeredgecolor='black', linewidth=2, alpha=0.9, zorder=6)
            ax.text(cx+0.8, cy+0.5, f'Industrial {i+1}', fontsize=9,
                   bbox=dict(boxstyle='round,pad=0.3', facecolor='gray', alpha=0.8),
                   family='Times New Roman')
        
        # 绘制区域边界
        boundary_polygon = Polygon(self.region_boundary, fill=False, 
                                 edgecolor='black', linewidth=3, alpha=0.8, zorder=7)
        ax.add_patch(boundary_polygon)
        ax.text(-10, -14, 'Hanjiang District Boundary', fontsize=11, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.9),
               family='Times New Roman')
        
        # 绘制道路
        for i, road in enumerate(self.roads):
            ax.plot(road[:, 0], road[:, 1], color='brown', linewidth=2, 
                   alpha=0.7, linestyle='-', zorder=4)
        ax.text(12, -5.5, 'Main Roads', fontsize=9, color='brown',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7),
               family='Times New Roman')
        
        # 绘制河流系统
        for i, river in enumerate(self.rivers):
            color = 'darkblue' if i == 0 else 'blue'
            width = 4 if i == 0 else 2
            ax.plot(river[:, 0], river[:, 1], color=color, linewidth=width, 
                   alpha=0.8, label='River System' if i == 0 else '', zorder=5)
            
        # 添加河流标注
        ax.text(-8, 0.5, 'Main River', fontsize=9, color='darkblue',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='lightcyan', alpha=0.8),
               family='Times New Roman')
        ax.text(-4, -2, 'Tributary', fontsize=8, color='blue',
               bbox=dict(boxstyle='round,pad=0.2', facecolor='lightcyan', alpha=0.7),
               family='Times New Roman')
        
        # 添加更精美的颜色条
        cbar = plt.colorbar(contourf, ax=ax, shrink=0.8, aspect=30, pad=0.02)
        cbar.set_label('Pollution Concentration (relative units)', 
                      fontsize=12, family='Times New Roman')
        cbar.ax.tick_params(labelsize=10)
        for label in cbar.ax.get_yticklabels():
            label.set_fontfamily('Times New Roman')
        
        # 设置标题和标签 - Times New Roman字体
        ax.set_title(f'{stage_name} - Environmental Pollution Dispersion Analysis\nJudicial Competition Track 2', 
                    fontsize=18, fontweight='bold', pad=20, family='Times New Roman')
        ax.set_xlabel('Distance (km)', fontsize=14, family='Times New Roman')
        ax.set_ylabel('Distance (km)', fontsize=14, family='Times New Roman')
        
        # 设置刻度标签字体
        ax.tick_params(labelsize=12)
        for label in ax.get_xticklabels() + ax.get_yticklabels():
            label.set_family('Times New Roman')
        
        # 添加专业图例
        legend_elements = [
            plt.Line2D([0], [0], marker='*', color='w', markerfacecolor='red', 
                      markersize=15, markeredgecolor='black', markeredgewidth=2,
                      label='Illegal Waste Dump'),
            plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='lightblue', 
                      markersize=10, markeredgecolor='navy', markeredgewidth=1.5,
                      label='Residential Areas'),
            plt.Line2D([0], [0], marker='D', color='w', markerfacecolor='gray', 
                      markersize=10, markeredgecolor='black', markeredgewidth=1.5,
                      label='Industrial Areas'),
            plt.Line2D([0], [0], color='darkblue', linewidth=4, label='Main River'),
            plt.Line2D([0], [0], color='brown', linewidth=2, label='Main Roads'),
            plt.Line2D([0], [0], color='black', linewidth=3, label='District Boundary')
        ]
        
        legend = ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1),
                         fontsize=10, framealpha=0.95, edgecolor='black')
        for text in legend.get_texts():
            text.set_fontfamily('Times New Roman')
        
        # 精美的网格
        ax.grid(True, alpha=0.3, linestyle='--', color='gray')
        ax.set_aspect('equal')
        
        # 设置坐标轴范围
        ax.set_xlim(-15, 15)
        ax.set_ylim(-15, 15)
        
        # 添加污染统计信息框
        max_conc = stage_data['max_concentration']
        affected_area = stage_data['affected_area']
        risk_level = "Extreme" if max_conc > 1.0 else "High" if max_conc > 0.5 else "Moderate"
        
        info_text = f"""Pollution Assessment:
Max Concentration: {max_conc:.4f}
Affected Area: {affected_area:.1f} km²
Risk Level: {risk_level}
Location: Hanjiang District"""
        
        bbox_props = dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.95, edgecolor='orange')
        ax.text(0.02, 0.98, info_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=bbox_props, family='Times New Roman')
        
        # 添加指北针
        ax.annotate('N', xy=(0.95, 0.95), xycoords='axes fraction',
                   fontsize=16, fontweight='bold', ha='center', va='center',
                   bbox=dict(boxstyle='circle', facecolor='white', alpha=0.8),
                   family='Times New Roman')
        ax.annotate('↑', xy=(0.95, 0.92), xycoords='axes fraction',
                   fontsize=20, ha='center', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            
        return fig

def create_streamlit_app():
    """创建Streamlit应用界面"""
    st.set_page_config(
        page_title="司法行政智能体 - 污染扩散可视化", 
        page_icon="🏛️", 
        layout="wide"
    )
    
    st.title("🏛️ 司法行政智能体应用 - 污染扩散可视化系统")
    st.markdown("---")
    
    # 创建输出目录
    output_dir = Path("司法比赛用图")
    output_dir.mkdir(exist_ok=True)
    
    # 侧边栏参数设置
    with st.sidebar:
        st.header("📊 案例参数设置")
        
        # 基本案例信息
        st.subheader("基本信息")
        company_name = st.text_input("违法主体", value="金属制品有限公司")
        event_location = st.text_input("事发地点", value="扬州市邗江区竹西街道")
        event_time = st.text_input("事发时间", value="2025年1月6日17时34分")
        
        # 污染参数
        st.subheader("污染参数")
        pollution_type = st.selectbox("污染物类型", ["废酸", "重金属", "有机溶剂", "化学废料"])
        pollution_amount = st.slider("污染物总量 (吨)", 10, 500, 200)
        dump_times = st.slider("倾倒次数", 1, 20, 9)
        
        # 地理环境参数
        st.subheader("地理环境")
        terrain_type = st.selectbox("地形类型", ["平原", "丘陵", "河谷", "城市"])
        wind_speed = st.slider("平均风速 (m/s)", 0.5, 10.0, 3.0, 0.5)
        rainfall = st.slider("年降雨量 (mm)", 300, 2000, 800, 50)
        temperature = st.slider("平均温度 (°C)", -10, 35, 15, 1)
        population_density = st.slider("人口密度 (人/km²)", 50, 3000, 500, 50)
        
        # 污染源位置
        st.subheader("污染源位置")
        source_x = st.slider("X坐标 (km)", -5.0, 5.0, 0.0, 0.5)
        source_y = st.slider("Y坐标 (km)", -5.0, 5.0, 0.0, 0.5)
        
        # 风向参数
        st.subheader("气象条件")
        wind_direction = st.slider("主风向 (度)", 0, 360, 45, 15)
        st.text("0°=北, 90°=东, 180°=南, 270°=西")
        
        generate_btn = st.button("🔄 生成污染扩散图", type="primary")
    
    # 主要内容区域
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("📋 案例概况")
        st.info(f"""
        **违法主体**: {company_name}
        
        **事发时间**: {event_time}
        
        **事发地点**: {event_location}
        
        **污染情况**: 
        - 污染物类型: {pollution_type}
        - 总倾倒量: {pollution_amount}吨
        - 倾倒次数: {dump_times}次
        
        **环境条件**:
        - 地形: {terrain_type}
        - 风速: {wind_speed} m/s
        - 降雨: {rainfall} mm/年
        - 温度: {temperature}°C
        - 人口密度: {population_density} 人/km²
        """)
    
    if generate_btn:
        with col1:
            st.subheader("🎯 污染扩散分析结果")
            
            # 创建模拟器
            simulator = PollutionSimulator()
            
            # 计算污染扩散
            with st.spinner("正在计算污染扩散模型..."):
                results = simulator.calculate_pollution_spread(
                    location=(source_x, source_y),
                    pollution_type=pollution_type,
                    amount=pollution_amount,
                    terrain=terrain_type,
                    wind_speed=wind_speed,
                    rainfall=rainfall,
                    temperature=temperature,
                    population_density=population_density,
                    wind_direction=wind_direction
                )
            
            # 生成并显示三个时间阶段的图像
            for stage_name in ["即时爆发期", "持续扩散期", "长期修复期"]:
                st.markdown(f"### {stage_name} (前{simulator.time_stages[stage_name]}天)")
                
                # 生成图像
                save_path = output_dir / f"{stage_name}_污染扩散图.png"
                fig = simulator.create_pollution_map(
                    results[stage_name], 
                    stage_name, 
                    (source_x, source_y),
                    save_path
                )
                
                # 显示图像
                st.pyplot(fig)
                plt.close(fig)
                
                # 显示统计信息
                stage_data = results[stage_name]
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.metric("最大污染浓度", f"{stage_data['max_concentration']:.3f}")
                with col_b:
                    st.metric("影响面积", f"{stage_data['affected_area']:.1f} km²")
                with col_c:
                    st.metric("污染等级", "高风险" if stage_data['max_concentration'] > 0.5 else "中等风险")
                
                st.markdown("---")
            
            # 提供下载链接
            st.success(f"✅ 图像已生成并保存到: {output_dir.absolute()}")
            
            # 综合评估
            st.subheader("📈 综合风险评估")
            total_max_conc = max([data['max_concentration'] for data in results.values()])
            total_area = max([data['affected_area'] for data in results.values()])
            
            risk_level = "极高风险" if total_max_conc > 1.0 else \
                        "高风险" if total_max_conc > 0.5 else \
                        "中等风险" if total_max_conc > 0.2 else "低风险"
            
            st.error(f"""
            **综合风险等级**: {risk_level}
            
            **关键指标**:
            - 峰值污染浓度: {total_max_conc:.3f}
            - 最大影响面积: {total_area:.1f} km²
            - 预计修复周期: 10年以上
            
            **建议措施**:
            1. 立即启动应急响应程序
            2. 划定污染隔离区域
            3. 开展环境监测和健康评估
            4. 制定长期修复方案
            """)

def main():
    """主函数"""
    create_streamlit_app()

if __name__ == "__main__":
    main()