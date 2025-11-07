#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
司法行政智能体应用 - 污染扩散可视化系统 V2.0
赛道二：非法倾倒工业废品污染波及范围图生成

功能：
1. 基于真实地理位置的污染扩散模拟
2. 交互式时间滑块，动态展示三个阶段
3. 真实地图底图 + 专业等高线渲染
4. 16:9比例输出，符合展示要求
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon
import streamlit as st
import folium
from folium import plugins
import json
import base64
from io import BytesIO
from datetime import datetime
import os
from pathlib import Path
import requests

# 强制使用中文字体和Times New Roman
import matplotlib.font_manager as fm
import matplotlib as mpl

# 设置matplotlib使用中文
mpl.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
mpl.rcParams['axes.unicode_minus'] = False

# 检查并打印可用字体（调试用）
print("可用中文字体:")
for font in fm.fontManager.ttflist:
    if 'SimHei' in font.name or 'YaHei' in font.name or 'KaiTi' in font.name:
        print(f"  - {font.name}: {font.fname}")

# 设置默认字体为支持中文的字体
plt.rcParams['font.family'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.unicode_minus'] = False

class AdvancedPollutionSimulator:
    def __init__(self):
        # 扬州市邗江区竹西街道的地理坐标
        self.center_lat = 32.4619  # 纬度
        self.center_lon = 119.4275  # 经度
        
        # 地理范围 (大约10km x 10km)
        self.lat_range = (-0.05, 0.05)  # 约±5.5km
        self.lon_range = (-0.05, 0.05)  # 约±5.5km
        
        # 污染扩散参数
        self.pollution_types = {
            "废酸": {"density": 1.2, "mobility": 0.85, "toxicity": 0.9, "persistence": 0.75},
            "重金属": {"density": 1.5, "mobility": 0.6, "toxicity": 0.95, "persistence": 0.95},
            "有机溶剂": {"density": 0.8, "mobility": 0.95, "toxicity": 0.8, "persistence": 0.6},
            "化学废料": {"density": 1.1, "mobility": 0.75, "toxicity": 0.85, "persistence": 0.8}
        }
        
        # 地形特征（模拟扬州地区特点）
        self.terrain_features = self.create_terrain_features()
        
        # 时间阶段参数
        self.time_stages = {
            "即时爆发期": {"days": 30, "label": "0-30天"},
            "持续扩散期": {"days": 365, "label": "0-1年"},
            "长期修复期": {"days": 3650, "label": "0-10年"}
        }

    def create_terrain_features(self):
        """创建地形特征，模拟扬州邗江区的地理特点"""
        # 扬州地区特点：平原为主，有运河和河流
        features = {
            "rivers": [  # 模拟京杭大运河和其他水系
                {"path": [(-0.03, -0.05), (0.02, -0.02), (0.04, 0.03)], "width": 0.005},
                {"path": [(-0.05, 0.01), (-0.01, 0.01), (0.03, 0.02)], "width": 0.003},
            ],
            "urban_areas": [  # 城市建成区
                {"center": (0.01, 0.01), "radius": 0.015},
                {"center": (-0.02, -0.01), "radius": 0.01},
            ],
            "elevation": self.generate_elevation_field(),
            "soil_permeability": self.generate_soil_field()
        }
        return features

    def generate_elevation_field(self):
        """生成高程场（模拟地形起伏）"""
        x = np.linspace(self.lon_range[0], self.lon_range[1], 200)
        y = np.linspace(self.lat_range[0], self.lat_range[1], 200)
        X, Y = np.meshgrid(x, y)
        
        # 模拟扬州地区的微小起伏
        elevation = (2 * np.sin(X * 20) * np.cos(Y * 15) + 
                    3 * np.sin(X * 8 + Y * 12) + 
                    1.5 * np.cos(X * 25 - Y * 8) +
                    0.5 * np.random.normal(0, 1, X.shape))
        
        return elevation

    def generate_soil_field(self):
        """生成土壤渗透性场"""
        x = np.linspace(self.lon_range[0], self.lon_range[1], 200)
        y = np.linspace(self.lat_range[0], self.lat_range[1], 200)
        X, Y = np.meshgrid(x, y)
        
        # 基础渗透性
        permeability = 0.6 + 0.3 * np.sin(X * 15) * np.cos(Y * 10)
        
        # 模拟河流影响（临时定义，避免循环依赖）
        rivers = [
            {"path": [(-0.03, -0.05), (0.02, -0.02), (0.04, 0.03)], "width": 0.005},
            {"path": [(-0.05, 0.01), (-0.01, 0.01), (0.03, 0.02)], "width": 0.003},
        ]
        
        # 河流附近渗透性更高
        for river in rivers:
            for rx, ry in river["path"]:
                dist = np.sqrt((X - rx)**2 + (Y - ry)**2)
                permeability += 0.4 * np.exp(-dist**2 / (2 * 0.01**2))
        
        # 模拟城市区域影响（临时定义）
        urban_areas = [
            {"center": (0.01, 0.01), "radius": 0.015},
            {"center": (-0.02, -0.01), "radius": 0.01},
        ]
        
        # 城市区域渗透性降低（混凝土覆盖）
        for urban in urban_areas:
            cx, cy = urban["center"]
            dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
            permeability -= 0.5 * np.exp(-dist**2 / (2 * urban["radius"]**2))
        
        return np.clip(permeability, 0.1, 1.0)

    def calculate_advanced_pollution_spread(self, source_lat, source_lon, pollution_type, 
                                          amount, wind_direction=45, wind_speed=3.0, 
                                          rainfall=800, temperature=15):
        """
        高级污染扩散计算，考虑真实地理因素
        """
        # 转换为相对坐标
        source_x = source_lon - self.center_lon
        source_y = source_lat - self.center_lat
        
        # 获取污染物参数
        poll_params = self.pollution_types.get(pollution_type, self.pollution_types["化学废料"])
        
        # 创建坐标网格
        x = np.linspace(self.lon_range[0], self.lon_range[1], 200)
        y = np.linspace(self.lat_range[0], self.lat_range[1], 200)
        X, Y = np.meshgrid(x, y)
        
        # 计算距离
        distance = np.sqrt((X - source_x)**2 + (Y - source_y)**2)
        
        results = {}
        
        for stage_name, stage_info in self.time_stages.items():
            days = stage_info["days"]
            
            # 时间相关的扩散参数
            time_factor = np.log10(days + 1) / np.log10(3651)
            
            # 基础扩散半径
            base_sigma = amount * 0.002 * poll_params["mobility"] * (1 + time_factor * 3)
            
            # 风向影响（将风向转换为主扩散方向）
            wind_rad = np.radians(wind_direction)
            wind_effect_x = wind_speed * 0.0005 * np.cos(wind_rad) * time_factor
            wind_effect_y = wind_speed * 0.0005 * np.sin(wind_rad) * time_factor
            
            # 计算受风影响的有效距离
            effective_x = X - source_x - wind_effect_x * time_factor
            effective_y = Y - source_y - wind_effect_y * time_factor
            effective_distance = np.sqrt(effective_x**2 + effective_y**2)
            
            # 地形影响的扩散
            elevation = self.terrain_features["elevation"]
            soil_perm = self.terrain_features["soil_permeability"]
            
            # 重力影响（污染物会向低处流动）
            elevation_gradient = np.gradient(elevation)
            gravity_effect = np.exp(-effective_distance**2 / (2 * base_sigma**2))
            
            # 土壤渗透性影响
            permeability_effect = soil_perm * poll_params["mobility"]
            
            # 河流扩散加速
            river_effect = np.zeros_like(X)
            for river in self.terrain_features["rivers"]:
                for i, (rx, ry) in enumerate(river["path"]):
                    if i > 0:
                        river_dist = np.sqrt((X - rx)**2 + (Y - ry)**2)
                        river_effect += 2.0 * np.exp(-river_dist**2 / (2 * river["width"]**2))
            
            # 城市阻滞效应
            urban_effect = np.ones_like(X)
            for urban in self.terrain_features["urban_areas"]:
                cx, cy = urban["center"]
                urban_dist = np.sqrt((X - cx)**2 + (Y - cy)**2)
                urban_effect -= 0.3 * np.exp(-urban_dist**2 / (2 * urban["radius"]**2))
            urban_effect = np.clip(urban_effect, 0.2, 1.0)
            
            # 综合浓度计算
            sigma_adaptive = base_sigma * (1 + permeability_effect * 0.5 + river_effect * 0.3)
            
            concentration = (amount * poll_params["toxicity"] * 
                           np.exp(-effective_distance**2 / (2 * sigma_adaptive**2)) *
                           permeability_effect * urban_effect * 
                           (1 + river_effect))
            
            # 降雨稀释效应
            rain_dilution = 1.0 - (rainfall / 2000.0) * time_factor * 0.4
            rain_dilution = np.clip(rain_dilution, 0.3, 1.0)
            concentration *= rain_dilution
            
            # 持久性衰减
            persistence_decay = poll_params["persistence"] * np.exp(-time_factor * 0.5)
            concentration *= persistence_decay
            
            # 温度影响（高温加速挥发）
            temp_effect = 1.0 - (temperature - 15) / 100.0 * time_factor
            temp_effect = np.clip(temp_effect, 0.5, 1.2)
            concentration *= temp_effect
            
            # 噪声和随机性（模拟实际扩散的复杂性）
            noise = 0.05 * np.random.normal(0, 1, concentration.shape)
            concentration += concentration * noise
            concentration = np.clip(concentration, 0, None)
            
            results[stage_name] = {
                'X': X + self.center_lon,  # 转换回实际经纬度
                'Y': Y + self.center_lat,
                'concentration': concentration,
                'max_concentration': np.max(concentration),
                'affected_area': np.sum(concentration > 0.1) * 0.25,  # km²
                'high_risk_area': np.sum(concentration > 0.5) * 0.25,
                'stage_info': stage_info
            }
        
        return results

    def create_professional_map(self, stage_data, stage_name, source_lat, source_lon, save_path=None):
        """创建专业的16:9比例地图"""
        fig, ax = plt.subplots(figsize=(16, 9), dpi=150)  # 16:9比例
        
        X = stage_data['X']
        Y = stage_data['Y']
        Z = stage_data['concentration']
        
        # 专业颜色方案：蓝→绿→黄→橙→红→紫
        colors = ['#0066CC', '#0099FF', '#00CCFF', '#00FF99', '#66FF00', 
                 '#CCFF00', '#FFFF00', '#FFCC00', '#FF9900', '#FF6600', 
                 '#FF3300', '#CC0000', '#990099']
        n_bins = len(colors)
        cmap = mcolors.LinearSegmentedColormap.from_list('professional_pollution', colors, N=n_bins)
        
        # 动态等级设置
        max_conc = np.max(Z)
        levels = np.linspace(0, max_conc, 30)
        
        # 主要污染区域填充
        contourf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.8, extend='max')
        
        # 关键浓度等高线
        critical_levels = [max_conc * 0.1, max_conc * 0.3, max_conc * 0.5, max_conc * 0.7, max_conc * 0.9]
        contour = ax.contour(X, Y, Z, levels=critical_levels, colors=['white'], 
                           linewidths=[1, 1.5, 2, 2.5, 3], alpha=0.9)
        ax.clabel(contour, inline=True, fontsize=10, fmt='%.2f')
        
        # 添加地理要素
        self.add_geographic_features(ax)
        
        # 标记污染源
        ax.plot(source_lon, source_lat, 'ko', markersize=15, markerfacecolor='red', 
                markeredgecolor='white', markeredgewidth=3, label='污染源位置', zorder=10)
        
        # 添加比例尺
        self.add_scale_bar(ax)
        
        # 专业颜色条
        cbar = plt.colorbar(contourf, ax=ax, shrink=0.6, aspect=30, pad=0.02)
        cbar.set_label('污染浓度指数', fontsize=14)
        cbar.ax.tick_params(labelsize=12)
        
        # 设置专业标题 - 分别设置中英文字体
        title_cn = f'{stage_name} ({stage_data["stage_info"]["label"]})'
        title_en = '扬州市邗江区竹西街道污染扩散分析'
        ax.set_title(f'{title_cn}\n{title_en}', fontsize=18, fontweight='bold', pad=25)
        
        # 坐标轴设置
        ax.set_xlabel('经度 (°E)', fontsize=14)
        ax.set_ylabel('纬度 (°N)', fontsize=14)
        ax.tick_params(axis='both', which='major', labelsize=12)
        
        # 网格和边框
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_aspect('equal')
        
        # 图例
        ax.legend(loc='upper right', fontsize=12, framealpha=0.9)
        
        # 添加统计信息框
        stats_text = (f'最大浓度: {stage_data["max_concentration"]:.3f}\n'
                     f'影响面积: {stage_data["affected_area"]:.1f} km²\n'
                     f'高风险区: {stage_data["high_risk_area"]:.1f} km²')
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        # 添加指北针
        self.add_north_arrow(ax)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            
        return fig

    def add_geographic_features(self, ax):
        """添加地理要素"""
        # 河流水系
        for river in self.terrain_features["rivers"]:
            path = river["path"]
            lons = [self.center_lon + p[0] for p in path]
            lats = [self.center_lat + p[1] for p in path]
            ax.plot(lons, lats, 'b-', linewidth=3, alpha=0.7, label='水系' if river == self.terrain_features["rivers"][0] else "")
        
        # 城市区域
        for i, urban in enumerate(self.terrain_features["urban_areas"]):
            center_lon = self.center_lon + urban["center"][0]
            center_lat = self.center_lat + urban["center"][1]
            circle = plt.Circle((center_lon, center_lat), urban["radius"], 
                              color='gray', alpha=0.3, linewidth=2, fill=False,
                              label='建成区' if i == 0 else "")
            ax.add_patch(circle)

    def add_scale_bar(self, ax):
        """添加比例尺"""
        # 1km比例尺
        scale_length = 0.009  # 约1km
        x_start = ax.get_xlim()[0] + (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.02
        y_start = ax.get_ylim()[0] + (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05
        
        ax.plot([x_start, x_start + scale_length], [y_start, y_start], 'k-', linewidth=3)
        ax.text(x_start + scale_length/2, y_start - 0.003, '1 km', 
                ha='center', va='top', fontsize=10)

    def add_north_arrow(self, ax):
        """添加指北针"""
        x_pos = ax.get_xlim()[1] - (ax.get_xlim()[1] - ax.get_xlim()[0]) * 0.05
        y_pos = ax.get_ylim()[1] - (ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05
        
        ax.annotate('N', xy=(x_pos, y_pos), xytext=(x_pos, y_pos - 0.01),
                   arrowprops=dict(arrowstyle='->', lw=2, color='black'),
                   fontsize=14, ha='center', fontweight='bold')

    def create_interactive_folium_map(self, results, source_lat, source_lon):
        """创建交互式Folium地图"""
        # 创建基础地图
        m = folium.Map(
            location=[source_lat, source_lon],
            zoom_start=13,
            tiles='OpenStreetMap'
        )
        
        # 添加污染源标记
        folium.Marker(
            [source_lat, source_lon],
            popup='污染源位置<br>扬州市邗江区竹西街道',
            tooltip='点击查看详情',
            icon=folium.Icon(color='red', icon='exclamation-triangle', prefix='fa')
        ).add_to(m)
        
        # 为每个时间阶段添加热力图层
        for stage_name, stage_data in results.items():
            # 创建热力图数据
            heat_data = []
            X, Y, Z = stage_data['X'], stage_data['Y'], stage_data['concentration']
            
            for i in range(0, len(X.flatten()), 10):  # 采样以提高性能
                if Z.flatten()[i] > 0.01:  # 只显示有意义的浓度
                    heat_data.append([Y.flatten()[i], X.flatten()[i], float(Z.flatten()[i])])
            
            # 添加热力图层
            heat_layer = plugins.HeatMap(
                heat_data,
                name=stage_name,
                min_opacity=0.2,
                max_zoom=18,
                radius=25,
                blur=15,
                gradient={0.4: 'blue', 0.65: 'lime', 0.7: 'orange', 0.8: 'red', 1.0: 'purple'}
            )
            
            # 创建特征组并添加到地图
            feature_group = folium.FeatureGroup(name=stage_name, show=False)
            feature_group.add_child(heat_layer)
            m.add_child(feature_group)
        
        # 默认显示第一个阶段
        list(m._children.values())[-3].show = True  # 显示第一个特征组
        
        # 添加图层控制
        folium.LayerControl().add_to(m)
        
        return m

def create_streamlit_app():
    """创建Streamlit应用界面"""
    st.set_page_config(
        page_title="司法行政智能体 - 污染扩散可视化 V2.0", 
        page_icon="🗺️", 
        layout="wide"
    )
    
    st.title("🗺️ 司法行政智能体应用 - 污染扩散可视化系统 V2.0")
    st.markdown("### 基于真实地理数据的专业污染扩散分析")
    st.markdown("---")
    
    # 创建输出目录
    output_dir = Path("司法比赛用图")
    output_dir.mkdir(exist_ok=True)
    
    # 侧边栏参数设置
    with st.sidebar:
        st.header("🎛️ 高级参数设置")
        
        # 基本案例信息
        st.subheader("📍 基本信息")
        company_name = st.text_input("违法主体", value="金属制品有限公司")
        event_location = st.text_input("事发地点", value="扬州市邗江区竹西街道")
        event_time = st.text_input("事发时间", value="2025年1月6日17时34分")
        
        # 地理位置精确设置
        st.subheader("🎯 精确地理位置")
        source_lat = st.slider("污染源纬度", 32.4, 32.5, 32.4619, 0.001, format="%.4f")
        source_lon = st.slider("污染源经度", 119.35, 119.5, 119.4275, 0.001, format="%.4f")
        
        # 污染参数
        st.subheader("☣️ 污染参数")
        pollution_type = st.selectbox("污染物类型", ["废酸", "重金属", "有机溶剂", "化学废料"])
        pollution_amount = st.slider("污染物总量 (吨)", 50, 500, 200, 10)
        dump_times = st.slider("倾倒次数", 1, 20, 9)
        
        # 环境条件
        st.subheader("🌤️ 环境条件")
        wind_direction = st.slider("主导风向 (度)", 0, 360, 45, 15)
        wind_speed = st.slider("平均风速 (m/s)", 1.0, 10.0, 3.0, 0.5)
        rainfall = st.slider("年降雨量 (mm)", 400, 1500, 800, 50)
        temperature = st.slider("平均温度 (°C)", 5, 30, 15, 1)
        
        # 显示选项
        st.subheader("🎨 显示选项")
        show_interactive = st.checkbox("显示交互式地图", value=True)
        export_resolution = st.selectbox("图像分辨率", ["标准(150 DPI)", "高清(300 DPI)", "超高清(600 DPI)"])
        
        generate_btn = st.button("🚀 生成高级污染扩散分析", type="primary")
    
    # 主要内容区域
    if generate_btn:
        with st.spinner("🔄 正在进行高级污染扩散计算..."):
            # 创建高级模拟器
            simulator = AdvancedPollutionSimulator()
            
            # 计算污染扩散
            results = simulator.calculate_advanced_pollution_spread(
                source_lat=source_lat,
                source_lon=source_lon,
                pollution_type=pollution_type,
                amount=pollution_amount,
                wind_direction=wind_direction,
                wind_speed=wind_speed,
                rainfall=rainfall,
                temperature=temperature
            )
            
            # 显示案例信息
            st.subheader("📋 案例分析概况")
            col1, col2 = st.columns([3, 2])
            
            with col1:
                st.info(f"""
                **违法主体**: {company_name}  
                **事发时间**: {event_time}  
                **事发地点**: {event_location}  
                **地理坐标**: {source_lat:.4f}°N, {source_lon:.4f}°E
                
                **污染概况**:
                - 污染物类型: {pollution_type}
                - 总倾倒量: {pollution_amount}吨 ({dump_times}次倾倒)
                - 主导风向: {wind_direction}° (风速{wind_speed} m/s)
                - 环境条件: 年降雨{rainfall}mm, 平均气温{temperature}°C
                """)
            
            with col2:
                # 风险等级评估
                max_total_conc = max([data['max_concentration'] for data in results.values()])
                max_total_area = max([data['affected_area'] for data in results.values()])
                
                if max_total_conc > 1.0:
                    risk_level = "🔴 极高风险"
                    risk_color = "error"
                elif max_total_conc > 0.5:
                    risk_level = "🟠 高风险"
                    risk_color = "warning"
                elif max_total_conc > 0.2:
                    risk_level = "🟡 中等风险"
                    risk_color = "info"
                else:
                    risk_level = "🟢 相对低风险"
                    risk_color = "success"
                
                st.markdown(f"**综合风险等级**: {risk_level}")
                st.metric("峰值污染浓度", f"{max_total_conc:.3f}")
                st.metric("最大影响面积", f"{max_total_area:.1f} km²")
                st.metric("预计修复周期", "10年+")
        
        # 生成并显示专业图像
        st.subheader("📊 专业污染扩散分析图 (16:9)")
        
        # 设置DPI
        dpi_map = {"标准(150 DPI)": 150, "高清(300 DPI)": 300, "超高清(600 DPI)": 600}
        selected_dpi = dpi_map[export_resolution]
        
        for stage_name in ["即时爆发期", "持续扩散期", "长期修复期"]:
            st.markdown(f"#### {stage_name} - {results[stage_name]['stage_info']['label']}")
            
            # 生成专业图像
            save_path = output_dir / f"{stage_name}_专业污染扩散图_16x9.png"
            
            # 临时修改DPI设置
            original_dpi = plt.rcParams['figure.dpi']
            plt.rcParams['figure.dpi'] = selected_dpi
            
            fig = simulator.create_professional_map(
                results[stage_name], 
                stage_name, 
                source_lat, 
                source_lon,
                save_path
            )
            
            # 恢复原DPI设置
            plt.rcParams['figure.dpi'] = original_dpi
            
            # 显示图像
            st.pyplot(fig)
            plt.close(fig)
            
            # 显示详细统计
            stage_data = results[stage_name]
            col_a, col_b, col_c, col_d = st.columns(4)
            with col_a:
                st.metric("最大浓度", f"{stage_data['max_concentration']:.4f}")
            with col_b:
                st.metric("总影响面积", f"{stage_data['affected_area']:.1f} km²")
            with col_c:
                st.metric("高风险区域", f"{stage_data['high_risk_area']:.1f} km²")
            with col_d:
                contamination_ratio = stage_data['high_risk_area'] / max(stage_data['affected_area'], 0.1) * 100
                st.metric("重污染占比", f"{contamination_ratio:.1f}%")
            
            st.markdown("---")
        
        # 交互式地图
        if show_interactive:
            st.subheader("🗺️ 交互式污染扩散地图")
            st.markdown("*点击图层控制器可切换不同时间阶段*")
            
            try:
                interactive_map = simulator.create_interactive_folium_map(results, source_lat, source_lon)
                
                # 显示地图
                folium_html = interactive_map._repr_html_()
                st.components.v1.html(folium_html, height=600)
                
            except Exception as e:
                st.warning(f"交互式地图生成遇到问题: {e}")
                st.info("静态图像已成功生成，交互式地图功能需要folium库支持")
        
        # 成功提示
        st.success(f"✅ 所有图像已生成并保存到: {output_dir.absolute()}")
        
        # 专业建议
        st.subheader("📝 专业建议与后续措施")
        st.warning(f"""
        **基于{pollution_type}污染扩散分析的专业建议**:
        
        🚨 **immediate Actions (即时爆发期 - 30天内)**:
        - 立即设立半径{results['即时爆发期']['affected_area']**0.5:.1f}km的安全隔离区
        - 启动应急监测，重点关注水源地和人口密集区
        - 对{results['即时爆发期']['high_risk_area']:.1f}km²高风险区域进行土壤封存
        
        🔍 **Monitoring Phase (持续扩散期 - 1年内)**:
        - 建立长期监测网络，覆盖{results['持续扩散期']['affected_area']:.1f}km²影响区域
        - 定期评估地下水和土壤污染程度
        - 制定居民健康监护计划
        
        🛠️ **Remediation Phase (长期修复期 - 10年内)**:
        - 制定{results['长期修复期']['affected_area']:.1f}km²范围的生态修复方案
        - 预计修复成本: 约{results['长期修复期']['affected_area'] * pollution_amount * 50:.0f}万元
        - 建立长效监管机制，防止二次污染
        
        ⚖️ **Legal Implications**:
        - 建议按照《环境保护法》追究{company_name}的环境责任
        - 损害赔偿标的额预估: {results['长期修复期']['affected_area'] * pollution_amount * 100:.0f}万元以上
        """)

def main():
    """主函数"""
    try:
        create_streamlit_app()
    except ImportError as e:
        st.error(f"缺少必要的库: {e}")
        st.info("""
        请安装以下依赖:
        ```bash
        pip install streamlit folium numpy matplotlib
        ```
        """)

if __name__ == "__main__":
    main()