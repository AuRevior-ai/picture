#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
司法行政智能体应用系统
完整的三阶段污染分析和可视化系统

包含：
1. 前期：AI智能分析报告生成
2. 中期：污染扩散可视化
3. 后期：诉讼费用计算
"""

import streamlit as st
import requests
import json
import re
import time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Polygon
import folium
from folium import plugins
import base64
from io import BytesIO
from datetime import datetime
import os
from pathlib import Path
import matplotlib.font_manager as fm

# 页面配置
st.set_page_config(
    page_title="司法行政智能体应用系统",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 字体配置
@st.cache_data
def setup_fonts():
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    chinese_fonts = ['Microsoft YaHei', 'SimHei', 'KaiTi', 'FangSong']
    available_chinese = [font for font in chinese_fonts if font in available_fonts]
    
    if available_chinese:
        plt.rcParams['font.sans-serif'] = available_chinese + ['DejaVu Sans']
    else:
        plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS']
    
    plt.rcParams['axes.unicode_minus'] = False
    plt.rcParams['font.family'] = ['Times New Roman', 'serif']

setup_fonts()

# 创建输出目录
OUTPUT_DIR = Path("司法比赛用图")
OUTPUT_DIR.mkdir(exist_ok=True)

class AIAnalyzer:
    """AI分析器 - 使用阿里云API进行智能分析"""
    
    def __init__(self, api_key="sk-399bbe8ede3a4624881931c334bc5c13"):
        self.api_key = api_key
        self.base_url = "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation"
        
    def extract_case_info(self, case_description):
        """从案例描述中提取关键信息"""
        prompt = f"""
        请从以下案例描述中提取关键信息，并以JSON格式返回：

        案例描述：{case_description}

        请提取以下信息：
        1. 事件类型
        2. 违法主体
        3. 事发时间
        4. 事发地点（详细地址）
        5. 污染物类型
        6. 污染物数量
        7. 倾倒次数
        8. 估计的经纬度坐标（基于地址推测）
        9. 地形特征（基于地址推测）
        10. 人口密度等级（高/中/低）

        返回格式示例：
        {{
            "event_type": "非法倾倒工业废品",
            "company": "金属制品有限公司",
            "time": "2025年1月6日17时34分",
            "location": "扬州市邗江区竹西街道",
            "pollutant_type": "废酸",
            "pollutant_amount": 200,
            "dump_count": 9,
            "latitude": 32.4037,
            "longitude": 119.4218,
            "terrain": "平原",
            "population_density": "高"
        }}
        """
        
        return self._call_ai_api(prompt)
    
    def analyze_pollution_impact(self, case_info):
        """分析污染影响"""
        prompt = f"""
        基于以下案例信息，请分析污染对五个方面的具体危害，分三个时间阶段：

        案例信息：{json.dumps(case_info, ensure_ascii=False, indent=2)}

        请分析以下五个方面的危害：
        1. 土壤污染
        2. 水体污染  
        3. 生态系统影响
        4. 人体健康影响
        5. 设施安全影响

        时间阶段：
        - 即时爆发期（前30天）
        - 持续扩散期（前1年）
        - 长期修复期（前10年）

        请对每个阶段的每个方面给出：
        - 具体危害描述
        - 严重程度评级（1-10分）
        - 影响范围（平方公里）
        - 关键指标数值

        返回JSON格式，结构如下：
        {{
            "immediate_stage": {{
                "soil": {{"description": "...", "severity": 8, "area": 2.5, "indicators": {{"pH": "2.1", "heavy_metals": "超标5倍"}}}},
                "water": {{...}},
                "ecology": {{...}},
                "health": {{...}},
                "facilities": {{...}}
            }},
            "extended_stage": {{...}},
            "long_term_stage": {{...}}
        }}
        """
        
        return self._call_ai_api(prompt)
    
    def calculate_litigation_costs(self, case_info, impact_analysis):
        """计算诉讼费用"""
        prompt = f"""
        基于案例信息和污染影响分析，计算总体诉讼标的额和相关费用：

        案例信息：{json.dumps(case_info, ensure_ascii=False, indent=2)}
        
        影响分析：{json.dumps(impact_analysis, ensure_ascii=False, indent=2)}

        请计算以下费用项目：
        1. 环境修复费用
        2. 生态损失赔偿
        3. 应急处置费用
        4. 监测费用
        5. 行政处罚金额
        6. 民事赔偿金额
        7. 律师费及诉讼费

        返回JSON格式：
        {{
            "total_amount": 15800000,
            "breakdown": {{
                "environmental_restoration": 8500000,
                "ecological_compensation": 3200000,
                "emergency_response": 1200000,
                "monitoring_costs": 800000,
                "administrative_penalty": 1500000,
                "civil_compensation": 400000,
                "legal_fees": 200000
            }},
            "calculation_basis": {{
                "restoration_area": "25.5平方公里",
                "restoration_period": "10年",
                "unit_cost": "33.3万元/平方公里/年"
            }}
        }}
        """
        
        return self._call_ai_api(prompt)
    
    def _call_ai_api(self, prompt):
        """调用阿里云API"""
        headers = {
            'Authorization': f'Bearer {self.api_key}',
            'Content-Type': 'application/json'
        }
        
        data = {
            'model': 'qwen-turbo',
            'input': {
                'prompt': prompt
            },
            'parameters': {
                'temperature': 0.3,
                'max_tokens': 2000
            }
        }
        
        try:
            response = requests.post(self.base_url, headers=headers, json=data)
            if response.status_code == 200:
                result = response.json()
                output_text = result['output']['text']
                
                # 尝试提取JSON部分
                json_match = re.search(r'\{.*\}', output_text, re.DOTALL)
                if json_match:
                    return json.loads(json_match.group())
                else:
                    return {"error": "无法解析AI返回的JSON格式"}
            else:
                return {"error": f"API调用失败: {response.status_code}"}
        except Exception as e:
            return {"error": f"API调用异常: {str(e)}"}

class PollutionVisualizer:
    """污染可视化器 - 基于AI分析结果生成图像"""
    
    def __init__(self):
        self.time_stages = {
            "immediate_stage": {"days": 30, "label": "即时爆发期"},
            "extended_stage": {"days": 365, "label": "持续扩散期"},
            "long_term_stage": {"days": 3650, "label": "长期修复期"}
        }
    
    def create_pollution_maps(self, case_info, impact_analysis):
        """基于AI分析结果创建污染图"""
        figures = {}
        
        for stage_name, stage_data in impact_analysis.items():
            if stage_name in self.time_stages:
                fig = self._create_single_stage_map(
                    case_info, stage_data, stage_name
                )
                figures[stage_name] = fig
                
                # 保存图片
                save_path = OUTPUT_DIR / f"{self.time_stages[stage_name]['label']}_污染扩散图.png"
                fig.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        
        return figures
    
    def _create_single_stage_map(self, case_info, stage_data, stage_name):
        """创建单个阶段的污染图"""
        fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
        
        # 基础地理范围
        lat = case_info.get('latitude', 32.4037)
        lon = case_info.get('longitude', 119.4218)
        
        # 创建网格
        extent = 0.05  # 地理范围
        x = np.linspace(lon - extent, lon + extent, 100)
        y = np.linspace(lat - extent, lat + extent, 100)
        X, Y = np.meshgrid(x, y)
        
        # 基于AI分析结果计算污染浓度
        total_severity = sum([data.get('severity', 5) for data in stage_data.values()])
        max_area = max([data.get('area', 1) for data in stage_data.values()])
        
        # 生成现实感的污染扩散模式
        Z = self._generate_realistic_pollution_field(X, Y, lon, lat, total_severity, max_area)
        
        # 专业颜色方案
        colors = ['#0066CC', '#00CCFF', '#66FF00', '#FFFF00', '#FFAA00', 
                 '#FF6600', '#FF3300', '#CC0000', '#990099']
        cmap = mcolors.LinearSegmentedColormap.from_list('pollution', colors, N=256)
        
        # 绘制污染区域
        levels = np.linspace(0, np.max(Z), 30)
        contourf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.8)
        
        # 关键等高线
        critical_levels = [np.max(Z) * p for p in [0.2, 0.4, 0.6, 0.8]]
        contour = ax.contour(X, Y, Z, levels=critical_levels, colors=['white'], 
                           linewidths=[1, 1.5, 2, 2.5], alpha=0.9)
        ax.clabel(contour, inline=True, fontsize=10, fmt='%.2f')
        
        # 污染源标记
        ax.plot(lon, lat, 'ko', markersize=15, markerfacecolor='red', 
                markeredgecolor='white', markeredgewidth=3, label='污染源位置')
        
        # 图例和标题
        stage_label = self.time_stages[stage_name]['label']
        ax.set_title(f'{stage_label}\n{case_info.get("location", "污染地点")}污染扩散分析', 
                    fontsize=18, fontweight='bold', pad=20)
        
        # 坐标轴
        ax.set_xlabel('经度 (°E)', fontsize=14)
        ax.set_ylabel('纬度 (°N)', fontsize=14)
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # 颜色条
        cbar = plt.colorbar(contourf, ax=ax, shrink=0.6, aspect=20)
        cbar.set_label('污染浓度指数', fontsize=14)
        
        # 统计信息
        stats_text = (f'最高严重程度: {total_severity:.1f}/50\n'
                     f'最大影响面积: {max_area:.1f} km²\n'
                     f'主要污染物: {case_info.get("pollutant_type", "化学废料")}')
        
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, fontsize=11,
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.9))
        
        plt.tight_layout()
        return fig
    
    def _generate_realistic_pollution_field(self, X, Y, source_lon, source_lat, 
                                          severity, max_area):
        """生成现实感的污染场"""
        # 距离计算
        distance = np.sqrt((X - source_lon)**2 + (Y - source_lat)**2)
        
        # 基础高斯分布
        sigma = max_area * 0.001  # 转换为度数
        base_field = severity * np.exp(-distance**2 / (2 * sigma**2))
        
        # 添加方向性扩散（模拟风向和水流）
        wind_direction = np.pi / 4  # 东北方向
        wind_effect = 1 + 0.3 * np.cos(np.arctan2(Y - source_lat, X - source_lon) - wind_direction)
        
        # 地形影响（随机噪声模拟复杂地形）
        terrain_noise = 0.2 * np.random.random(X.shape)
        
        # 河流影响（假设有河流经过）
        river_effect = np.exp(-((Y - source_lat) * 100)**2) * 0.5
        
        pollution_field = base_field * wind_effect * (1 + terrain_noise + river_effect)
        
        return pollution_field

def render_page_1():
    """页面1：智能体分析入口"""
    st.markdown("""
    <div style='text-align: center; padding: 2rem 0;'>
        <h1 style='color: #1f4e79; font-size: 3rem; margin-bottom: 0.5rem;'>⚖️ 司法行政智能体应用系统</h1>
        <p style='color: #666; font-size: 1.2rem; margin-bottom: 2rem;'>Environmental Legal AI Analysis System</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 案例输入区域
    st.markdown("### 📝 案例描述输入")
    st.markdown("请输入完整的环境污染案例描述，系统将自动解析并进行智能分析。")
    
    # 默认示例
    default_case = """扬州"1.06"污染环境案2025年1月6日17时34分，扬州市邗江区竹西街道一辆槽罐车发生废酸泄漏。经勘查，涉事车辆装载约30吨不锈钢酸洗废酸，来自某金属制品有限公司，此公司共计非法倾倒废酸达9车次，总量超200余吨。"""
    
    case_description = st.text_area(
        "案例描述",
        value=default_case,
        height=150,
        help="请描述污染事件的时间、地点、污染物类型、数量等关键信息"
    )
    
    # 分析按钮
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🚀 开始智能分析", type="primary", use_container_width=True):
            if case_description.strip():
                st.session_state.case_description = case_description
                st.session_state.current_page = 'analyzing'
                st.rerun()
            else:
                st.error("请输入案例描述")
    
    # 功能介绍
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div style='text-align: center; padding: 1rem; border: 1px solid #ddd; border-radius: 10px; background: #f8f9fa;'>
            <h4 style='color: #1f4e79;'>🔍 前期分析</h4>
            <p>AI智能解析案例信息，评估五个维度的污染危害程度</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("""
        <div style='text-align: center; padding: 1rem; border: 1px solid #ddd; border-radius: 10px; background: #f8f9fa;'>
            <h4 style='color: #1f4e79;'>🗺️ 中期可视化</h4>
            <p>生成三个时间阶段的污染扩散范围图</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown("""
        <div style='text-align: center; padding: 1rem; border: 1px solid #ddd; border-radius: 10px; background: #f8f9fa;'>
            <h4 style='color: #1f4e79;'>💰 后期计算</h4>
            <p>计算诉讼标的额和各项修复费用</p>
        </div>
        """, unsafe_allow_html=True)

def render_analyzing_page():
    """分析进行中页面"""
    st.markdown("# 🔄 智能分析进行中...")
    
    # 进度条动画
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    # 初始化AI分析器
    analyzer = AIAnalyzer()
    
    try:
        # 步骤1：提取案例信息
        status_text.text("📊 正在解析案例信息...")
        progress_bar.progress(20)
        time.sleep(1)
        
        case_info = analyzer.extract_case_info(st.session_state.case_description)
        if "error" in case_info:
            st.error(f"案例信息提取失败: {case_info['error']}")
            return
        
        st.session_state.case_info = case_info
        
        # 步骤2：分析污染影响
        status_text.text("🧠 正在分析污染影响...")
        progress_bar.progress(50)
        time.sleep(2)
        
        impact_analysis = analyzer.analyze_pollution_impact(case_info)
        if "error" in impact_analysis:
            st.error(f"污染影响分析失败: {impact_analysis['error']}")
            return
        
        st.session_state.impact_analysis = impact_analysis
        
        # 步骤3：生成可视化图像
        status_text.text("🎨 正在生成污染扩散图...")
        progress_bar.progress(75)
        time.sleep(2)
        
        visualizer = PollutionVisualizer()
        figures = visualizer.create_pollution_maps(case_info, impact_analysis)
        st.session_state.figures = figures
        
        # 步骤4：计算诉讼费用
        status_text.text("💰 正在计算诉讼费用...")
        progress_bar.progress(90)
        time.sleep(1)
        
        litigation_costs = analyzer.calculate_litigation_costs(case_info, impact_analysis)
        if "error" in litigation_costs:
            st.error(f"诉讼费用计算失败: {litigation_costs['error']}")
            return
        
        st.session_state.litigation_costs = litigation_costs
        
        # 完成
        progress_bar.progress(100)
        status_text.text("✅ 分析完成！正在跳转到结果页面...")
        time.sleep(1)
        
        st.session_state.current_page = 'results'
        st.rerun()
        
    except Exception as e:
        st.error(f"分析过程中发生错误: {str(e)}")
        if st.button("返回首页"):
            st.session_state.current_page = 'input'
            st.rerun()

def render_results_page():
    """结果页面 - 三个子页面切换"""
    # 顶部导航
    st.markdown("""
    <div style='background: #1f4e79; padding: 1rem; margin-bottom: 2rem; border-radius: 10px;'>
        <h2 style='color: white; text-align: center; margin: 0;'>📊 分析结果</h2>
    </div>
    """, unsafe_allow_html=True)
    
    # 子页面选择
    tab1, tab2, tab3 = st.tabs(["📋 前期分析报告", "🗺️ 中期污染可视化", "💰 后期费用计算"])
    
    with tab1:
        render_analysis_report()
    
    with tab2:
        render_visualization_results()
    
    with tab3:
        render_cost_calculation()
    
    # 返回首页按钮
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🏠 开始新的案例分析", type="primary", use_container_width=True):
            # 清除session state
            for key in ['case_description', 'case_info', 'impact_analysis', 'figures', 'litigation_costs']:
                if key in st.session_state:
                    del st.session_state[key]
            st.session_state.current_page = 'input'
            st.rerun()

def render_analysis_report():
    """前期分析报告"""
    if 'case_info' not in st.session_state or 'impact_analysis' not in st.session_state:
        st.error("分析数据缺失")
        return
    
    case_info = st.session_state.case_info
    impact_analysis = st.session_state.impact_analysis
    
    # 案例基本信息
    st.markdown("### 📋 案例基本信息")
    
    col1, col2 = st.columns(2)
    with col1:
        st.info(f"""
        **事件类型**: {case_info.get('event_type', 'N/A')}
        
        **违法主体**: {case_info.get('company', 'N/A')}
        
        **事发时间**: {case_info.get('time', 'N/A')}
        
        **事发地点**: {case_info.get('location', 'N/A')}
        """)
    
    with col2:
        st.warning(f"""
        **污染物类型**: {case_info.get('pollutant_type', 'N/A')}
        
        **污染物总量**: {case_info.get('pollutant_amount', 'N/A')} 吨
        
        **倾倒次数**: {case_info.get('dump_count', 'N/A')} 次
        
        **地理坐标**: {case_info.get('latitude', 'N/A')}, {case_info.get('longitude', 'N/A')}
        """)
    
    # 五个维度的影响分析
    st.markdown("### 🔬 五维度污染影响分析")
    
    dimensions = {
        'soil': '🌱 土壤污染',
        'water': '💧 水体污染',
        'ecology': '🌿 生态系统',
        'health': '🏥 人体健康',
        'facilities': '🏗️ 设施安全'
    }
    
    for stage_name, stage_data in impact_analysis.items():
        stage_label = {
            'immediate_stage': '⚡ 即时爆发期 (0-30天)',
            'extended_stage': '⏳ 持续扩散期 (0-1年)',
            'long_term_stage': '🔄 长期修复期 (0-10年)'
        }.get(stage_name, stage_name)
        
        with st.expander(stage_label, expanded=True):
            cols = st.columns(len(dimensions))
            
            for i, (dim_key, dim_name) in enumerate(dimensions.items()):
                with cols[i]:
                    dim_data = stage_data.get(dim_key, {})
                    severity = dim_data.get('severity', 0)
                    area = dim_data.get('area', 0)
                    description = dim_data.get('description', '暂无数据')
                    
                    # 颜色根据严重程度
                    if severity >= 8:
                        color = "#d32f2f"  # 红色
                    elif severity >= 6:
                        color = "#f57c00"  # 橙色
                    elif severity >= 4:
                        color = "#fbc02d"  # 黄色
                    else:
                        color = "#388e3c"  # 绿色
                    
                    st.markdown(f"""
                    <div style='background: {color}; color: white; padding: 1rem; border-radius: 10px; text-align: center;'>
                        <h4 style='margin: 0; color: white;'>{dim_name}</h4>
                        <p style='font-size: 1.5rem; margin: 0.5rem 0; color: white;'>{severity}/10</p>
                        <p style='margin: 0; color: white;'>{area} km²</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    st.caption(description)

def render_visualization_results():
    """中期污染可视化结果"""
    if 'figures' not in st.session_state:
        st.error("可视化数据缺失")
        return
    
    st.markdown("### 🗺️ 污染扩散可视化分析")
    st.markdown("以下是基于AI分析结果生成的三个时间阶段污染扩散图：")
    
    figures = st.session_state.figures
    
    # 显示三个阶段的图像
    stage_names = ['immediate_stage', 'extended_stage', 'long_term_stage']
    stage_labels = ['即时爆发期', '持续扩散期', '长期修复期']
    
    for stage, label in zip(stage_names, stage_labels):
        if stage in figures:
            st.markdown(f"#### {label}")
            st.pyplot(figures[stage])
            
            # 图像下载
            img_path = OUTPUT_DIR / f"{label}_污染扩散图.png"
            if img_path.exists():
                with open(img_path, "rb") as file:
                    st.download_button(
                        label=f"下载 {label} 图像",
                        data=file,
                        file_name=f"{label}_污染扩散图.png",
                        mime="image/png"
                    )
        else:
            st.warning(f"{label} 图像生成失败")

def render_cost_calculation():
    """后期费用计算"""
    if 'litigation_costs' not in st.session_state:
        st.error("费用计算数据缺失")
        return
    
    costs = st.session_state.litigation_costs
    
    st.markdown("### 💰 诉讼费用计算结果")
    
    # 总费用显示
    total_amount = costs.get('total_amount', 0)
    st.markdown(f"""
    <div style='background: #1f4e79; color: white; padding: 2rem; border-radius: 15px; text-align: center; margin-bottom: 2rem;'>
        <h2 style='color: white; margin: 0;'>总诉讼标的额</h2>
        <h1 style='color: #ffd700; font-size: 3rem; margin: 1rem 0;'>¥ {total_amount:,}</h1>
        <p style='color: white; margin: 0;'>({total_amount/10000:.1f} 万元)</p>
    </div>
    """, unsafe_allow_html=True)
    
    # 费用分解
    st.markdown("#### 📊 费用构成明细")
    
    breakdown = costs.get('breakdown', {})
    
    cost_items = {
        'environmental_restoration': '🌍 环境修复费用',
        'ecological_compensation': '🌿 生态损失赔偿',
        'emergency_response': '🚨 应急处置费用',
        'monitoring_costs': '🔬 监测费用',
        'administrative_penalty': '⚖️ 行政处罚金额',
        'civil_compensation': '👥 民事赔偿金额',
        'legal_fees': '📋 律师费及诉讼费'
    }
    
    for key, name in cost_items.items():
        amount = breakdown.get(key, 0)
        percentage = (amount / total_amount * 100) if total_amount > 0 else 0
        
        st.markdown(f"""
        <div style='background: #f5f5f5; padding: 1rem; margin: 0.5rem 0; border-radius: 10px; border-left: 5px solid #1f4e79;'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <span style='font-weight: bold;'>{name}</span>
                <span style='color: #1f4e79; font-weight: bold;'>¥ {amount:,} ({percentage:.1f}%)</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
    
    # 计算依据
    st.markdown("#### 📋 计算依据")
    basis = costs.get('calculation_basis', {})
    
    st.info(f"""
    **修复面积**: {basis.get('restoration_area', 'N/A')}
    
    **修复周期**: {basis.get('restoration_period', 'N/A')}
    
    **单位成本**: {basis.get('unit_cost', 'N/A')}
    
    **计算依据**: 根据《环境保护法》、《土壤污染防治法》等相关法律法规，结合当地环境修复市场价格和生态损失评估标准进行计算。
    """)

def main():
    """主函数"""
    # 初始化session state
    if 'current_page' not in st.session_state:
        st.session_state.current_page = 'input'
    
    # 左上角返回按钮
    if st.session_state.current_page != 'input':
        col1, col2 = st.columns([1, 10])
        with col1:
            if st.button("← 返回"):
                st.session_state.current_page = 'input'
                st.rerun()
    
    # 页面路由
    if st.session_state.current_page == 'input':
        render_page_1()
    elif st.session_state.current_page == 'analyzing':
        render_analyzing_page()
    elif st.session_state.current_page == 'results':
        render_results_page()

if __name__ == "__main__":
    main()