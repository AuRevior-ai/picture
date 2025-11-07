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
    """设置中文字体"""
    # 尝试多种中文字体
    chinese_fonts = ['SimHei', 'Microsoft YaHei', 'KaiTi', 'FangSong', 'STSong']
    
    # 获取可用字体
    available_fonts = [f.name for f in fm.fontManager.ttflist]
    
    # 找到可用的中文字体
    for font in chinese_fonts:
        if font in available_fonts:
            plt.rcParams['font.sans-serif'] = [font] + plt.rcParams['font.sans-serif']
            break
    
    # 设置负号显示
    plt.rcParams['axes.unicode_minus'] = False
    
    return True

# 初始化字体
setup_fonts()

# 创建输出目录
OUTPUT_DIR = Path("司法比赛用图")
OUTPUT_DIR.mkdir(exist_ok=True)

class HistoryManager:
    """历史案例管理器"""
    
    def __init__(self):
        self.history_file = OUTPUT_DIR / "case_history.json"
    
    def save_case(self, case_description, case_info, impact_analysis, litigation_costs):
        """保存案例到历史记录"""
        try:
            # 生成案例ID
            case_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # 构建案例数据
            case_data = {
                "id": case_id,
                "timestamp": datetime.now().isoformat(),
                "case_description": case_description,
                "case_info": case_info,
                "impact_analysis": impact_analysis,
                "litigation_costs": litigation_costs,
                "summary": {
                    "location": case_info.get('location', '未知地点'),
                    "pollutant_type": case_info.get('pollutant_type', '未知污染物'),
                    "pollutant_amount": case_info.get('pollutant_amount', 0),
                    "total_cost": litigation_costs.get('total_amount', 0)
                }
            }
            
            # 读取现有历史记录
            history = self.load_history()
            
            # 添加新案例到开头
            history.insert(0, case_data)
            
            # 只保留最近20个案例
            history = history[:20]
            
            # 保存到文件
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
            
            return True
            
        except Exception as e:
            st.error(f"保存案例失败: {str(e)}")
            return False
    
    def load_history(self):
        """加载历史记录"""
        try:
            if self.history_file.exists():
                with open(self.history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            return []
        except Exception:
            return []
    
    def delete_case(self, case_id):
        """删除指定案例"""
        try:
            history = self.load_history()
            history = [case for case in history if case.get('id') != case_id]
            
            with open(self.history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, ensure_ascii=False, indent=2)
            
            return True
        except Exception:
            return False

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
        """计算诉讼费用 - 基于实际数据动态计算"""
        # 首先尝试AI计算
        prompt = f"""
        基于案例信息和污染影响分析，计算总体诉讼标的额和相关费用：

        案例信息：{json.dumps(case_info, ensure_ascii=False, indent=2)}
        
        影响分析：{json.dumps(impact_analysis, ensure_ascii=False, indent=2)}

        请根据实际情况计算以下费用项目，每个案例的数值应该不同：
        1. 环境修复费用（基于污染物类型和数量）
        2. 生态损失赔偿（基于影响面积和严重程度）
        3. 应急处置费用（基于处置难度）
        4. 监测费用（基于监测周期和范围）
        5. 行政处罚金额（基于违法程度）
        6. 民事赔偿金额（基于损害后果）
        7. 律师费及诉讼费（基于案件复杂度）

        返回JSON格式，包含详细计算信息：
        {{
            "total_amount": [根据实际情况计算的总额],
            "breakdown": {{
                "environmental_restoration": [具体金额],
                "ecological_compensation": [具体金额],
                "emergency_response": [具体金额],
                "monitoring_costs": [具体金额], 
                "administrative_penalty": [具体金额],
                "civil_compensation": [具体金额],
                "legal_fees": [具体金额]
            }},
            "detailed_calculations": {{
                "environmental_restoration": {{
                    "formula": "污染量×单价×修复系数",
                    "factors": "污染物类型、土壤性质、修复难度",
                    "legal_basis": "《环境保护法》相关条款"
                }}
            }},
            "calculation_basis": {{
                "pollutant_amount": "{case_info.get('pollutant_amount', 0)}吨",
                "affected_area": "基于AI分析结果",
                "restoration_period": "根据污染程度确定"
            }}
        }}
        """
        
        ai_result = self._call_ai_api(prompt)
        
        # 如果AI计算失败，使用本地算法
        if "error" in ai_result:
            return self._calculate_costs_locally(case_info, impact_analysis)
        
        return ai_result
    
    def _calculate_costs_locally(self, case_info, impact_analysis):
        """本地费用计算算法"""
        # 提取关键参数
        pollutant_amount = float(case_info.get('pollutant_amount', 30))
        pollutant_type = case_info.get('pollutant_type', '废酸')
        
        # 计算总严重程度和影响面积
        total_severity = 0
        total_area = 0
        
        for stage_data in impact_analysis.values():
            if isinstance(stage_data, dict):
                for dim_data in stage_data.values():
                    if isinstance(dim_data, dict):
                        total_severity += dim_data.get('severity', 0)
                        total_area += dim_data.get('area', 0)
        
        # 基础费用计算（每吨污染物基础费用）
        if '酸' in pollutant_type:
            base_cost_per_ton = 120000  # 酸性污染物处理费用高
        elif '重金属' in pollutant_type:
            base_cost_per_ton = 150000
        else:
            base_cost_per_ton = 80000
        
        base_cost = pollutant_amount * base_cost_per_ton
        
        # 严重程度调整系数
        severity_factor = max(1.0, total_severity / 100.0)
        area_factor = max(1.0, total_area / 50.0)
        
        # 各项费用计算
        env_restoration = base_cost * 0.45 * severity_factor
        eco_compensation = base_cost * 0.25 * area_factor
        emergency_response = base_cost * 0.12
        monitoring_costs = base_cost * 0.08 * area_factor
        admin_penalty = base_cost * 0.06 * pollutant_amount / 30  # 基于倾倒量
        civil_compensation = base_cost * 0.03
        legal_fees = base_cost * 0.01
        
        total_amount = (env_restoration + eco_compensation + emergency_response + 
                       monitoring_costs + admin_penalty + civil_compensation + legal_fees)
        
        # 构建详细计算信息
        detailed_calculations = {
            'environmental_restoration': {
                'formula': f'{pollutant_amount}吨 × {base_cost_per_ton:,}元/吨 × 45% × {severity_factor:.2f}',
                'factors': f'污染物类型({pollutant_type})、严重程度系数({severity_factor:.2f})',
                'legal_basis': '《环境保护法》第64条，污染环境罪处罚标准'
            },
            'ecological_compensation': {
                'formula': f'{pollutant_amount}吨 × {base_cost_per_ton:,}元/吨 × 25% × {area_factor:.2f}',
                'factors': f'影响面积({total_area:.1f}km²)、面积系数({area_factor:.2f})',
                'legal_basis': '《生态环境损害赔偿制度改革方案》相关规定'
            },
            'emergency_response': {
                'formula': f'{pollutant_amount}吨 × {base_cost_per_ton:,}元/吨 × 12%',
                'factors': '应急处置标准费用，包括人员设备调用',
                'legal_basis': '《突发环境事件应急管理办法》费用标准'
            }
        }
        
        return {
            'total_amount': int(total_amount),
            'breakdown': {
                'environmental_restoration': int(env_restoration),
                'ecological_compensation': int(eco_compensation), 
                'emergency_response': int(emergency_response),
                'monitoring_costs': int(monitoring_costs),
                'administrative_penalty': int(admin_penalty),
                'civil_compensation': int(civil_compensation),
                'legal_fees': int(legal_fees)
            },
            'detailed_calculations': detailed_calculations,
            'calculation_basis': {
                'pollutant_amount': f'{pollutant_amount}吨',
                'base_cost_per_ton': f'{base_cost_per_ton:,}元/吨',
                'severity_factor': f'{severity_factor:.2f}',
                'area_factor': f'{area_factor:.2f}'
            }
        }
    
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
        
        # 增强污染区域的可见性
        if np.max(Z) > 0:
            # 对于轻微污染，放大对比度
            if total_severity < 20:
                Z = Z ** 0.7  # 降低指数使低值区域更突出
            # 确保最小污染值有一定可见性
            Z = Z + np.max(Z) * 0.1
        
        # 更鲜明的污染颜色方案 - 蓝到红渐变
        colors = ['#E3F2FD', '#BBDEFB', '#90CAF9', '#64B5F6', '#42A5F5',
                 '#FFEB3B', '#FFC107', '#FF9800', '#FF5722', '#F44336', '#E91E63']
        cmap = mcolors.LinearSegmentedColormap.from_list('pollution', colors, N=256)
        
        # 绘制污染区域 - 使用更多等高线突出污染区
        z_max = np.max(Z)
        if z_max > 0:
            # 非线性等高线分布，让污染区域更突出
            levels_low = np.linspace(0, z_max * 0.3, 10)  # 低值区域密集
            levels_high = np.linspace(z_max * 0.3, z_max, 20)  # 高值区域更密集
            levels = np.concatenate([levels_low, levels_high[1:]])
        else:
            levels = np.linspace(0, 1, 30)
        
        contourf = ax.contourf(X, Y, Z, levels=levels, cmap=cmap, alpha=0.9)
        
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
    
    # 顶部功能选择
    col1, col2 = st.columns([3, 1])
    
    with col2:
        if st.button("📚 历史案例", use_container_width=True):
            st.session_state.current_page = 'history'
            st.rerun()
    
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
        status_text.text("✅ 分析完成！正在保存案例...")
        
        # 保存到历史记录
        history_manager = HistoryManager()
        save_success = history_manager.save_case(
            st.session_state.case_description,
            case_info,
            impact_analysis,
            litigation_costs
        )
        
        if save_success:
            status_text.text("✅ 分析完成！案例已保存，正在跳转到结果页面...")
        else:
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
    detailed_calculations = costs.get('detailed_calculations', {})
    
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
        
        # 主要费用显示 - 修复颜色对比度
        st.markdown(f"""
        <div style='background: #ffffff; padding: 1.2rem; margin: 0.8rem 0; border-radius: 12px; border: 1px solid #e0e0e0; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
            <div style='display: flex; justify-content: space-between; align-items: center;'>
                <span style='color: #2c3e50; font-weight: bold; font-size: 1.1rem;'>{name}</span>
                <span style='color: #1f4e79; font-weight: bold; font-size: 1.1rem;'>¥ {amount:,}</span>
            </div>
            <div style='margin-top: 0.5rem;'>
                <span style='color: #7f8c8d; font-size: 0.9rem;'>占比: {percentage:.1f}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # 详细计算折叠展示
        detail_info = detailed_calculations.get(key, {})
        if detail_info:
            with st.expander(f"📋 {name} - 详细计算"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("**🧮 计算公式**")
                    st.code(detail_info.get('formula', '暂无数据'))
                    
                    st.markdown("**🔍 考虑因素**")
                    st.write(detail_info.get('factors', '暂无数据'))
                
                with col2:
                    st.markdown("**📋 法律依据**")
                    st.write(detail_info.get('legal_basis', '暂无数据'))
                    
                    st.markdown("**💰 计算结果**")
                    st.success(f"¥ {amount:,} ({percentage:.1f}%)")
        else:
            # 如果没有详细信息，提供基础信息
            with st.expander(f"📋 {name} - 详细计算"):
                st.info("详细计算信息将根据案例具体情况生成")
                st.markdown(f"**💰 当前金额**: ¥ {amount:,} ({percentage:.1f}%)")
    
    # 计算依据
    st.markdown("#### 📋 计算依据")
    basis = costs.get('calculation_basis', {})
    
    st.info(f"""
    **修复面积**: {basis.get('restoration_area', 'N/A')}
    
    **修复周期**: {basis.get('restoration_period', 'N/A')}
    
    **单位成本**: {basis.get('unit_cost', 'N/A')}
    
            **计算依据**: 根据《环境保护法》、《土壤污染防治法》等相关法律法规，结合当地环境修复市场价格和生态损失评估标准进行计算。
    """)

def render_history_page():
    """历史案例页面"""
    st.markdown("""
    <div style='background: #1f4e79; padding: 1.5rem; margin-bottom: 2rem; border-radius: 10px;'>
        <h2 style='color: white; text-align: center; margin: 0;'>📚 历史案例管理</h2>
    </div>
    """, unsafe_allow_html=True)
    
    history_manager = HistoryManager()
    history = history_manager.load_history()
    
    if not history:
        st.info("暂无历史案例，请先进行案例分析。")
        if st.button("🏠 返回首页"):
            st.session_state.current_page = 'input'
            st.rerun()
        return
    
    # 案例列表
    st.markdown(f"### 📋 案例列表 (共 {len(history)} 个)")
    
    for i, case in enumerate(history):
        summary = case.get("summary", {})
        timestamp = datetime.fromisoformat(case["timestamp"]).strftime("%Y-%m-%d %H:%M")
        
        with st.container():
            col1, col2, col3, col4 = st.columns([3, 2, 2, 1])
            
            with col1:
                st.markdown(f"""
                **{summary.get('location', '未知地点')}**  
                污染物: {summary.get('pollutant_type', '未知')} ({summary.get('pollutant_amount', 0)}吨)
                """)
            
            with col2:
                total_cost = summary.get('total_cost', 0)
                st.markdown(f"""
                **总费用**: ¥{total_cost:,}  
                **分析时间**: {timestamp}
                """)
            
            with col3:
                if st.button(f"📊 查看分析", key=f"view_{case['id']}"):
                    # 加载案例到session state
                    st.session_state.case_description = case['case_description']
                    st.session_state.case_info = case['case_info']
                    st.session_state.impact_analysis = case['impact_analysis']
                    st.session_state.litigation_costs = case['litigation_costs']
                    # 重新生成图像
                    visualizer = PollutionVisualizer()
                    figures = visualizer.create_pollution_maps(case['case_info'], case['impact_analysis'])
                    st.session_state.figures = figures
                    st.session_state.current_page = 'results'
                    st.rerun()
            
            with col4:
                if st.button(f"🗑️", key=f"delete_{case['id']}", help="删除案例"):
                    if history_manager.delete_case(case['id']):
                        st.success("案例已删除")
                        time.sleep(1)
                        st.rerun()
        
        st.divider()
    
    # 返回首页按钮
    if st.button("🏠 返回首页", type="primary", use_container_width=True):
        st.session_state.current_page = 'input'
        st.rerun()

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
    elif st.session_state.current_page == 'history':
        render_history_page()

if __name__ == "__main__":
    main()