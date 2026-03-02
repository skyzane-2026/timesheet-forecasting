# dashboard/app.py
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path
import json

# 设置页面配置
st.set_page_config(
    page_title="工时预测看板",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📊 研发工时预测与资源规划看板")
st.markdown("---")

# 路径定义
PROJECT_ROOT = Path(__file__).parent.parent
PREDICT_FILE = PROJECT_ROOT / "predict" / "future_prediction.csv"
STATS_FILE = PROJECT_ROOT / "predict" / "prediction_stats.json"

if not PREDICT_FILE.exists():
    st.error("❌ 未找到预测结果文件，请先运行预测脚本。")
    st.stop()

@st.cache_data
def load_data():
    df = pd.read_csv(PREDICT_FILE)
    df['week_start'] = pd.to_datetime(df['week_start'])
    df['月份'] = df['week_start'].dt.to_period('M').astype(str)
    return df

df = load_data()

# 加载统计信息
stats = {}
if STATS_FILE.exists():
    with open(STATS_FILE, 'r', encoding='utf-8') as f:
        stats = json.load(f)

# 侧边栏筛选
st.sidebar.header("🔍 筛选条件")
departments = sorted(df['三级部门'].unique())
selected_dept = st.sidebar.selectbox("选择部门", ["全部"] + departments)
months = sorted(df['月份'].unique())
selected_month = st.sidebar.selectbox("选择月份", ["全部"] + months)

# 数据筛选
filtered = df.copy()
if selected_dept != "全部":
    filtered = filtered[filtered['三级部门'] == selected_dept]
if selected_month != "全部":
    filtered = filtered[filtered['月份'] == selected_month]
filtered = filtered.sort_values('week_start')

# 指标卡片
st.subheader("📈 总体指标")
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("预测总工时", f"{filtered['预测工时'].sum():,.0f} 小时")
with col2:
    st.metric("可用总工时", f"{filtered['可用工时'].sum():,.0f} 小时")
with col3:
    balance = filtered['富余/空缺'].sum()
    st.metric("资源平衡", f"{balance:+,.0f} 小时", delta=f"{balance/40:.1f} 人周")

st.markdown("---")

# 图表
col_chart1, col_chart2 = st.columns(2)
with col_chart1:
    st.subheader("📉 每周工时对比")
    fig1 = px.line(filtered, x='week_start', y=['预测工时', '可用工时'],
                   markers=True, color_discrete_map={'预测工时': '#1f77b4', '可用工时': '#ff7f0e'})
    st.plotly_chart(fig1, use_container_width=True)

with col_chart2:
    st.subheader("📊 每周资源状态")
    fig2 = px.bar(filtered, x='week_start', y='富余/空缺', color='状态',
                   color_discrete_map={'严重空缺': '#d62728', '平衡': '#2ca02c', '富余': '#1f77b4'})
    fig2.add_hline(y=0, line_dash="dash", line_color="gray")
    st.plotly_chart(fig2, use_container_width=True)

# 详细数据表格
st.subheader("📋 详细周数据")
st.dataframe(filtered.rename(columns={'week_start': '周开始', '三级部门': '部门'}),
             use_container_width=True, hide_index=True)

# 下载按钮
csv = filtered.to_csv(index=False).encode('utf-8')
st.download_button("📥 下载数据", csv, f"filtered_data.csv", "text/csv")

# ========== 各阶段平均预测工时详情 ==========
with st.expander("📈 各阶段平均预测工时详情"):
    if stats and '各阶段平均工时' in stats:
        stage_df = pd.DataFrame.from_dict(stats['各阶段平均工时'], orient='index')
        stage_df = stage_df.sort_values('mean', ascending=False).reset_index()
        stage_df.columns = ['项目阶段', '平均工时', '样本数']
        st.dataframe(stage_df, use_container_width=True, hide_index=True)
    else:
        st.info("暂无阶段统计信息。")

# ========== 预测统计信息 ==========
with st.expander("📋 预测统计信息", expanded=False):
    if stats:
        col_info1, col_info2, col_info3 = st.columns(3)
        with col_info1:
            st.metric("预测时间", stats.get('预测时间', '未知'))
            st.metric("模型版本", stats.get('模型版本', '未知'))
        with col_info2:
            st.metric("总预测工时", f"{stats.get('总预测工时', 0):,} 小时")
            st.metric("平均周工时", f"{stats.get('平均周工时 (员工-项目级)', 0):.2f} 小时")
        with col_info3:
            st.metric("最大单条记录", f"{stats.get('最大单条记录', 0):.2f} 小时")
            st.metric("最小单条记录", f"{stats.get('最小单条记录', 0):.2f} 小时")

        st.markdown("**资源状态分布**")
        status_dist = stats.get('资源状态分布', {})
        if status_dist:
            cols = st.columns(len(status_dist))
            for i, (status, count) in enumerate(status_dist.items()):
                cols[i].metric(status, f"{count} 周")
        else:
            st.write("暂无分布数据")

        st.markdown("**SOP后阶段统计**")
        sop = stats.get('SOP后阶段统计', {})
        st.write(f"平均 {sop.get('平均', 0):.2f} 小时，最大 {sop.get('最大', 0):.2f} 小时，样本数 {sop.get('样本数', 0)}")
    else:
        st.info("暂无预测统计信息，请先运行预测脚本。")
