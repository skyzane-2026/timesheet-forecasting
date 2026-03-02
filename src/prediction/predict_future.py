# predict/predict_future.py
"""
工时预测模型 - 未来资源需求预测脚本
使用已训练的XGBoost模型，结合当前项目、人员、历史工时数据，
生成未来N周（默认26周）的员工-项目级工时预测，并汇总为资源规划看板所需格式。
"""

import pandas as pd
import numpy as np
import joblib
import warnings
from pathlib import Path
from datetime import timedelta
import sys

# 忽略警告
warnings.filterwarnings('ignore')

# ----------------------------
# 配置路径
# ----------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # 定位到项目根目录
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
PREDICT_OUTPUT_DIR = PROJECT_ROOT / "predict"

# 创建输出目录（如果不存在）
PREDICT_OUTPUT_DIR.mkdir(exist_ok=True)

# 预测周数（未来6个月≈26周）
PREDICT_WEEKS = 26

# 业务规则（必须与训练时完全一致）
PHASE_WEIGHTS = {
    '需求分析': 0.8,
    '设计': 0.6,
    '开发': 1.2,
    '测试': 0.9,
    '运维': 0.4,
    # 根据你配置的实际阶段补充完整，可从 features.yaml 中读取
}
PROJECT_TYPE_LEVELS = {
    'N+': 3,
    'M1': 2,
    'M2': 1,
    # 根据实际配置补充
}

# ----------------------------
# 加载模型和预处理组件
# ----------------------------
print("🔧 加载模型和预处理组件...")
model = joblib.load(ARTIFACTS_DIR / "model" / "best_hours_model_XGBoost.pkl")
label_encoders = joblib.load(ARTIFACTS_DIR / "encoders" / "label_encoders.pkl")
scaler = joblib.load(ARTIFACTS_DIR / "encoders" / "numerical_scaler.pkl")
feature_config = joblib.load(ARTIFACTS_DIR / "encoders" / "feature_config.pkl")

# 从配置中提取特征列表
all_features = feature_config['all_features']           # 训练时使用的所有特征名（数值型）
categorical_features = feature_config['categorical_features']  # 原始类别特征名
numerical_features = feature_config['numerical_features']      # 原始数值特征名

print("✅ 模型和组件加载完成")


# ----------------------------
# 定义特征工程函数（与训练时完全一致）
# ----------------------------
def safe_mode(series):
    """安全的众数计算"""
    modes = series.mode()
    return modes.iloc[0] if len(modes) > 0 else '未知'


def create_advanced_features(df):
    """
    创建高级特征（必须与训练脚本的 create_advanced_features 完全一致）
    """
    df = df.copy()
    # 确保按员工和时间排序
    df = df.sort_values(['工号', 'week_start']).reset_index(drop=True)

    # 1. 员工历史行为特征
    df['员工历史平均工时'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.expanding().mean().shift(1)
    )
    df['员工工时标准差'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.expanding().std().shift(1) if len(x) > 1 else np.nan
    )
    df['员工上周工时'] = df.groupby('工号')['填报工时数'].shift(1)
    df['员工最近4周平均'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.rolling(4, min_periods=1).mean().shift(1)
    )

    # 2. 项目历史特征
    df['项目累计工时'] = df.groupby('项目号')['填报工时数'].transform(
        lambda x: x.cumsum().shift(1)
    )
    df['项目平均周工时'] = df.groupby('项目号')['填报工时数'].transform(
        lambda x: x.expanding().mean().shift(1)
    )

    # 3. 交互特征
    df['阶段_进度交互'] = df['phase_weight'] * df['progress_ratio']
    df['衰减_历史工时'] = df['decay_factor'] * df['员工历史平均工时'].fillna(df['填报工时数'].median())

    # 4. 周期性特征
    df['月份'] = df['week_start'].dt.month
    df['周数'] = df['week_start'].dt.isocalendar().week.astype(int)
    df['月份_sin'] = np.sin(2 * np.pi * (df['月份'] - 1) / 12)
    df['月份_cos'] = np.cos(2 * np.pi * (df['月份'] - 1) / 12)
    df['周数_sin'] = np.sin(2 * np.pi * (df['周数'] - 1) / 52)
    df['周数_cos'] = np.cos(2 * np.pi * (df['周数'] - 1) / 52)

    # 5. 项目阶段特征
    df['阶段开始周'] = df.groupby(['项目号', '项目阶段'])['week_start'].transform('min')
    df['阶段持续周数'] = (df['week_start'] - df['阶段开始周']).dt.days / 7
    df['阶段持续周数'] = df['阶段持续周数'].clip(0, 52).fillna(0)

    project_duration_weeks = df['project_duration_days'] / 7
    df['阶段进度'] = df['阶段持续周数'] / project_duration_weeks.replace(0, 1)
    df['阶段进度'] = df['阶段进度'].clip(0, 1).fillna(0.5)

    # 6. 项目类型难度与进度的交互
    df['类型难度_进度'] = df['project_type_level'] * (1 - df['progress_ratio'])

    # 7. 员工负荷特征
    concurrent = df.groupby(['工号', 'week_start'])['项目号'].nunique().reset_index()
    concurrent.columns = ['工号', 'week_start', '并行项目数']
    df = df.merge(concurrent, on=['工号', 'week_start'], how='left')

    total_employee_week = df.groupby(['工号', 'week_start'])['填报工时数'].transform('sum')
    df['项目工时占比'] = df['填报工时数'] / total_employee_week.replace(0, 1)

    # 8. 填充缺失值（数值列前向后向填充）
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = df[col].ffill().bfill().fillna(0)

    return df


def prepare_features_for_tree_models(df, categorical_features, numerical_features):
    """
    为树模型准备特征（频率编码、目标编码等）
    必须与训练脚本的 prepare_features_for_tree_models 一致
    """
    df = df.copy()

    # 确保所有特征列存在
    for col in categorical_features + numerical_features:
        if col not in df.columns:
            if col in categorical_features:
                df[col] = '未知'
            else:
                df[col] = 0

    # 1. 类别特征处理
    for col in categorical_features:
        if col in df.columns:
            df[col] = df[col].fillna('未知').astype(str)

            # 频率编码
            freq = df[col].value_counts().to_dict()
            df[f'{col}_freq'] = df[col].map(freq).fillna(0)

            # 目标编码（使用历史扩展均值，这里简化：使用总体均值，但在预测中无法使用expanding，因此使用全局均值）
            # 注意：训练时使用的是扩展均值避免数据泄露，预测时我们只能用历史数据的全局均值
            # 这里假设我们已有历史数据（df_all_hist），但为了简化，我们可以在后续步骤中计算
            # 但为了保持函数独立，我们暂时不在这里计算，稍后在预测时用历史数据计算。
            # 此处仅创建列占位，实际值在调用后计算。
            # 我们将在主流程中计算目标编码均值。
            df[f'{col}_target_mean'] = 0.0  # 临时，后面会覆盖

    # 2. 数值特征处理
    for col in numerical_features:
        if col in df.columns:
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            median_val = df[col].median() if not df[col].isna().all() else 0
            df[col] = df[col].fillna(median_val)

    # 3. 收集所有特征（基础 + 新创建 + 编码）
    base_features = categorical_features + numerical_features
    new_features = [
        '员工历史平均工时', '员工工时标准差', '员工上周工时', '员工最近4周平均',
        '项目累计工时', '项目平均周工时', '阶段_进度交互', '衰减_历史工时',
        '月份_sin', '月份_cos', '周数_sin', '周数_cos',
        '阶段持续周数', '阶段进度', '类型难度_进度', '并行项目数', '项目工时占比'
    ]
    encoded_features = [f'{col}_freq' for col in categorical_features] + [f'{col}_target_mean' for col in categorical_features]

    all_features = base_features + [f for f in new_features if f in df.columns] + encoded_features
    all_features = list(dict.fromkeys(all_features))  # 去重

    # 只保留数值型特征
    numeric_features = []
    for f in all_features:
        if f in df.columns and pd.api.types.is_numeric_dtype(df[f]):
            numeric_features.append(f)

    return df, numeric_features


# ----------------------------
# 加载历史数据和当前数据
# ----------------------------
print("📥 加载历史工时数据及项目/人员信息...")
# 读取清洗后的工时数据（用于计算员工历史统计）
timesheet_hist = pd.read_parquet(CLEANED_DATA_DIR / "timesheet_cleaned.parquet")

# 读取人员信息
headcount = pd.read_excel(RAW_DATA_DIR / "headcount.xlsx")
headcount.columns = headcount.columns.map(lambda x: x.strip() if isinstance(x, str) else x)

# 读取项目信息
projects = pd.read_excel(RAW_DATA_DIR / "projects.xlsx")
projects.columns = projects.columns.map(lambda x: x.strip() if isinstance(x, str) else x)

# 将工时数据与人员信息合并，补充部门字段
timesheet_hist = timesheet_hist.merge(
    headcount[['工号', '三级部门', '四级部门', '岗位名称']].drop_duplicates(),
    on='工号',
    how='left'
)

print(f"历史工时数据量: {len(timesheet_hist)} 条")
print(f"项目数: {projects['项目号'].nunique()}, 人员数: {headcount['工号'].nunique()}")

# 将历史工时聚合到周粒度
timesheet_hist['week_start'] = pd.to_datetime(timesheet_hist['工时日期']).dt.to_period('W').dt.start_time

# 定义聚合函数（众数）
def safe_mode(series):
    modes = series.mode()
    return modes.iloc[0] if len(modes) > 0 else '未知'

agg_dict = {
    '填报工时数': 'sum',
    '三级部门': 'first',
    '四级部门': 'first',
    '岗位名称': 'first',
    '客户简称': 'first',
    '产品平台': 'first',
    '研发活动': safe_mode,
    '项目阶段': safe_mode,
}

# 只聚合存在的列
agg_dict = {k: v for k, v in agg_dict.items() if k in timesheet_hist.columns}

weekly_hist = timesheet_hist.groupby(['工号', '项目号', 'week_start']).agg(agg_dict).reset_index()

# 填充类别字段的缺失值
cat_cols = ['三级部门', '四级部门', '岗位名称', '客户简称', '产品平台', '研发活动', '项目阶段']
for col in cat_cols:
    if col in weekly_hist.columns:
        weekly_hist[col] = weekly_hist[col].fillna('未知').astype(str)

print(f"历史周粒度数据量: {len(weekly_hist)} 条")


# ----------------------------
# 获取最新状态作为未来预测的基础
# ----------------------------
# 按员工-项目取最新一周的记录
latest = weekly_hist.sort_values('week_start').groupby(['工号', '项目号']).last().reset_index()
latest_week = latest['week_start'].max()  # 最新一周的日期
print(f"最新历史周: {latest_week.date()}")

# 获取项目信息（用于计算时间相关特征）
# 从projects中提取项目开始时间、SOP时间、项目类型等
proj_info = projects[['项目号', '项目开始时间', '计划量产日期(SOP)', '项目类型']].drop_duplicates()
# 如果projects中没有'项目开始时间'或'计划量产日期(SOP)'，需要根据实际情况调整列名
# 假设存在这些列
proj_info['项目开始时间'] = pd.to_datetime(proj_info['项目开始时间'], errors='coerce')
proj_info['计划量产日期(SOP)'] = pd.to_datetime(proj_info['计划量产日期(SOP)'], errors='coerce')

# 合并到latest
latest = latest.merge(proj_info, on='项目号', how='left')

# 对于缺失项目开始时间或SOP的项目，设置默认值（根据训练时的逻辑）
default_duration = 180  # 默认180天
latest['项目开始时间'] = latest['项目开始时间'].fillna(latest['week_start'] - pd.Timedelta(days=default_duration//2))
latest['计划量产日期(SOP)'] = latest['计划量产日期(SOP)'].fillna(latest['week_start'] + pd.Timedelta(days=default_duration//2))

# 计算项目总周期
latest['project_duration_days'] = (latest['计划量产日期(SOP)'] - latest['项目开始时间']).dt.days
latest['project_duration_days'] = latest['project_duration_days'].clip(1, 730).fillna(default_duration)


# ----------------------------
# 生成未来每周的预测样本
# ----------------------------
print("🔮 生成未来周样本...")
future_weeks = [latest_week + timedelta(weeks=i+1) for i in range(PREDICT_WEEKS)]

# 复制latest到每一周
future_rows = []
for week in future_weeks:
    temp = latest.copy()
    temp['week_start'] = week
    future_rows.append(temp)

df_future = pd.concat(future_rows, ignore_index=True)

# 计算与时间相关的特征（progress_ratio, days_to_sop）
df_future['days_from_start'] = (df_future['week_start'] - df_future['项目开始时间']).dt.days
df_future['progress_ratio'] = np.clip(
    df_future['days_from_start'] / df_future['project_duration_days'].replace(0, 1), 0, 1
)
df_future['days_to_sop'] = (df_future['计划量产日期(SOP)'] - df_future['week_start']).dt.days
df_future['days_to_sop'] = df_future['days_to_sop'].clip(lower=0).fillna(90)

# 业务先验特征
df_future['phase_weight'] = df_future['项目阶段'].map(PHASE_WEIGHTS).fillna(0.5)
df_future['decay_factor'] = np.exp(-3 * df_future['progress_ratio'])
df_future['project_type_level'] = df_future['项目类型'].map(PROJECT_TYPE_LEVELS).fillna(2)

# 初始化“填报工时数”列为NaN（因为这是我们要预测的目标，但特征构造需要用到历史值，后面我们会填充）
df_future['填报工时数'] = np.nan


# ----------------------------
# 构造高级特征（需要基于历史数据）
# ----------------------------
# 我们需要将历史数据与未来数据合并，以便计算员工历史统计、项目累计等。
# 但未来数据还没有“填报工时数”，所以这些统计量只能从历史数据中继承，不能包含未来。
# 我们可以在历史数据上计算每个员工在每个未来周的“历史统计”（基于截止到最新周的数据），
# 然后合并到未来数据上。

# 先计算员工历史统计（基于所有历史数据）
emp_stats = weekly_hist.groupby('工号').agg(
    员工历史平均工时=('填报工时数', 'mean'),
    员工工时标准差=('填报工时数', 'std')
).reset_index()

# 员工上周工时（取最新一周）
last_week_data = weekly_hist[weekly_hist['week_start'] == latest_week]
emp_last_week = last_week_data.groupby('工号')['填报工时数'].sum().reset_index(name='员工上周工时')

# 员工最近4周平均（需要往前取4周）
last_4_weeks = weekly_hist[weekly_hist['week_start'] > latest_week - timedelta(weeks=4)]
emp_4week_avg = last_4_weeks.groupby('工号')['填报工时数'].mean().reset_index(name='员工最近4周平均')

# 合并到df_future
df_future = df_future.merge(emp_stats, on='工号', how='left')
df_future = df_future.merge(emp_last_week, on='工号', how='left')
df_future = df_future.merge(emp_4week_avg, on='工号', how='left')

# 项目累计工时（截至最新周）
proj_cumsum = weekly_hist.groupby('项目号')['填报工时数'].sum().reset_index(name='项目累计工时')
proj_mean = weekly_hist.groupby('项目号')['填报工时数'].mean().reset_index(name='项目平均周工时')
df_future = df_future.merge(proj_cumsum, on='项目号', how='left')
df_future = df_future.merge(proj_mean, on='项目号', how='left')

# 计算交互特征
df_future['阶段_进度交互'] = df_future['phase_weight'] * df_future['progress_ratio']
# 衰减_历史工时 = decay_factor * 员工历史平均工时（历史平均可能缺失，用整体平均填充）
df_future['衰减_历史工时'] = df_future['decay_factor'] * df_future['员工历史平均工时'].fillna(df_future['员工历史平均工时'].median())

# 周期性特征
df_future['月份'] = df_future['week_start'].dt.month
df_future['周数'] = df_future['week_start'].dt.isocalendar().week.astype(int)
df_future['月份_sin'] = np.sin(2 * np.pi * (df_future['月份'] - 1) / 12)
df_future['月份_cos'] = np.cos(2 * np.pi * (df_future['月份'] - 1) / 12)
df_future['周数_sin'] = np.sin(2 * np.pi * (df_future['周数'] - 1) / 52)
df_future['周数_cos'] = np.cos(2 * np.pi * (df_future['周数'] - 1) / 52)

# 项目阶段特征：阶段开始周、阶段持续周数、阶段进度
# 这里简单用项目开始时间作为阶段开始周（假设阶段从项目开始不变，实际可能变化，但简化）
df_future['阶段开始周'] = df_future['项目开始时间']
df_future['阶段持续周数'] = (df_future['week_start'] - df_future['阶段开始周']).dt.days / 7
df_future['阶段持续周数'] = df_future['阶段持续周数'].clip(0, 52).fillna(0)
project_duration_weeks = df_future['project_duration_days'] / 7
df_future['阶段进度'] = df_future['阶段持续周数'] / project_duration_weeks.replace(0, 1)
df_future['阶段进度'] = df_future['阶段进度'].clip(0, 1).fillna(0.5)

# 项目类型难度_进度
df_future['类型难度_进度'] = df_future['project_type_level'] * (1 - df_future['progress_ratio'])

# 员工负荷特征：并行项目数（每个员工每周参与的项目数）
concurrent_future = df_future.groupby(['工号', 'week_start'])['项目号'].transform('nunique')
df_future['并行项目数'] = concurrent_future
# 项目工时占比：由于还没有预测值，这里用历史平均占比近似，或者直接忽略？这个特征需要预测值，但模型训练时用了实际工时，预测时无法获得。
# 替代方案：用员工历史平均工时占比？但比较麻烦。我们可以暂时不计算这个特征，或者用0填充，但可能影响精度。
# 为了保持特征一致，我们先用历史平均工时占总和的比例来估计。
# 计算每个员工每周的历史平均总工时，然后估算占比
emp_avg_total = weekly_hist.groupby(['工号', 'week_start'])['填报工时数'].sum().groupby('工号').mean().reset_index(name='员工周平均总工时')
df_future = df_future.merge(emp_avg_total, on='工号', how='left')
# 用员工历史平均工时 / 员工周平均总工时 作为占比的估计
df_future['项目工时占比'] = df_future['员工历史平均工时'] / df_future['员工周平均总工时'].replace(0, 1)
df_future['项目工时占比'] = df_future['项目工时占比'].clip(0, 1).fillna(0.5)

# 填充所有NaN值
numeric_cols = df_future.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    df_future[col] = df_future[col].ffill().bfill().fillna(0)

print("未来样本特征构造完成")


# ----------------------------
# 准备模型输入特征
# ----------------------------
print("准备模型输入特征...")

# 1. 频率编码和目标编码（使用历史数据）
for col in categorical_features:
    if col in df_future.columns:
        # 频率编码
        freq_hist = weekly_hist[col].value_counts().to_dict()
        df_future[f'{col}_freq'] = df_future[col].map(freq_hist).fillna(0)

        # 目标编码
        target_mean_hist = weekly_hist.groupby(col)['填报工时数'].mean().to_dict()
        df_future[f'{col}_target_mean'] = df_future[col].map(target_mean_hist).fillna(df_future['填报工时数'].median())

# 2. 标签编码（必须与训练时完全一致）
for col in categorical_features:
    if col in df_future.columns and col in label_encoders:
        le = label_encoders[col]
        # 处理未见过的类别（映射为 -1，或 0？训练时未见过类别如何处理？）
        # 训练时使用 LabelEncoder，未见过类别会报错，所以我们用 -1 代替
        df_future[col + '_encoded'] = df_future[col].map(
            lambda x: le.transform([x])[0] if x in le.classes_ else -1
        )
    else:
        # 如果列不存在或没有编码器，用0填充
        df_future[col + '_encoded'] = 0

# 3. 获取训练时使用的所有特征列名
# 优先使用 scaler 中保存的特征名（最准确）
if hasattr(scaler, 'feature_names_in_'):
    required_features = list(scaler.feature_names_in_)
    print(f"从 scaler 获取 {len(required_features)} 个特征")
else:
    # 回退方案：手动组合特征（可能不全）
    required_features = feature_config['all_features'] + [f + '_encoded' for f in categorical_features]
    print(f"手动构造特征列表，共 {len(required_features)} 个")

# 4. 确保所有特征列存在，缺失的用0填充
for f in required_features:
    if f not in df_future.columns:
        print(f"警告：特征 {f} 缺失，用0填充")
        df_future[f] = 0

# 5. 按正确顺序选择特征
X_future = df_future[required_features].fillna(0)

# 6. 标准化
X_future_scaled = scaler.transform(X_future)
print("特征准备完成")

# ----------------------------
# 进行预测
# ----------------------------
print("🤖 运行模型预测...")
pred_hours = model.predict(X_future_scaled)
df_future['预测工时'] = np.clip(pred_hours, 0, 80)  # 约束到合理范围

print("预测完成")


# ----------------------------
# 汇总到周-部门粒度
# ----------------------------
print("📊 汇总预测结果...")
summary = df_future.groupby(['week_start', '三级部门']).agg({
    '预测工时': 'sum',
    '工号': 'nunique'
}).rename(columns={'工号': '人数'}).reset_index()
summary['可用工时'] = summary['人数'] * 40  # 假设每人每周标准工时40小时
summary['富余/空缺'] = summary['可用工时'] - summary['预测工时']
summary['状态'] = pd.cut(summary['富余/空缺'],
                         bins=[-np.inf, -100, 100, np.inf],
                         labels=['严重空缺', '平衡', '富余'])

# 保存汇总结果
summary_path = PREDICT_OUTPUT_DIR / "future_prediction.csv"
summary.to_csv(summary_path, index=False)
print(f"✅ 预测汇总已保存至: {summary_path}")

# 可选：保存明细数据
detail_path = PREDICT_OUTPUT_DIR / "future_detail.csv"
df_future[['工号', '项目号', 'week_start', '三级部门', '预测工时']].to_csv(detail_path, index=False)
print(f"✅ 预测明细已保存至: {detail_path}")

print("\n🎉 未来资源预测完成！")