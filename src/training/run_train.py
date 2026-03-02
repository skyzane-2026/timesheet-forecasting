#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
工时预测模型训练主入口（V3：面向资源规划优化）- 修复pandas兼容性问题
"""

import os
import sys
import pandas as pd
import numpy as np
import warnings
from pathlib import Path
import joblib
from datetime import timedelta

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 假设 run_train.py 在 src/training/ 下
sys.path.append(str(PROJECT_ROOT))

# 机器学习库
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

# 集成学习模型
import lightgbm as lgb
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

warnings.filterwarnings('ignore')

# ----------------------------
# 动态定位项目根目录
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.append(str(PROJECT_ROOT))

from utils.config_loader import load_config

# ----------------------------
# 加载配置
# ----------------------------
print("🔧 正在加载配置文件...")
paths_cfg = load_config("paths")
model_cfg = load_config("model_params")
features_cfg = load_config("features")

# 路径配置
RAW_DATA_DIR = PROJECT_ROOT / paths_cfg["raw_data_dir"]
ARTIFACTS_DIR = PROJECT_ROOT / paths_cfg["artifacts_dir"]
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "cleaned"

MODEL_DIR = ARTIFACTS_DIR / "model"
ENCODER_DIR = ARTIFACTS_DIR / "encoders"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ENCODER_DIR, exist_ok=True)

# 业务规则
PHASE_WEIGHTS = features_cfg["phase_weights"]
PROJECT_TYPE_LEVELS = features_cfg["project_type_levels"]


def safe_mode(series):
    """安全的众数计算"""
    modes = series.mode()
    return modes.iloc[0] if len(modes) > 0 else '未知'


def create_advanced_features(df):
    """
    创建高级特征（这是提升准确度的关键）
    """
    df = df.copy()

    # 确保按时间排序
    df = df.sort_values(['工号', 'week_start']).reset_index(drop=True)

    # 1. 员工历史行为特征
    print("   构建员工历史行为特征...")

    # 员工历史平均工时（排除当前周）
    df['员工历史平均工时'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.expanding().mean().shift(1)
    )

    # 员工工时稳定性（标准差）- 需要至少2个样本
    df['员工工时标准差'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.expanding().std().shift(1) if len(x) > 1 else np.nan
    )

    # 员工上周工时（关键特征！）
    df['员工上周工时'] = df.groupby('工号')['填报工时数'].shift(1)

    # 员工最近4周平均
    df['员工最近4周平均'] = df.groupby('工号')['填报工时数'].transform(
        lambda x: x.rolling(4, min_periods=1).mean().shift(1)
    )

    # 2. 项目历史特征
    print("   构建项目历史特征...")

    # 项目累计工时
    df['项目累计工时'] = df.groupby('项目号')['填报工时数'].transform(
        lambda x: x.cumsum().shift(1)
    )

    # 项目平均周工时
    df['项目平均周工时'] = df.groupby('项目号')['填报工时数'].transform(
        lambda x: x.expanding().mean().shift(1)
    )

    # 3. 交互特征
    print("   构建交互特征...")

    # 阶段与进度的交互
    df['阶段_进度交互'] = df['phase_weight'] * df['progress_ratio']

    # 时间衰减与工时的交互
    df['衰减_历史工时'] = df['decay_factor'] * df['员工历史平均工时'].fillna(df['填报工时数'].median())

    # 4. 周期性特征（使用sin/cos编码）
    print("   构建周期性特征...")

    # 从week_start提取时间特征
    df['月份'] = df['week_start'].dt.month
    df['周数'] = df['week_start'].dt.isocalendar().week.astype(int)
    df['季度'] = df['week_start'].dt.quarter

    # 周期编码（避免0值问题）
    df['月份_sin'] = np.sin(2 * np.pi * (df['月份'] - 1) / 12)
    df['月份_cos'] = np.cos(2 * np.pi * (df['月份'] - 1) / 12)
    df['周数_sin'] = np.sin(2 * np.pi * (df['周数'] - 1) / 52)
    df['周数_cos'] = np.cos(2 * np.pi * (df['周数'] - 1) / 52)

    # 5. 项目阶段特征
    print("   构建项目阶段特征...")

    # 项目当前阶段持续时间
    df['阶段开始周'] = df.groupby(['项目号', '项目阶段'])['week_start'].transform('min')
    df['阶段持续周数'] = (df['week_start'] - df['阶段开始周']).dt.days / 7
    df['阶段持续周数'] = df['阶段持续周数'].clip(0, 52).fillna(0)  # 最多一年

    # 阶段进度比例
    project_duration_weeks = df['project_duration_days'] / 7
    df['阶段进度'] = df['阶段持续周数'] / project_duration_weeks.replace(0, 1)
    df['阶段进度'] = df['阶段进度'].clip(0, 1).fillna(0.5)

    # 6. 项目类型难度与进度的交互
    df['类型难度_进度'] = df['project_type_level'] * (1 - df['progress_ratio'])

    # 7. 员工负荷特征
    print("   构建员工负荷特征...")

    # 员工当前并行项目数
    concurrent = df.groupby(['工号', 'week_start'])['项目号'].nunique().reset_index()
    concurrent.columns = ['工号', 'week_start', '并行项目数']
    df = df.merge(concurrent, on=['工号', 'week_start'], how='left')

    # 员工在项目中的工时占比
    total_employee_week = df.groupby(['工号', 'week_start'])['填报工时数'].transform('sum')
    df['项目工时占比'] = df['填报工时数'] / total_employee_week.replace(0, 1)

    # 8. 标签平滑处理
    print("   处理标签...")

    # 按项目阶段进行缩尾处理
    for phase in df['项目阶段'].unique():
        mask = df['项目阶段'] == phase
        if mask.sum() > 10:
            upper = df.loc[mask, '填报工时数'].quantile(0.99)
            lower = df.loc[mask, '填报工时数'].quantile(0.01)
            df.loc[mask, '填报工时数'] = df.loc[mask, '填报工时数'].clip(lower, upper)

    # 修复：使用新的pandas语法填充NaN值（不能用method参数）
    print("   填充缺失值...")

    # 对数值列进行填充
    numeric_cols = df.select_dtypes(include=[np.number]).columns

    # 先使用前向填充
    for col in numeric_cols:
        df[col] = df[col].ffill().bfill().fillna(0)

    # 对非数值列填充
    for col in df.columns:
        if col not in numeric_cols:
            df[col] = df[col].fillna('未知')

    return df


def prepare_features_for_tree_models(df, categorical_features, numerical_features):
    """
    为树模型准备特征（特征编码优化）
    """
    df = df.copy()

    # 确保所有特征列存在
    for col in categorical_features + numerical_features:
        if col not in df.columns:
            print(f"   ⚠️ 特征列 {col} 不存在，使用默认值")
            if col in categorical_features:
                df[col] = '未知'
            else:
                df[col] = 0

    # 1. 类别特征处理
    for col in categorical_features:
        if col in df.columns:
            # 填充缺失值
            df[col] = df[col].fillna('未知').astype(str)

            # 频率编码
            freq = df[col].value_counts().to_dict()
            df[f'{col}_freq'] = df[col].map(freq).fillna(0)

            # 目标编码（使用扩展均值避免数据泄露）
            df = df.sort_values('week_start')
            target_mean = df.groupby(col)['填报工时数'].transform(
                lambda x: x.expanding().mean().shift(1)
            )
            df[f'{col}_target_mean'] = target_mean.fillna(df['填报工时数'].median())

    # 2. 数值特征处理
    for col in numerical_features:
        if col in df.columns:
            # 处理无穷值和缺失值
            df[col] = df[col].replace([np.inf, -np.inf], np.nan)
            median_val = df[col].median() if not df[col].isna().all() else 0
            df[col] = df[col].fillna(median_val)

    # 3. 收集所有特征
    base_features = categorical_features + numerical_features

    # 新创建的特征
    new_features = [
        '员工历史平均工时', '员工工时标准差', '员工上周工时', '员工最近4周平均',
        '项目累计工时', '项目平均周工时', '阶段_进度交互', '衰减_历史工时',
        '月份_sin', '月份_cos', '周数_sin', '周数_cos',
        '阶段持续周数', '阶段进度', '类型难度_进度', '并行项目数', '项目工时占比'
    ]

    # 频率编码和目标编码特征
    encoded_features = []
    for col in categorical_features:
        encoded_features.append(f'{col}_freq')
        encoded_features.append(f'{col}_target_mean')

    # 合并所有特征
    all_features = base_features + [f for f in new_features if f in df.columns] + \
                   [f for f in encoded_features if f in df.columns]

    # 去除重复
    all_features = list(dict.fromkeys(all_features))

    # 只保留数值型特征（树模型需要）
    numeric_features = []
    for f in all_features:
        if f in df.columns:
            if not pd.api.types.is_numeric_dtype(df[f]):
                print(f"   ⚠️ 特征 {f} 不是数值型，跳过")
                continue
            numeric_features.append(f)

    print(f"   → 最终使用 {len(numeric_features)} 个数值特征")

    return df, numeric_features


def main():
    print("🚀 开始工时预测模型训练流程 (V3: 面向资源规划优化)...\n")

    # ----------------------------
    # 1. 加载数据
    # ----------------------------
    print("1️⃣ 正在加载数据...")
    try:
        headcount = pd.read_excel(RAW_DATA_DIR / "headcount.xlsx")
        projects = pd.read_excel(RAW_DATA_DIR / "projects.xlsx")

        timesheet_path = CLEANED_DATA_DIR / "timesheet_cleaned.parquet"
        if not timesheet_path.exists():
            raise FileNotFoundError(f"清洗后的 timesheet 不存在: {timesheet_path}")
        timesheet = pd.read_parquet(timesheet_path)

    except FileNotFoundError as e:
        print(f"❌ 数据文件缺失: {e}")
        sys.exit(1)

    # 列名清洗
    for df in [headcount, projects]:
        df.columns = df.columns.map(lambda x: x.strip() if isinstance(x, str) else x)
    print("✅ 列名清洗完成")

    # ----------------------------
    # 2. 数据合并
    # ----------------------------
    print("2️⃣ 正在融合三张表...")
    df = timesheet.copy()

    # 合并headcount获取部门信息
    if '工号' in headcount.columns:
        hc_cols = ['工号']
        if '三级部门' in headcount.columns:
            hc_cols.append('三级部门')
        if '四级部门' in headcount.columns:
            hc_cols.append('四级部门')
        if '岗位名称' in headcount.columns:
            hc_cols.append('岗位名称')

        df = df.merge(headcount[hc_cols].drop_duplicates(), on='工号', how='left')

    # 合并projects获取项目时间信息
    proj_cols = ['项目号']
    if '项目开始时间' in projects.columns:
        proj_cols.append('项目开始时间')

    sop_col = next((col for col in projects.columns if 'SOP' in col or '量产' in col or '计划量产' in col), None)
    if sop_col:
        proj_cols.append(sop_col)

    if '项目类型' in projects.columns:
        proj_cols.append('项目类型')

    projects_subset = projects[proj_cols].drop_duplicates()
    if sop_col and sop_col != '计划量产日期(SOP)':
        projects_subset.rename(columns={sop_col: '计划量产日期(SOP)'}, inplace=True)

    df = df.merge(projects_subset, on='项目号', how='left')
    print(f"   → 合并后数据量: {len(df):,} 条")

    # ----------------------------
    # 3. 数据清洗和预处理
    # ----------------------------
    print("3️⃣ 正在清洗数据...")

    # 确保必要字段存在
    required_cols = ['工号', '项目号', '工时日期', '填报工时数']
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"缺失必要字段: {missing}")

    # 处理缺失值
    df = df.dropna(subset=['填报工时数', '工时日期'])

    # 日期转换
    date_cols = ['工时日期', '项目开始时间', '计划量产日期(SOP)']
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors='coerce')

    # 填充关键类别字段
    cat_cols = ['岗位名称', '研发活动', '项目阶段', '三级部门', '四级部门', '客户简称', '产品平台', '项目类型']
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].fillna('未知').astype(str)

    # ----------------------------
    # 4. 聚合到项目-周粒度
    # ----------------------------
    print("4️⃣ 正在聚合到项目-周粒度...")

    # 创建周标识
    df['week_start'] = df['工时日期'].dt.to_period('W').dt.start_time

    # 聚合
    agg_dict = {
        '填报工时数': 'sum',
        '三级部门': 'first',
        '四级部门': 'first',
        '岗位名称': 'first',
        '客户简称': 'first',
        '项目类型': 'first',
        '产品平台': 'first',
        '项目开始时间': 'first',
        '计划量产日期(SOP)': 'first',
        '研发活动': lambda x: x.mode()[0] if len(x.mode()) > 0 else '未知',
        '项目阶段': lambda x: x.mode()[0] if len(x.mode()) > 0 else '未知'
    }

    # 只聚合存在的列
    agg_dict = {k: v for k, v in agg_dict.items() if k in df.columns}

    df_weekly = df.groupby(['工号', '项目号', 'week_start']).agg(agg_dict).reset_index()

    # 过滤异常值
    print(f"   → 聚合后数据量: {len(df_weekly):,} 条")
    print(f"   → 工时分布: 中位数={df_weekly['填报工时数'].median():.1f}, "
          f"99%分位={df_weekly['填报工时数'].quantile(0.99):.1f}")

    # 保留非零工时
    df_weekly = df_weekly[df_weekly['填报工时数'] > 0]

    # 温和的异常值处理
    upper_bound = df_weekly['填报工时数'].quantile(0.99)
    df_weekly['填报工时数'] = df_weekly['填报工时数'].clip(upper=upper_bound)

    print(f"   → 清洗后数据量: {len(df_weekly):,} 条")

    # ----------------------------
    # 5. 构造基础特征
    # ----------------------------
    print("5️⃣ 构造基础特征...")
    df = df_weekly.copy()

    # 项目周期特征
    if '计划量产日期(SOP)' in df.columns and '项目开始时间' in df.columns:
        df['project_duration_days'] = (df['计划量产日期(SOP)'] - df['项目开始时间']).dt.days
        df['project_duration_days'] = df['project_duration_days'].fillna(180).clip(1, 730)  # 1天到2年

        df['days_from_start'] = (df['week_start'] - df['项目开始时间']).dt.days
        df['progress_ratio'] = np.clip(
            df['days_from_start'] / df['project_duration_days'].replace(0, 1), 0, 1
        )

        df['days_to_sop'] = (df['计划量产日期(SOP)'] - df['week_start']).dt.days
        df['days_to_sop'] = df['days_to_sop'].clip(lower=0).fillna(90)
    else:
        # 默认值
        df['project_duration_days'] = 180
        df['progress_ratio'] = 0.5
        df['days_to_sop'] = 90

    # 业务先验特征
    if '项目阶段' in df.columns:
        df['phase_weight'] = df['项目阶段'].map(PHASE_WEIGHTS).fillna(0.5)
    else:
        df['phase_weight'] = 0.5

    df['decay_factor'] = np.exp(-3 * df['progress_ratio'])

    if '项目类型' in df.columns:
        df['project_type_level'] = df['项目类型'].map(PROJECT_TYPE_LEVELS).fillna(2)
    else:
        df['project_type_level'] = 2

    # ----------------------------
    # 6. 创建高级特征
    # ----------------------------
    print("6️⃣ 创建高级特征...")
    df = create_advanced_features(df)

    # ----------------------------
    # 7. 准备特征和目标
    # ----------------------------
    print("7️⃣ 准备特征和目标...")

    # 定义特征列
    categorical_features = []
    for col in ['三级部门', '四级部门', '岗位名称', '客户简称', '产品平台', '项目阶段', '研发活动', '项目类型']:
        if col in df.columns:
            categorical_features.append(col)
            print(f"   → {col}: {df[col].nunique()} 个类别")

    numerical_features = []
    for col in ['progress_ratio', 'days_to_sop', 'phase_weight', 'decay_factor', 'project_duration_days',
                'project_type_level']:
        if col in df.columns:
            numerical_features.append(col)

    # 为树模型准备特征
    df, all_features = prepare_features_for_tree_models(df, categorical_features, numerical_features)

    # 按时间排序
    df = df.sort_values('week_start').reset_index(drop=True)

    # 准备特征矩阵
    X = df[all_features].copy()
    y = df['填报工时数'].copy()

    # 处理类别特征（标签编码）- 保留原始类别特征
    label_encoders = {}
    for col in categorical_features:
        if col in df.columns:
            le = LabelEncoder()
            df[col + '_encoded'] = le.fit_transform(df[col].astype(str))
            X[col + '_encoded'] = df[col + '_encoded']
            label_encoders[col] = le

    # 数值特征标准化
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X.fillna(0))
    X = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)

    print(f"   → 最终特征数量: {X.shape[1]}")

    # ----------------------------
    # 8. 时间序列划分
    # ----------------------------
    print("8️⃣ 按时间顺序划分数据集...")

    n = len(df)
    train_end = int(0.7 * n)
    val_end = int(0.85 * n)

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    X_test = X.iloc[val_end:]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:val_end]
    y_test = y.iloc[val_end:]

    print(
        f"   → 训练: {len(X_train):,} 样本 ({df['week_start'].iloc[0].date()} 至 {df['week_start'].iloc[train_end - 1].date()})")
    print(
        f"   → 验证: {len(X_val):,} 样本 ({df['week_start'].iloc[train_end].date()} 至 {df['week_start'].iloc[val_end - 1].date()})")
    print(
        f"   → 测试: {len(X_test):,} 样本 ({df['week_start'].iloc[val_end].date()} 至 {df['week_start'].iloc[-1].date()})")

    # ----------------------------
    # 9. 训练多个模型并选择最佳
    # ----------------------------
    print("9️⃣ 训练集成模型...")

    models = {}
    results = {}

    # LightGBM（推荐）
    print("\n  训练 LightGBM...")
    lgb_model = lgb.LGBMRegressor(
        n_estimators=500,
        max_depth=8,  # 减小深度防止过拟合
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        min_child_samples=20,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )

    lgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='mae',
        callbacks=[lgb.early_stopping(30), lgb.log_evaluation(0)]
    )
    models['LightGBM'] = lgb_model

    # XGBoost（修复参数）
    print("  训练 XGBoost...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
        early_stopping_rounds=30,
        eval_metric='mae'
    )

    xgb_model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    models['XGBoost'] = xgb_model

    # Gradient Boosting（作为补充）
    print("  训练 Gradient Boosting...")
    gb_model = GradientBoostingRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42
    )
    gb_model.fit(X_train, y_train)
    models['GradientBoosting'] = gb_model

    # ----------------------------
    # 10. 评估所有模型
    # ----------------------------
    print("\n🔟 评估模型性能...")
    print("=" * 60)

    best_mae = float('inf')
    best_model_name = None
    best_model = None

    for name, model in models.items():
        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        # 计算相对误差
        mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1))) * 100

        results[name] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape
        }

        print(f"\n{name}:")
        print(f"  MAE : {mae:.3f} 小时")
        print(f"  RMSE: {rmse:.3f} 小时")
        print(f"  R²  : {r2:.4f}")
        print(f"  MAPE: {mape:.2f}%")

        if mae < best_mae:
            best_mae = mae
            best_model_name = name
            best_model = model

    print("=" * 60)
    print(f"\n🏆 最佳模型: {best_model_name}")
    print(f"   最佳 MAE: {best_mae:.3f} 小时")

    # ----------------------------
    # 11. 特征重要性分析
    # ----------------------------
    if hasattr(best_model, 'feature_importances_'):
        importance = pd.DataFrame({
            'feature': X.columns,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False).head(15)

        print("\n📊 Top 15 重要特征:")
        for i, row in importance.iterrows():
            print(f"   {row['feature']}: {row['importance']:.4f}")

    # ----------------------------
    # 12. 保存模型和组件
    # ----------------------------
    print("\n💾 保存模型和组件...")

    # 保存最佳模型
    model_path = MODEL_DIR / f"best_hours_model_{best_model_name}.pkl"
    joblib.dump(best_model, model_path)

    # 保存预处理组件
    joblib.dump(label_encoders, ENCODER_DIR / "label_encoders.pkl")
    joblib.dump(scaler, ENCODER_DIR / "numerical_scaler.pkl")

    # 保存特征列表
    joblib.dump({
        'all_features': all_features,
        'categorical_features': categorical_features,
        'numerical_features': numerical_features,
        'best_model_name': best_model_name,
        'results': results
    }, ENCODER_DIR / "feature_config.pkl")

    print(f"✅ 最佳模型已保存至: {model_path}")
    print("✅ 预处理组件已保存至: artifacts/encoders/")

    # ----------------------------
    # 13. 输出预测结果示例
    # ----------------------------
    print("\n" + "=" * 60)
    print("📈 测试集预测示例")
    print("=" * 60)

    # 选择测试集的前10个样本展示
    sample_idx = min(10, len(X_test))
    y_pred_sample = best_model.predict(X_test[:sample_idx])

    sample_results = pd.DataFrame({
        '实际工时': y_test[:sample_idx].values,
        '预测工时': y_pred_sample,
        '绝对误差': np.abs(y_test[:sample_idx].values - y_pred_sample)
    })
    print(sample_results.round(2).to_string())

    print(f"\n✅ 模型训练完成！")


if __name__ == "__main__":
    main()