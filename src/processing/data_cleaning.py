#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据清洗主脚本
输入: data/raw/ 下的两张 timesheet 表
输出: data/cleaned/timesheet_cleaned.parquet + 质量报告
"""

import os
import pandas as pd
import numpy as np
import json
from pathlib import Path

# ----------------------------
# 智能定位项目根目录（关键修复！）
# ----------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent  # 假设结构: src/processing/ → 根目录

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
CLEANED_DATA_DIR = PROJECT_ROOT / "data" / "cleaned"
CLEANED_DATA_DIR.mkdir(parents=True, exist_ok=True)

# 输入文件名（现在确认存在！）
TS_FILE_1 = "timesheet_2025Q1-Q3.xlsx"
TS_FILE_2 = "timesheet_2025Q4.xlsx"
OUTPUT_FILE = CLEANED_DATA_DIR / "timesheet_cleaned.parquet"
REPORT_FILE = CLEANED_DATA_DIR / "cleaning_report.json"

def main():
    print("🧹 开始工时数据清洗流程...\n")

    # ----------------------------
    # 1. 加载原始数据
    # ----------------------------
    file1_path = RAW_DATA_DIR / TS_FILE_1
    file2_path = RAW_DATA_DIR / TS_FILE_2

    if not file1_path.exists():
        raise FileNotFoundError(f"缺失文件: {file1_path}")
    if not file2_path.exists():
        raise FileNotFoundError(f"缺失文件: {file2_path}")

    print(f"1️⃣ 正在加载数据...")
    ts1 = pd.read_excel(file1_path)
    ts2 = pd.read_excel(file2_path)
    timesheet = pd.concat([ts1, ts2], ignore_index=True)
    original_len = len(timesheet)
    print(f"   → 合并后总记录数: {original_len:,}")

    # ----------------------------
    # 2. 列名清洗
    # ----------------------------
    timesheet.columns = timesheet.columns.str.strip()
    print("✅ 列名清洗完成")

    # ----------------------------
    # 3. 缺失与异常诊断
    # ----------------------------
    print("\n2️⃣ 数据质量诊断...")
    required_cols = [
        '工号', '岗位名称', '工时日期', '项目号', '客户简称',
        '项目阶段', '项目类型', '产品平台', '研发活动', '填报工时数'
    ]

    print("   🔍 字段缺失率:")
    for col in required_cols:
        if col in timesheet.columns:
            miss_pct = timesheet[col].isna().mean() * 100
            print(f"      {col}: {miss_pct:.2f}%")
        else:
            print(f"      ❌ {col}: 列不存在！")

    print(f"\n   📊 工时分布:")
    print(f"      最小值: {timesheet['填报工时数'].min():.1f}")
    print(f"      最大值: {timesheet['填报工时数'].max():.1f}")
    print(f"      中位数: {timesheet['填报工时数'].median():.1f}")
    print(f"      99%分位: {timesheet['填报工时数'].quantile(0.99):.1f}")

    # ----------------------------
    # 4. 清洗规则执行
    # ----------------------------
    df = timesheet.copy()

    # 规则 1: 移除工时超限记录（单条 <= 80 小时）
    MAX_HOURS_PER_ENTRY = 80
    before = len(df)
    df = df[df['填报工时数'] <= MAX_HOURS_PER_ENTRY]
    removed_outliers = before - len(df)
    print(f"   → 移除 {removed_outliers} 条超限记录（>{MAX_HOURS_PER_ENTRY} 小时）")

    # 规则 2: 删除关键ID缺失行
    df = df.dropna(subset=['工号', '项目号']).reset_index(drop=True)
    print(f"   → 移除工号或项目号缺失记录后: {len(df):,} 条")

    # 规则 3: 填充类别字段缺失
    fill_na_cols = ['项目阶段', '项目类型', '产品平台', '研发活动', '客户简称']
    for col in fill_na_cols:
        if col in df.columns:
            df[col] = df[col].fillna('未知').astype(str)

    # 规则 4: 标准化工时日期
    df['工时日期'] = pd.to_datetime(df['工时日期'], errors='coerce')
    df = df.dropna(subset=['工时日期']).reset_index(drop=True)

    # 规则 5: 标准化项目类型（处理空格/别名）
    project_type_mapping = {
        'M0改型': 'M0改型',
        'M0 改型': 'M0改型',
        'M1应用开发': 'M1应用开发',
        'M1 应用开发': 'M1应用开发',
        'M2新平台开发': 'M2新平台开发',
        'M2 新平台开发': 'M2新平台开发',
        'M3技术预研': 'M3技术预研',
        'M3 技术预研': 'M3技术预研',
        'M3 预研': 'M3技术预研',
        'M1 开发': 'M1应用开发',
        # 可根据实际数据扩展
    }
    if '项目类型' in df.columns:
        df['项目类型'] = df['项目类型'].replace(project_type_mapping).fillna('未知')

    # ----------------------------
    # 5. 保存结果
    # ----------------------------
    print(f"\n3️⃣ 保存清洗后数据...")
    df.to_parquet(OUTPUT_FILE, index=False)
    print(f"   ✅ 清洗后数据已保存至: {OUTPUT_FILE}")

    # 生成质量报告
    report = {
        "原始记录数": int(original_len),
        "清洗后记录数": int(len(df)),
        "移除比例": f"{(1 - len(df)/original_len)*100:.2f}%",
        "工时范围": {
            "min": float(df['填报工时数'].min()),
            "max": float(df['填报工时数'].max()),
            "median": float(df['填报工时数'].median())
        },
        "项目类型分布": df['项目类型'].value_counts().to_dict(),
        "最大单日单人工时": float(
            df.groupby(['工号', '工时日期'])['填报工时数'].sum().max()
        ),
        "清洗规则": {
            "MAX_HOURS_PER_ENTRY": MAX_HOURS_PER_ENTRY,
            "填充字段": fill_na_cols
        }
    }

    with open(REPORT_FILE, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"   ✅ 质量报告已保存至: {REPORT_FILE}")

    print(f"\n🎉 清洗完成！最终有效记录: {len(df):,} 条")

if __name__ == "__main__":
    main()