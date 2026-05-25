#!/usr/bin/env python3
"""
Customer Churn Analysis - Main Pipeline
端到端的客户流失分析流程
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_preprocessing import load_and_preprocess_data
from src.feature_engineering import create_features
from src.model_training import train_models, evaluate_models
from src.visualization import create_all_visualizations
import pandas as pd
import numpy as np

def main():
    """主函数：执行完整的客户流失分析流程"""
    print("=" * 60)
    print("客户流失分析项目 - 开始执行")
    print("=" * 60)
    
    # 1. 数据加载和预处理
    print("\n1. 数据加载和预处理...")
    data_path = "data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    
    try:
        df = load_and_preprocess_data(data_path)
        print(f"✓ 数据加载成功: {df.shape[0]} 行, {df.shape[1]} 列")
        print(f"✓ 流失客户比例: {df['Churn'].mean():.2%}")
    except FileNotFoundError:
        print(f"✗ 数据文件未找到: {data_path}")
        print("请从 Kaggle 下载数据集并放置在 data/raw/ 目录下")
        print("数据集链接: https://www.kaggle.com/blastchar/telco-customer-churn")
        return
    
    # 2. 特征工程
    print("\n2. 特征工程...")
    X, y, feature_names = create_features(df)
    print(f"✓ 特征工程完成: {X.shape[1]} 个特征")
    
    # 3. 模型训练
    print("\n3. 模型训练...")
    models, model_names = train_models(X, y)
    print(f"✓ 模型训练完成: {len(models)} 个模型")
    
    # 4. 模型评估
    print("\n4. 模型评估...")
    results = evaluate_models(models, model_names, X, y)
    print("\n模型性能对比:")
    for model_name, metrics in results.items():
        print(f"  {model_name}: AUC={metrics['auc']:.3f}, F1={metrics['f1']:.3f}")
    
    # 5. 可视化
    print("\n5. 生成可视化图表...")
    create_all_visualizations(df, models['xgb'], X, y, feature_names)
    print("✓ 可视化图表已保存到 visualizations/ 目录")
    
    # 6. 生成分析报告
    print("\n6. 生成分析报告...")
    generate_analysis_report(df, results)
    
    print("\n" + "=" * 60)
    print("客户流失分析项目 - 执行完成")
    print("=" * 60)
    print("\n输出文件:")
    print("  - 模型文件: models/ 目录")
    print("  - 可视化图表: visualizations/ 目录")
    print("  - 分析报告: analysis_report.txt")

def generate_analysis_report(df, results):
    """生成文本分析报告"""
    report = []
    report.append("=" * 60)
    report.append("客户流失分析报告")
    report.append("=" * 60)
    
    # 基础统计
    report.append(f"\n数据集统计:")
    report.append(f"  - 总客户数: {len(df):,}")
    report.append(f"  - 流失客户数: {df['Churn'].sum():,}")
    report.append(f"  - 流失率: {df['Churn'].mean():.2%}")
    
    # 重要发现
    report.append(f"\n重要发现:")
    
    # 合同类型分析
    contract_churn = df.groupby('Contract')['Churn'].mean()
    report.append(f"  1. 合同类型流失率:")
    for contract, rate in contract_churn.items():
        report.append(f"     - {contract}: {rate:.2%}")
    
    # 互联网服务分析
    if 'InternetService' in df.columns:
        internet_churn = df.groupby('InternetService')['Churn'].mean()
        report.append(f"  2. 互联网服务流失率:")
        for service, rate in internet_churn.items():
            report.append(f"     - {service}: {rate:.2%}")
    
    # 费用分析
    if 'MonthlyCharges' in df.columns:
        churned_avg = df[df['Churn'] == 1]['MonthlyCharges'].mean()
        retained_avg = df[df['Churn'] == 0]['MonthlyCharges'].mean()
        report.append(f"  3. 月费用分析:")
        report.append(f"     - 流失客户平均费用: ${churned_avg:.2f}")
        report.append(f"     - 留存客户平均费用: ${retained_avg:.2f}")
    
    # 模型结果
    report.append(f"\n模型性能:")
    best_model = max(results.items(), key=lambda x: x[1]['auc'])
    report.append(f"  最佳模型: {best_model[0]} (AUC: {best_model[1]['auc']:.3f})")
    
    # 业务建议
    report.append(f"\n业务建议:")
    report.append(f"  1. 重点关注月付合同客户，提供长期合同优惠")
    report.append(f"  2. 改善光纤网络服务质量")
    report.append(f"  3. 对高费用客户提供个性化服务")
    report.append(f"  4. 建立客户流失预警系统")
    
    # 保存报告
    report_path = "analysis_report.txt"
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report))
    
    print("✓ 分析报告已生成: analysis_report.txt")

if __name__ == "__main__":
    main()