#!/usr/bin/env python3
"""
生成示例客户流失数据
用于在没有 Kaggle 数据集时测试项目
"""

import pandas as pd
import numpy as np
import os

def generate_sample_data(n_samples=1000, output_path="data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"):
    """
    生成模拟的客户流失数据
    
    Parameters:
    -----------
    n_samples : int
        样本数量
    output_path : str
        输出文件路径
    """
    np.random.seed(42)
    
    # 生成客户ID
    customer_ids = [f"{i:04d}-{''.join(np.random.choice(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'), 5))}" 
                   for i in range(n_samples)]
    
    # 生成特征
    data = {
        'customerID': customer_ids,
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.8, 0.2]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(0, 73, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.4, 0.5, 0.1]),
        'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.35, 0.45, 0.2]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.3, 0.5, 0.2]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.4, 0.4, 0.2]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.25, 0.2]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
        'PaymentMethod': np.random.choice(
            ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'],
            n_samples, p=[0.35, 0.25, 0.2, 0.2]
        ),
        'MonthlyCharges': np.round(np.random.uniform(18.25, 118.75, n_samples), 2),
    }
    
    # 计算 TotalCharges
    data['TotalCharges'] = np.round(data['MonthlyCharges'] * data['tenure'], 2)
    
    # 生成目标变量（基于特征逻辑）
    churn_prob = np.zeros(n_samples)
    
    # 月付合同更容易流失
    churn_prob += (data['Contract'] == 'Month-to-month').astype(float) * 0.3
    churn_prob += (data['Contract'] == 'One year').astype(float) * 0.1
    
    # 光纤网络更容易流失
    churn_prob += (data['InternetService'] == 'Fiber optic').astype(float) * 0.15
    
    # 新客户更容易流失
    churn_prob += (data['tenure'] < 12).astype(float) * 0.2
    
    # 高费用更容易流失
    churn_prob += (data['MonthlyCharges'] > 70).astype(float) * 0.1
    
    # 电子支票支付更容易流失
    churn_prob += (data['PaymentMethod'] == 'Electronic check').astype(float) * 0.1
    
    # 添加随机噪声
    churn_prob += np.random.normal(0, 0.1, n_samples)
    
    # 转换为二进制
    data['Churn'] = (churn_prob > 0.4).astype(str)
    data['Churn'] = data['Churn'].map({'True': 'Yes', 'False': 'No'})
    
    # 创建数据框
    df = pd.DataFrame(data)
    
    # 确保目录存在
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # 保存数据
    df.to_csv(output_path, index=False)
    
    print(f"✓ 示例数据已生成: {output_path}")
    print(f"  样本数量: {len(df)}")
    print(f"  特征数量: {len(df.columns)}")
    print(f"  流失率: {(df['Churn'] == 'Yes').mean():.2%}")
    
    return df

if __name__ == "__main__":
    # 生成示例数据
    df = generate_sample_data(n_samples=1000)
    
    # 显示数据信息
    print(f"\n数据预览:")
    print(df.head())
    print(f"\n数据统计:")
    print(df.describe())