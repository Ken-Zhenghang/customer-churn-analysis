"""
数据预处理模块
处理原始数据，包括缺失值处理、数据类型转换等
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess_data(filepath):
    """
    加载并预处理数据
    
    Parameters:
    -----------
    filepath : str
        数据文件路径
    
    Returns:
    --------
    df : pandas.DataFrame
        预处理后的数据框
    """
    # 加载数据
    df = pd.read_csv(filepath)
    
    # 基础信息
    print(f"原始数据形状: {df.shape}")
    print(f"列名: {list(df.columns)}")
    
    # 1. 处理缺失值
    print("\n1. 处理缺失值...")
    missing_values = df.isnull().sum()
    if missing_values.sum() > 0:
        print(f"发现缺失值: {missing_values[missing_values > 0]}")
        # 对于 TotalCharges 列，将缺失值替换为 0（可能是新客户）
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['TotalCharges'].fillna(0, inplace=True)
    
    # 2. 处理数据类型
    print("\n2. 处理数据类型...")
    
    # 将 TotalCharges 转换为数值类型
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # 将 SeniorCitizen 转换为分类变量
    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].map({0: 'No', 1: 'Yes'})
    
    # 3. 处理目标变量
    print("\n3. 处理目标变量...")
    if 'Churn' in df.columns:
        # 将目标变量转换为二进制
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        print(f"目标变量分布: {df['Churn'].value_counts().to_dict()}")
    
    # 4. 处理分类变量
    print("\n4. 识别分类变量...")
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    print(f"分类变量: {categorical_cols}")
    
    # 5. 删除不必要的列
    print("\n5. 删除不必要的列...")
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        print("✓ 删除 customerID 列")
    
    # 6. 数据质量检查
    print("\n6. 数据质量检查...")
    print(f"处理后的数据形状: {df.shape}")
    print(f"数据类型分布:")
    print(df.dtypes.value_counts())
    
    # 检查重复值
    duplicates = df.duplicated().sum()
    if duplicates > 0:
        print(f"发现 {duplicates} 个重复行，已删除")
        df = df.drop_duplicates()
    
    return df

def explore_data(df):
    """
    探索性数据分析
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    
    Returns:
    --------
    summary : dict
        数据摘要
    """
    summary = {}
    
    # 基础统计
    summary['shape'] = df.shape
    summary['dtypes'] = df.dtypes.value_counts().to_dict()
    
    # 数值变量统计
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if numeric_cols:
        summary['numeric_stats'] = df[numeric_cols].describe().to_dict()
    
    # 分类变量统计
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if categorical_cols:
        summary['categorical_stats'] = {}
        for col in categorical_cols:
            summary['categorical_stats'][col] = {
                'unique_values': df[col].nunique(),
                'top_value': df[col].mode().iloc[0] if not df[col].mode().empty else None,
                'top_count': df[col].value_counts().iloc[0] if not df[col].value_counts().empty else 0
            }
    
    # 目标变量分析
    if 'Churn' in df.columns:
        summary['target_distribution'] = {
            'churn_rate': df['Churn'].mean(),
            'churn_count': df['Churn'].sum(),
            'retention_count': (df['Churn'] == 0).sum()
        }
    
    return summary

def handle_missing_values(df, strategy='median'):
    """
    处理缺失值
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    strategy : str
        缺失值处理策略 ('mean', 'median', 'mode', 'drop')
    
    Returns:
    --------
    df_clean : pandas.DataFrame
        处理后的数据框
    """
    df_clean = df.copy()
    
    for col in df_clean.columns:
        if df_clean[col].isnull().sum() > 0:
            if strategy == 'mean' and pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col].fillna(df_clean[col].mean(), inplace=True)
            elif strategy == 'median' and pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col].fillna(df_clean[col].median(), inplace=True)
            elif strategy == 'mode':
                df_clean[col].fillna(df_clean[col].mode().iloc[0], inplace=True)
            elif strategy == 'drop':
                df_clean = df_clean.dropna(subset=[col])
    
    return df_clean

def encode_categorical_variables(df, method='label'):
    """
    编码分类变量
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    method : str
        编码方法 ('label', 'onehot')
    
    Returns:
    --------
    df_encoded : pandas.DataFrame
        编码后的数据框
    encoders : dict
        编码器字典
    """
    df_encoded = df.copy()
    encoders = {}
    
    categorical_cols = df_encoded.select_dtypes(include=['object']).columns.tolist()
    
    if method == 'label':
        for col in categorical_cols:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
            encoders[col] = le
    elif method == 'onehot':
        df_encoded = pd.get_dummies(df_encoded, columns=categorical_cols, drop_first=True)
    
    return df_encoded, encoders

if __name__ == "__main__":
    # 测试代码
    print("数据预处理模块测试...")
    # 这里可以添加测试代码