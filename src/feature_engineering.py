"""
特征工程模块
创建新特征、特征选择、特征转换等
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

def create_features(df):
    """
    创建特征矩阵
    
    Parameters:
    -----------
    df : pandas.DataFrame
        预处理后的数据框
    
    Returns:
    --------
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    feature_names : list
        特征名称列表
    """
    print("开始特征工程...")
    
    # 创建数据副本
    df_features = df.copy()
    
    # 分离目标变量
    if 'Churn' in df_features.columns:
        y = df_features['Churn'].values
        df_features = df_features.drop('Churn', axis=1)
    else:
        raise ValueError("数据框中未找到 'Churn' 列")
    
    # 1. 处理分类变量（One-Hot Encoding）
    print("1. 处理分类变量...")
    categorical_cols = df_features.select_dtypes(include=['object']).columns.tolist()
    print(f"  分类变量: {categorical_cols}")
    
    if categorical_cols:
        df_encoded = pd.get_dummies(df_features, columns=categorical_cols, drop_first=True)
    else:
        df_encoded = df_features
    
    # 2. 创建新特征
    print("2. 创建新特征...")
    df_encoded = create_new_features(df_encoded, df)
    
    # 3. 特征缩放
    print("3. 特征缩放...")
    X_scaled, scaler = scale_features(df_encoded.values)
    
    # 获取特征名称
    feature_names = df_encoded.columns.tolist()
    
    print(f"✓ 特征工程完成: {X_scaled.shape[1]} 个特征")
    return X_scaled, y, feature_names

def create_new_features(df_encoded, original_df):
    """
    创建新特征
    
    Parameters:
    -----------
    df_encoded : pandas.DataFrame
        编码后的数据框
    original_df : pandas.DataFrame
        原始数据框
    
    Returns:
    --------
    df_with_new_features : pandas.DataFrame
        包含新特征的数据框
    """
    df_new = df_encoded.copy()
    
    # 如果原始数据中有相关列，创建新特征
    if 'tenure' in original_df.columns and 'MonthlyCharges' in original_df.columns:
        # 客户生命周期价值（粗略估计）
        df_new['customer_lifetime_value'] = original_df['tenure'] * original_df['MonthlyCharges']
        
        # 平均每月费用（如果 TotalCharges 存在）
        if 'TotalCharges' in original_df.columns:
            df_new['avg_monthly_charge'] = original_df['TotalCharges'] / np.maximum(original_df['tenure'], 1)
    
    if 'tenure' in original_df.columns:
        # 客户分组：新客户、稳定客户、老客户
        df_new['customer_segment'] = pd.cut(
            original_df['tenure'],
            bins=[0, 12, 36, float('inf')],
            labels=['new', 'stable', 'loyal']
        )
        # 转换为虚拟变量
        df_new = pd.get_dummies(df_new, columns=['customer_segment'], drop_first=True)
    
    # 服务数量特征（如果相关列存在）
    service_columns = ['PhoneService', 'MultipleLines', 'InternetService', 
                      'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                      'TechSupport', 'StreamingTV', 'StreamingMovies']
    
    existing_service_cols = [col for col in service_columns if col in original_df.columns]
    if existing_service_cols:
        # 计算活跃服务数量
        service_counts = (original_df[existing_service_cols] == 'Yes').sum(axis=1)
        df_new['active_services_count'] = service_counts
    
    return df_new

def scale_features(X, method='standard'):
    """
    特征缩放
    
    Parameters:
    -----------
    X : numpy.ndarray
        特征矩阵
    method : str
        缩放方法 ('standard', 'minmax')
    
    Returns:
    --------
    X_scaled : numpy.ndarray
        缩放后的特征矩阵
    scaler : object
        缩放器对象
    """
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"不支持的缩放方法: {method}")
    
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

def select_features(X, y, k=20, method='f_classif'):
    """
    特征选择
    
    Parameters:
    -----------
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    k : int
        选择的特征数量
    method : str
        选择方法 ('f_classif', 'mutual_info')
    
    Returns:
    --------
    X_selected : numpy.ndarray
        选择后的特征矩阵
    selected_indices : list
        选择的特征索引
    """
    if method == 'f_classif':
        selector = SelectKBest(score_func=f_classif, k=min(k, X.shape[1]))
    elif method == 'mutual_info':
        selector = SelectKBest(score_func=mutual_info_classif, k=min(k, X.shape[1]))
    else:
        raise ValueError(f"不支持的选择方法: {method}")
    
    X_selected = selector.fit_transform(X, y)
    selected_indices = selector.get_support(indices=True)
    
    return X_selected, selected_indices

def create_interaction_features(df, feature_pairs):
    """
    创建交互特征
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    feature_pairs : list of tuples
        要创建交互的特征对
    
    Returns:
    --------
    df_with_interactions : pandas.DataFrame
        包含交互特征的数据框
    """
    df_interactions = df.copy()
    
    for feat1, feat2 in feature_pairs:
        if feat1 in df.columns and feat2 in df.columns:
            interaction_name = f"{feat1}_x_{feat2}"
            if pd.api.types.is_numeric_dtype(df[feat1]) and pd.api.types.is_numeric_dtype(df[feat2]):
                df_interactions[interaction_name] = df[feat1] * df[feat2]
            else:
                # 对于分类变量，创建组合特征
                df_interactions[interaction_name] = df[feat1].astype(str) + "_" + df[feat2].astype(str)
    
    return df_interactions

def handle_imbalanced_data(X, y, method='smote'):
    """
    处理类别不平衡
    
    Parameters:
    -----------
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    method : str
        处理方法 ('smote', 'undersample', 'oversample')
    
    Returns:
    --------
    X_resampled : numpy.ndarray
        重采样后的特征矩阵
    y_resampled : numpy.ndarray
        重采样后的目标变量
    """
    from collections import Counter
    print(f"原始类别分布: {Counter(y)}")
    
    if method == 'smote':
        from imblearn.over_sampling import SMOTE
        smote = SMOTE(random_state=42)
        X_resampled, y_resampled = smote.fit_resample(X, y)
    elif method == 'undersample':
        from imblearn.under_sampling import RandomUnderSampler
        rus = RandomUnderSampler(random_state=42)
        X_resampled, y_resampled = rus.fit_resample(X, y)
    elif method == 'oversample':
        from imblearn.over_sampling import RandomOverSampler
        ros = RandomOverSampler(random_state=42)
        X_resampled, y_resampled = ros.fit_resample(X, y)
    else:
        raise ValueError(f"不支持的处理方法: {method}")
    
    print(f"重采样后类别分布: {Counter(y_resampled)}")
    return X_resampled, y_resampled

def get_feature_importance(X, y, feature_names, model_type='random_forest'):
    """
    获取特征重要性
    
    Parameters:
    -----------
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    feature_names : list
        特征名称列表
    model_type : str
        模型类型 ('random_forest', 'xgboost')
    
    Returns:
    --------
    importance_df : pandas.DataFrame
        特征重要性数据框
    """
    if model_type == 'random_forest':
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
    elif model_type == 'xgboost':
        from xgboost import XGBClassifier
        model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
    
    model.fit(X, y)
    
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        raise ValueError("模型没有特征重要性属性")
    
    # 创建重要性数据框
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    return importance_df

if __name__ == "__main__":
    # 测试代码
    print("特征工程模块测试...")
    # 这里可以添加测试代码