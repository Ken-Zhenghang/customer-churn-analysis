"""
模型训练模块
训练和优化机器学习模型
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings('ignore')
import joblib
import os

def train_models(X, y, test_size=0.2, random_state=42):
    """
    训练多个模型
    
    Parameters:
    -----------
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    test_size : float
        测试集比例
    random_state : int
        随机种子
    
    Returns:
    --------
    models : dict
        训练好的模型字典
    model_names : list
        模型名称列表
    """
    print("开始模型训练...")
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"训练集: {X_train.shape}, 测试集: {X_test.shape}")
    print(f"训练集流失率: {y_train.mean():.2%}, 测试集流失率: {y_test.mean():.2%}")
    
    # 定义模型
    models = {
        'logistic': LogisticRegression(
            max_iter=1000, 
            random_state=random_state,
            class_weight='balanced'
        ),
        'random_forest': RandomForestClassifier(
            n_estimators=100,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1
        ),
        'xgboost': XGBClassifier(
            n_estimators=100,
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            scale_pos_weight=len(y_train[y_train==0])/len(y_train[y_train==1])
        ),
        'lightgbm': LGBMClassifier(
            n_estimators=100,
            random_state=random_state,
            class_weight='balanced',
            n_jobs=-1
        ),
        'gradient_boosting': GradientBoostingClassifier(
            n_estimators=100,
            random_state=random_state
        )
    }
    
    model_names = list(models.keys())
    
    # 训练模型
    trained_models = {}
    for name, model in models.items():
        print(f"\n训练 {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model
        
        # 在训练集上的表现
        y_pred = model.predict(X_train)
        y_pred_proba = model.predict_proba(X_train)[:, 1] if hasattr(model, 'predict_proba') else None
        
        train_acc = accuracy_score(y_train, y_pred)
        train_f1 = f1_score(y_train, y_pred)
        
        print(f"  训练集准确率: {train_acc:.3f}")
        print(f"  训练集 F1 分数: {train_f1:.3f}")
        
        if y_pred_proba is not None:
            train_auc = roc_auc_score(y_train, y_pred_proba)
            print(f"  训练集 AUC: {train_auc:.3f}")
    
    # 保存模型
    save_models(trained_models)
    
    return trained_models, model_names

def optimize_hyperparameters(X_train, y_train, model_name='random_forest'):
    """
    优化模型超参数
    
    Parameters:
    -----------
    X_train : numpy.ndarray
        训练特征
    y_train : numpy.ndarray
        训练目标
    model_name : str
        模型名称
    
    Returns:
    --------
    best_model : object
        最优模型
    best_params : dict
        最优参数
    """
    print(f"\n优化 {model_name} 超参数...")
    
    # 定义参数网格
    param_grids = {
        'logistic': {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        },
        'random_forest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 10, 20, 30],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        },
        'xgboost': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1, 0.3],
            'subsample': [0.8, 1.0]
        },
        'lightgbm': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7, -1],
            'learning_rate': [0.01, 0.1, 0.3],
            'num_leaves': [31, 50, 100]
        }
    }
    
    if model_name not in param_grids:
        print(f"没有为 {model_name} 定义参数网格")
        return None, {}
    
    # 创建基础模型
    if model_name == 'logistic':
        base_model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    elif model_name == 'random_forest':
        base_model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
    elif model_name == 'xgboost':
        base_model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    elif model_name == 'lightgbm':
        base_model = LGBMClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
    else:
        return None, {}
    
    # 使用随机搜索（更快）
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_grids[model_name],
        n_iter=20,
        cv=3,
        scoring='roc_auc',
        n_jobs=-1,
        random_state=42,
        verbose=1
    )
    
    random_search.fit(X_train, y_train)
    
    print(f"最佳参数: {random_search.best_params_}")
    print(f"最佳交叉验证 AUC: {random_search.best_score_:.3f}")
    
    return random_search.best_estimator_, random_search.best_params_

def evaluate_models(models, model_names, X, y, cv=5):
    """
    评估模型性能
    
    Parameters:
    -----------
    models : dict
        模型字典
    model_names : list
        模型名称列表
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    cv : int
        交叉验证折数
    
    Returns:
    --------
    results : dict
        评估结果字典
    """
    print("\n评估模型性能...")
    
    results = {}
    
    for name in model_names:
        if name not in models:
            continue
            
        model = models[name]
        print(f"\n评估 {name}...")
        
        # 交叉验证
        cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
        print(f"  交叉验证 AUC: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
        
        # 完整数据集上的表现
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # 计算指标
        metrics = {
            'accuracy': accuracy_score(y, y_pred),
            'precision': precision_score(y, y_pred),
            'recall': recall_score(y, y_pred),
            'f1': f1_score(y, y_pred),
            'cv_auc_mean': cv_scores.mean(),
            'cv_auc_std': cv_scores.std()
        }
        
        if y_pred_proba is not None:
            metrics['auc'] = roc_auc_score(y, y_pred_proba)
        
        # 混淆矩阵
        cm = confusion_matrix(y, y_pred)
        metrics['confusion_matrix'] = cm
        metrics['tn'], metrics['fp'], metrics['fn'], metrics['tp'] = cm.ravel()
        
        print(f"  准确率: {metrics['accuracy']:.3f}")
        print(f"  精确率: {metrics['precision']:.3f}")
        print(f"  召回率: {metrics['recall']:.3f}")
        print(f"  F1分数: {metrics['f1']:.3f}")
        if 'auc' in metrics:
            print(f"  AUC: {metrics['auc']:.3f}")
        
        results[name] = metrics
    
    # 比较模型性能
    print("\n" + "="*50)
    print("模型性能比较:")
    print("="*50)
    print(f"{'模型':<15} {'准确率':<8} {'F1分数':<8} {'AUC':<8}")
    print("-"*50)
    
    for name, metrics in results.items():
        acc = metrics.get('accuracy', 0)
        f1 = metrics.get('f1', 0)
        auc = metrics.get('auc', metrics.get('cv_auc_mean', 0))
        print(f"{name:<15} {acc:<8.3f} {f1:<8.3f} {auc:<8.3f}")
    
    return results

def save_models(models, model_dir='models'):
    """
    保存训练好的模型
    
    Parameters:
    -----------
    models : dict
        模型字典
    model_dir : str
        模型保存目录
    """
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)
    
    for name, model in models.items():
        model_path = os.path.join(model_dir, f'{name}_model.pkl')
        joblib.dump(model, model_path)
        print(f"✓ 保存模型: {model_path}")
    
    print(f"所有模型已保存到 {model_dir}/ 目录")

def load_models(model_dir='models'):
    """
    加载保存的模型
    
    Parameters:
    -----------
    model_dir : str
        模型目录
    
    Returns:
    --------
    models : dict
        加载的模型字典
    """
    models = {}
    
    if not os.path.exists(model_dir):
        print(f"模型目录不存在: {model_dir}")
        return models
    
    for file in os.listdir(model_dir):
        if file.endswith('.pkl'):
            model_path = os.path.join(model_dir, file)
            model_name = file.replace('_model.pkl', '')
            try:
                models[model_name] = joblib.load(model_path)
                print(f"✓ 加载模型: {model_name}")
            except Exception as e:
                print(f"✗ 加载模型失败 {model_name}: {e}")
    
    return models

def create_ensemble_model(models, X, y, method='voting'):
    """
    创建集成模型
    
    Parameters:
    -----------
    models : dict
        基础模型字典
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    method : str
        集成方法 ('voting', 'stacking')
    
    Returns:
    --------
    ensemble_model : object
        集成模型
    """
    from sklearn.ensemble import VotingClassifier, StackingClassifier
    
    # 准备基础模型列表
    estimators = [(name, model) for name, model in models.items() 
                  if hasattr(model, 'predict_proba')]
    
    if method == 'voting':
        ensemble_model = VotingClassifier(
            estimators=estimators,
            voting='soft',  # 使用概率投票
            n_jobs=-1
        )
    elif method == 'stacking':
        from sklearn.linear_model import LogisticRegression
        ensemble_model = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(),
            cv=5,
            n_jobs=-1
        )
    else:
        raise ValueError(f"不支持的集成方法: {method}")
    
    print(f"训练 {method} 集成模型...")
    ensemble_model.fit(X, y)
    
    return ensemble_model

if __name__ == "__main__":
    # 测试代码
    print("模型训练模块测试...")
    # 这里可以添加测试代码