"""
可视化模块
生成数据分析和模型评估的可视化图表
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')
import os

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'DejaVu Sans']  # macOS 兼容
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_palette("husl")

def create_all_visualizations(df, best_model, X, y, feature_names, output_dir='visualizations'):
    """
    创建所有可视化图表
    
    Parameters:
    -----------
    df : pandas.DataFrame
        原始数据框
    best_model : object
        最佳模型
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    feature_names : list
        特征名称列表
    output_dir : str
        输出目录
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("开始生成可视化图表...")
    
    # 1. 数据分布可视化
    print("1. 生成数据分布图表...")
    plot_data_distributions(df, output_dir)
    
    # 2. 特征相关性热图
    print("2. 生成特征相关性热图...")
    plot_correlation_heatmap(df, output_dir)
    
    # 3. 模型性能可视化
    print("3. 生成模型性能图表...")
    plot_model_performance(best_model, X, y, output_dir)
    
    # 4. 特征重要性可视化
    print("4. 生成特征重要性图表...")
    plot_feature_importance(best_model, feature_names, output_dir)
    
    # 5. SHAP 值分析（如果可用）
    print("5. 生成SHAP分析图表...")
    try:
        plot_shap_analysis(best_model, X, feature_names, output_dir)
    except Exception as e:
        print(f"  SHAP分析跳过: {e}")
    
    # 6. 客户分群可视化
    print("6. 生成客户分群图表...")
    plot_customer_segmentation(df, output_dir)
    
    print(f"✓ 所有图表已保存到 {output_dir}/ 目录")

def plot_data_distributions(df, output_dir):
    """
    绘制数据分布图
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    output_dir : str
        输出目录
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    # 1. 目标变量分布
    ax = axes[0]
    churn_counts = df['Churn'].value_counts()
    colors = ['#2E86AB', '#A23B72']
    ax.pie(churn_counts.values, labels=['留存', '流失'], autopct='%1.1f%%', 
           colors=colors, startangle=90)
    ax.set_title('客户流失分布', fontsize=14, fontweight='bold')
    
    # 2. 合同类型分布
    ax = axes[1]
    if 'Contract' in df.columns:
        contract_churn = df.groupby('Contract')['Churn'].mean().sort_values()
        contract_churn.plot(kind='bar', ax=ax, color='#2E86AB')
        ax.set_title('不同合同类型的流失率', fontsize=14, fontweight='bold')
        ax.set_xlabel('合同类型')
        ax.set_ylabel('流失率')
        ax.tick_params(axis='x', rotation=45)
    
    # 3. 互联网服务类型分布
    ax = axes[2]
    if 'InternetService' in df.columns:
        internet_churn = df.groupby('InternetService')['Churn'].mean().sort_values()
        internet_churn.plot(kind='bar', ax=ax, color='#A23B72')
        ax.set_title('不同互联网服务的流失率', fontsize=14, fontweight='bold')
        ax.set_xlabel('互联网服务类型')
        ax.set_ylabel('流失率')
        ax.tick_params(axis='x', rotation=45)
    
    # 4. 月费用分布
    ax = axes[3]
    if 'MonthlyCharges' in df.columns:
        sns.histplot(data=df, x='MonthlyCharges', hue='Churn', 
                    kde=True, ax=ax, palette=colors, alpha=0.6)
        ax.set_title('月费用分布（按流失状态）', fontsize=14, fontweight='bold')
        ax.set_xlabel('月费用 ($)')
        ax.set_ylabel('客户数量')
    
    # 5. 服务时长分布
    ax = axes[4]
    if 'tenure' in df.columns:
        sns.histplot(data=df, x='tenure', hue='Churn', 
                    kde=True, ax=ax, palette=colors, alpha=0.6)
        ax.set_title('服务时长分布（按流失状态）', fontsize=14, fontweight='bold')
        ax.set_xlabel('服务时长（月）')
        ax.set_ylabel('客户数量')
    
    # 6. 支付方式分布
    ax = axes[5]
    if 'PaymentMethod' in df.columns:
        payment_churn = df.groupby('PaymentMethod')['Churn'].mean().sort_values()
        payment_churn.plot(kind='bar', ax=ax, color='#F18F01')
        ax.set_title('不同支付方式的流失率', fontsize=14, fontweight='bold')
        ax.set_xlabel('支付方式')
        ax.set_ylabel('流失率')
        ax.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'data_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_correlation_heatmap(df, output_dir):
    """
    绘制特征相关性热图
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    output_dir : str
        输出目录
    """
    # 选择数值列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if len(numeric_cols) > 1:
        plt.figure(figsize=(12, 10))
        
        # 计算相关性矩阵
        corr_matrix = df[numeric_cols].corr()
        
        # 创建热图
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', 
                   cmap='coolwarm', center=0, square=True,
                   linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        plt.title('特征相关性热图', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
        plt.close()

def plot_model_performance(model, X, y, output_dir):
    """
    绘制模型性能图表
    
    Parameters:
    -----------
    model : object
        训练好的模型
    X : numpy.ndarray
        特征矩阵
    y : numpy.ndarray
        目标变量
    output_dir : str
        输出目录
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. ROC曲线
    ax = axes[0, 0]
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X)[:, 1]
        fpr, tpr, _ = roc_curve(y, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, color='#2E86AB', lw=2, label=f'ROC曲线 (AUC = {roc_auc:.3f})')
        ax.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='随机猜测')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('假正率 (False Positive Rate)')
        ax.set_ylabel('真正率 (True Positive Rate)')
        ax.set_title('ROC曲线', fontsize=14, fontweight='bold')
        ax.legend(loc="lower right")
        ax.grid(True, alpha=0.3)
    
    # 2. 精确率-召回率曲线
    ax = axes[0, 1]
    if hasattr(model, 'predict_proba'):
        precision, recall, _ = precision_recall_curve(y, y_pred_proba)
        pr_auc = auc(recall, precision)
        
        ax.plot(recall, precision, color='#A23B72', lw=2, label=f'PR曲线 (AUC = {pr_auc:.3f})')
        baseline = sum(y) / len(y)
        ax.axhline(y=baseline, color='gray', lw=1, linestyle='--', label='基线')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('召回率 (Recall)')
        ax.set_ylabel('精确率 (Precision)')
        ax.set_title('精确率-召回率曲线', fontsize=14, fontweight='bold')
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
    
    # 3. 混淆矩阵
    ax = axes[1, 0]
    y_pred = model.predict(X)
    cm = confusion_matrix(y, y_pred)
    
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['留存', '流失'])
    disp.plot(cmap='Blues', ax=ax, values_format='d')
    ax.set_title('混淆矩阵', fontsize=14, fontweight='bold')
    
    # 4. 特征重要性（如果可用）
    ax = axes[1, 1]
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[-10:]  # 取最重要的10个特征
        
        ax.barh(range(len(indices)), importances[indices], color='#F18F01')
        ax.set_yticks(range(len(indices)))
        ax.set_yticklabels([f'特征 {i}' for i in indices])
        ax.set_xlabel('特征重要性')
        ax.set_title('Top 10 特征重要性', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='x')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'model_performance.png'), dpi=300, bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feature_names, output_dir, top_n=15):
    """
    绘制特征重要性图表
    
    Parameters:
    -----------
    model : object
        训练好的模型
    feature_names : list
        特征名称列表
    output_dir : str
        输出目录
    top_n : int
        显示前N个重要特征
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        
        # 创建特征重要性数据框
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # 绘制水平条形图
        plt.figure(figsize=(12, 8))
        bars = plt.barh(range(len(importance_df)), importance_df['importance'], 
                       color=plt.cm.viridis(np.linspace(0.3, 0.9, len(importance_df))))
        
        plt.yticks(range(len(importance_df)), importance_df['feature'])
        plt.xlabel('特征重要性', fontsize=12)
        plt.title(f'Top {top_n} 特征重要性排名', fontsize=16, fontweight='bold', pad=20)
        
        # 添加重要性数值
        for i, (importance, feature) in enumerate(zip(importance_df['importance'], importance_df['feature'])):
            plt.text(importance * 1.01, i, f'{importance:.4f}', 
                    va='center', fontsize=10)
        
        plt.gca().invert_yaxis()  # 最重要的在顶部
        plt.grid(True, alpha=0.3, axis='x')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'feature_importance.png'), dpi=300, bbox_inches='tight')
        plt.close()

def plot_shap_analysis(model, X, feature_names, output_dir, sample_size=100):
    """
    绘制SHAP值分析图表
    
    Parameters:
    -----------
    model : object
        训练好的模型
    X : numpy.ndarray
        特征矩阵
    feature_names : list
        特征名称列表
    output_dir : str
        输出目录
    sample_size : int
        采样大小（SHAP计算较慢）
    """
    try:
        import shap
        
        # 采样以减少计算时间
        if len(X) > sample_size:
            X_sample = shap.utils.sample(X, sample_size, random_state=42)
        else:
            X_sample = X
        
        # 创建SHAP解释器
        if hasattr(model, 'predict_proba'):
            explainer = shap.Explainer(model, X_sample, feature_names=feature_names)
            shap_values = explainer(X_sample)
            
            # 1. SHAP摘要图
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=feature_names, show=False)
            plt.title('SHAP特征重要性摘要', fontsize=16, fontweight='bold', pad=20)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'shap_summary.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            # 2. SHAP条形图（平均绝对SHAP值）
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X_sample, feature_names=feature_names, 
                            plot_type="bar", show=False)
            plt.title('平均绝对SHAP值', fontsize=16, fontweight='bold', pad=20)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'shap_bar.png'), dpi=300, bbox_inches='tight')
            plt.close()
            
            print("  ✓ SHAP分析完成")
            
    except ImportError:
        print("  ✗ 未安装shap库，跳过SHAP分析")
    except Exception as e:
        print(f"  ✗ SHAP分析失败: {e}")

def plot_customer_segmentation(df, output_dir):
    """
    绘制客户分群可视化
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    output_dir : str
        输出目录
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    
    # 1. 服务时长 vs 月费用
    ax = axes[0, 0]
    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        scatter = ax.scatter(df['tenure'], df['MonthlyCharges'], 
                           c=df['Churn'], cmap='coolwarm', alpha=0.6, s=30)
        ax.set_xlabel('服务时长（月）')
        ax.set_ylabel('月费用 ($)')
        ax.set_title('服务时长 vs 月费用（按流失状态）', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 添加颜色条
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('流失状态 (0=留存, 1=流失)')
    
    # 2. 总费用 vs 月费用
    ax = axes[0, 1]
    if 'TotalCharges' in df.columns and 'MonthlyCharges' in df.columns:
        scatter = ax.scatter(df['TotalCharges'], df['MonthlyCharges'], 
                           c=df['Churn'], cmap='viridis', alpha=0.6, s=30)
        ax.set_xlabel('总费用 ($)')
        ax.set_ylabel('月费用 ($)')
        ax.set_title('总费用 vs 月费用（按流失状态）', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # 添加颜色条
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('流失状态 (0=留存, 1=流失)')
    
    # 3. 服务数量分布
    ax = axes[1, 0]
    # 计算服务数量（假设服务列包含'Yes'/'No'）
    service_cols = [col for col in df.columns if df[col].dtype == 'object' 
                   and df[col].isin(['Yes', 'No']).any()]
    
    if service_cols:
        service_counts = (df[service_cols] == 'Yes').sum(axis=1)
        sns.histplot(x=service_counts, hue=df['Churn'], ax=ax, 
                    multiple='stack', palette='Set2', bins=range(0, service_counts.max()+2))
        ax.set_xlabel('活跃服务数量')
        ax.set_ylabel('客户数量')
        ax.set_title('活跃服务数量分布（按流失状态）', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # 4. 客户生命周期价值分布
    ax = axes[1, 1]
    if 'tenure' in df.columns and 'MonthlyCharges' in df.columns:
        # 计算粗略的客户生命周期价值
        lifetime_value = df['tenure'] * df['MonthlyCharges']
        
        sns.boxplot(x=df['Churn'], y=lifetime_value, ax=ax, palette='Set3')
        ax.set_xlabel('流失状态 (0=留存, 1=流失)')
        ax.set_ylabel('客户生命周期价值 ($)')
        ax.set_title('客户生命周期价值分布', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'customer_segmentation.png'), dpi=300, bbox_inches='tight')
    plt.close()

def create_interactive_dashboard(df, output_dir):
    """
    创建交互式仪表板（Plotly）
    
    Parameters:
    -----------
    df : pandas.DataFrame
        数据框
    output_dir : str
        输出目录
    """
    try:
        # 1. 流失率仪表板
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('合同类型流失率', '互联网服务流失率', 
                          '支付方式流失率', '客户分组流失率'),
            specs=[[{'type': 'bar'}, {'type': 'bar'}],
                  [{'type': 'bar'}, {'type': 'pie'}]]
        )
        
        # 合同类型流失率
        if 'Contract' in df.columns:
            contract_data = df.groupby('Contract')['Churn'].mean().reset_index()
            fig.add_trace(
                go.Bar(x=contract_data['Contract'], y=contract_data['Churn'],
                      name='合同类型', marker_color='#2E86AB'),
                row=1, col=1
            )
        
        # 互联网服务流失率
        if 'InternetService' in df.columns:
            internet_data = df.groupby('InternetService')['Churn'].mean().reset_index()
            fig.add_trace(
                go.Bar(x=internet_data['InternetService'], y=internet_data['Churn'],
                      name='互联网服务', marker_color='#A23B72'),
                row=1, col=2
            )
        
        # 支付方式流失率
        if 'PaymentMethod' in df.columns:
            payment_data = df.groupby('PaymentMethod')['Churn'].mean().reset_index()
            fig.add_trace(
                go.Bar(x=payment_data['PaymentMethod'], y=payment_data['Churn'],
                      name='支付方式', marker_color='#F18F01'),
                row=2, col=1
            )
        
        # 客户分组（基于服务时长）
        if 'tenure' in df.columns:
            df['tenure_group'] = pd.cut(df['tenure'], bins=[0, 12, 24, 36, float('inf')],
                                       labels=['0-12月', '13-24月', '25-36月', '36+月'])
            tenure_data = df.groupby('tenure_group')['Churn'].mean().reset_index()
            fig.add_trace(
                go.Pie(labels=tenure_data['tenure_group'], values=tenure_data['Churn'],
                      name='服务时长分组', marker_colors=px.colors.sequential.Viridis),
                row=2, col=2
            )
        
        fig.update_layout(height=800, showlegend=False, 
                         title_text="客户流失分析仪表板", title_font_size=20)
        
        # 保存为HTML
        fig.write_html(os.path.join(output_dir, 'interactive_dashboard.html'))
        print("  ✓ 交互式仪表板已生成")
        
    except Exception as e:
        print(f"  ✗ 交互式仪表板生成失败: {e}")

if __name__ == "__main__":
    # 测试代码
    print("可视化模块测试...")
    # 这里可以添加测试代码