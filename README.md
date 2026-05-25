# Customer Churn Analysis

## 项目概述
本项目是一个端到端的客户流失分析项目，使用 Kaggle 的 Telco Customer Churn 数据集。通过数据探索、特征工程、机器学习建模和可视化分析，识别影响客户流失的关键因素，并构建预测模型来预测客户流失风险。

## 数据集
- **数据集来源**: Kaggle Telco Customer Churn Dataset
- **数据描述**: 包含 7043 名电信客户的信息，21 个特征
- **目标变量**: Churn (客户是否流失)
- **数据特征**: 包括人口统计信息、账户信息、服务订阅、费用等

## 项目结构
```
customer-churn-analysis/
├── data/                    # 数据目录
│   ├── raw/                # 原始数据
│   └── processed/          # 处理后的数据
├── notebooks/              # Jupyter Notebook 分析
│   └── churn_analysis.ipynb
├── src/                    # Python 源代码
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── visualization.py
├── models/                 # 训练好的模型
├── visualizations/         # 生成的图表
├── requirements.txt        # 项目依赖
└── README.md
```

## 技术栈
- **数据处理**: Pandas, NumPy
- **可视化**: Matplotlib, Seaborn, Plotly
- **机器学习**: Scikit-learn, XGBoost, LightGBM
- **模型评估**: ROC-AUC, Precision-Recall, Confusion Matrix
- **开发环境**: Jupyter Notebook, Python 3.8+

## 分析方法

### 1. 数据探索性分析 (EDA)
- 数据质量检查：缺失值、异常值、数据类型
- 目标变量分布分析
- 特征分布可视化
- 特征相关性分析

### 2. 特征工程
- 分类变量编码（One-Hot Encoding, Label Encoding）
- 数值特征标准化/归一化
- 特征选择：相关性分析、特征重要性
- 创建新特征：客户生命周期价值、服务使用时长等

### 3. 模型构建
- **基准模型**: Logistic Regression
- **集成方法**: Random Forest, XGBoost, LightGBM
- **模型优化**: 超参数调优（GridSearchCV, RandomizedSearchCV）
- **模型评估**: 交叉验证、学习曲线

### 4. 模型评估
- **分类指标**: Accuracy, Precision, Recall, F1-Score
- **概率指标**: ROC-AUC, Precision-Recall Curve
- **业务指标**: Lift Chart, Cumulative Gain
- **可解释性**: SHAP 值分析、特征重要性

## 关键发现
1. **流失率**: 数据集中的客户流失率为 26.5%
2. **重要特征**: 
   - 合同类型（Month-to-month 合同流失率最高）
   - 互联网服务类型（Fiber optic 用户流失率较高）
   - 每月费用（流失客户平均费用更高）
   - 客户服务时长（新客户流失风险更高）
3. **模型效果**: XGBoost 模型表现最佳，AUC 达到 0.85

## 业务建议
1. **合同策略**: 鼓励客户签订长期合同
2. **服务优化**: 改善光纤网络服务质量
3. **客户关怀**: 加强对新客户的关注和支持
4. **预警系统**: 基于模型建立客户流失预警机制

## 快速开始

### 1. 环境设置
```bash
# 克隆项目
git clone <repository-url>
cd customer-churn-analysis

# 创建虚拟环境
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 运行分析
```bash
# 运行完整的分析流程
python src/main.py

# 或打开 Jupyter Notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

### 3. 下载数据
数据集需要从 [Kaggle Telco Customer Churn](https://www.kaggle.com/blastchar/telco-customer-churn) 下载，将 `WA_Fn-UseC_-Telco-Customer-Churn.csv` 文件放置在 `data/raw/` 目录下。

## 依赖安装
```bash
pip install pandas numpy matplotlib seaborn plotly scikit-learn xgboost lightgbm jupyter notebook
```

## 结果展示
项目包含以下可视化结果：
1. 客户流失分布图
2. 特征重要性排名
3. ROC 曲线对比
4. SHAP 特征贡献图
5. 客户分群分析

## 后续改进
1. 添加实时预测 API
2. 集成更多外部数据源
3. 开发交互式仪表板
4. 实现自动化模型重训练

## 许可证
MIT License

## 作者
[Your Name]
[Your Contact Information]