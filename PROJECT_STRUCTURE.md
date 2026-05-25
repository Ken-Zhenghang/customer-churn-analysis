# Customer Churn Analysis - 项目结构

## 目录结构
```
customer-churn-analysis/
├── README.md                   # 项目主文档
├── requirements.txt            # Python 依赖
├── setup.py                    # 项目安装配置
├── .gitignore                  # Git 忽略文件
│
├── data/                       # 数据目录
│   ├── raw/                    # 原始数据（Kaggle数据集）
│   └── processed/              # 处理后的数据
│
├── notebooks/                  # Jupyter Notebooks
│   └── churn_analysis.ipynb    # 主分析Notebook
│
├── src/                        # 源代码
│   ├── __init__.py             # 包初始化文件
│   ├── main.py                 # 主入口脚本
│   ├── data_preprocessing.py   # 数据预处理模块
│   ├── feature_engineering.py  # 特征工程模块
│   ├── model_training.py       # 模型训练模块
│   ├── visualization.py        # 可视化模块
│   └── generate_sample_data.py # 示例数据生成脚本
│
├── models/                     # 训练好的模型（运行时生成）
├── visualizations/             # 可视化图表（运行时生成）
└── analysis_report.txt         # 分析报告（运行时生成）
```

## 文件说明

### 核心文件
1. **README.md** - 项目完整文档，包含：
   - 项目概述和背景
   - 数据集说明
   - 技术栈和依赖
   - 安装和使用指南
   - 分析方法和结果
   - 业务建议

2. **requirements.txt** - Python依赖包列表
3. **setup.py** - 项目安装配置

### 源代码模块
1. **main.py** - 主入口脚本，执行完整分析流程
2. **data_preprocessing.py** - 数据加载、清洗、转换
3. **feature_engineering.py** - 特征创建、选择、缩放
4. **model_training.py** - 模型训练、评估、优化
5. **visualization.py** - 数据可视化和图表生成
6. **generate_sample_data.py** - 示例数据生成（用于测试）

### 分析文件
1. **churn_analysis.ipynb** - 完整的Jupyter Notebook分析
   - 数据探索性分析（EDA）
   - 特征工程
   - 模型训练和评估
   - 结果可视化和解释

## 使用指南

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

### 2. 数据准备
- 从 Kaggle 下载数据集：https://www.kaggle.com/blastchar/telco-customer-churn
- 将 `WA_Fn-UseC_-Telco-Customer-Churn.csv` 放置在 `data/raw/` 目录
- 或运行 `python src/generate_sample_data.py` 生成示例数据

### 3. 运行分析
```bash
# 运行完整分析流程
python src/main.py

# 或使用Jupyter Notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

### 4. 输出文件
运行后会在以下目录生成文件：
- **models/** - 训练好的模型文件（.pkl格式）
- **visualizations/** - 可视化图表（PNG格式）
- **analysis_report.txt** - 文本分析报告

## 技术特点

### 1. 模块化设计
- 每个功能模块独立，便于维护和测试
- 清晰的代码结构和文档
- 可复用的函数和类

### 2. 完整的分析流程
- 数据预处理 → 特征工程 → 模型训练 → 评估 → 可视化
- 支持多种机器学习算法
- 详细的模型解释和业务洞察

### 3. 生产就绪
- 错误处理和日志记录
- 配置管理和环境隔离
- 可扩展的架构设计

### 4. 文档完整
- 详细的代码注释
- 完整的项目文档
- 示例和测试代码

## 扩展建议

### 1. 添加新功能
- 实时预测API
- 自动化模型重训练
- 交互式仪表板

### 2. 性能优化
- 分布式计算支持
- 模型压缩和加速
- 缓存机制

### 3. 监控和维护
- 模型性能监控
- 数据质量检查
- 自动化测试

## 许可证
MIT License