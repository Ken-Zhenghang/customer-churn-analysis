#!/usr/bin/env python3
"""
测试项目结构是否完整
"""

import os
import sys

def check_project_structure():
    """检查项目结构完整性"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    required_files = [
        'README.md',
        'requirements.txt',
        'setup.py',
        '.gitignore',
        'notebooks/churn_analysis.ipynb',
        'src/__init__.py',
        'src/main.py',
        'src/data_preprocessing.py',
        'src/feature_engineering.py',
        'src/model_training.py',
        'src/visualization.py',
        'src/generate_sample_data.py'
    ]
    
    print("检查项目结构完整性...")
    missing_files = []
    
    for file_path in required_files:
        full_path = os.path.join(base_path, file_path)
        if os.path.exists(full_path):
            print(f"✓ {file_path}")
        else:
            print(f"✗ {file_path} (缺失)")
            missing_files.append(file_path)
    
    if missing_files:
        print(f"\n警告: 缺失 {len(missing_files)} 个文件")
        return False
    else:
        print(f"\n✓ 所有文件都存在")
        return True

def check_directory_structure():
    """检查目录结构"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    required_dirs = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'models',
        'visualizations'
    ]
    
    print("\n检查目录结构...")
    missing_dirs = []
    
    for dir_path in required_dirs:
        full_path = os.path.join(base_path, dir_path)
        if os.path.exists(full_path):
            print(f"✓ {dir_path}/")
        else:
            print(f"✗ {dir_path}/ (缺失)")
            missing_dirs.append(dir_path)
    
    if missing_dirs:
        print(f"\n警告: 缺失 {len(missing_dirs)} 个目录")
        return False
    else:
        print(f"\n✓ 所有目录都存在")
        return True

def create_missing_directories():
    """创建缺失的目录"""
    base_path = os.path.dirname(os.path.abspath(__file__))
    required_dirs = [
        'data/raw',
        'data/processed',
        'models',
        'visualizations'
    ]
    
    print("\n创建缺失的目录...")
    for dir_path in required_dirs:
        full_path = os.path.join(base_path, dir_path)
        if not os.path.exists(full_path):
            os.makedirs(full_path, exist_ok=True)
            print(f"✓ 创建: {dir_path}/")

def main():
    """主函数"""
    print("=" * 50)
    print("Customer Churn Analysis - 项目完整性检查")
    print("=" * 50)
    
    # 检查项目结构
    files_ok = check_project_structure()
    dirs_ok = check_directory_structure()
    
    # 创建缺失目录
    create_missing_directories()
    
    # 最终状态
    print("\n" + "=" * 50)
    print("项目状态总结:")
    print("=" * 50)
    
    if files_ok and dirs_ok:
        print("✓ 项目结构完整")
        print("✓ 所有文件和目录都存在")
        print("✓ 项目已准备好使用")
    else:
        print("⚠️ 项目结构不完整")
        print("  请检查缺失的文件和目录")
    
    # 显示项目信息
    base_path = os.path.dirname(os.path.abspath(__file__))
    print(f"\n项目路径: {base_path}")
    print(f"项目大小: {sum(os.path.getsize(os.path.join(dirpath, filename)) for dirpath, dirnames, filenames in os.walk(base_path) for filename in filenames) / 1024:.1f} KB")
    
    print("\n使用说明:")
    print("  1. 从 Kaggle 下载数据集到 data/raw/ 目录")
    print("  2. 运行: python src/main.py")
    print("  3. 或打开: notebooks/churn_analysis.ipynb")
    print("=" * 50)

if __name__ == "__main__":
    main()