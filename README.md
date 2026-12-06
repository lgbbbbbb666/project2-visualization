# Project 2 - Visualization

## 👤 学生信息
- 姓名：林冠彪
- 学号：2025681040
- 专业：人工智能
## 🚀 运行复现
1. 安装依赖：
   pip install -r requirements.txt
2. 生成所有可视化图像：
   python main.py --completed
3. 所有生成的图像将保存在 `outputs/` 目录下。

## 📁 项目结构
- `main.py`: 数据准备、模型训练流水线。
- `tasks.py`: 负责可视化的核心函数（Task 1-4）。
- `outputs/`: 包含生成的 6 张核心图表。

## 🌟 个人扩展 (Task 4)
在 `tasks.py` 中，我实现并扩展了 `plot_combined_3d` 函数，旨在将 3D 决策平面与概率探针叠加，以直观展示模型不确定性（概率接近 0.5 的区域与平面的几何关系）。
