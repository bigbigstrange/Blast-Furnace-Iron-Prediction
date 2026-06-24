# 高炉铁次预测（AI+钢铁）

全球校园人工智能算法精英大赛 · 高炉出铁量 / 出铁时长预测 baseline。

## 项目简介

基于多表时序特征工程 + LightGBM 级联回归，在铁次开铁时刻预测：

- **出铁量**（吨）
- **出铁时长**（分钟）

## 快速开始

```bash
cd code
pip install -r requirements.txt

# 1. 将赛题数据放入 code/Datasets/（见 Datasets/README.md）
# 2. 训练
python run_train.py

# 3. 初赛推理
python run_predict.py --test test_a --output result.csv
```

详细说明见 [code/README.md](code/README.md)。

## 目录结构

```
.
├── code/
│   ├── src/              # 特征工程、训练、推理
│   ├── run_train.py
│   ├── run_predict.py
│   └── requirements.txt
├── code/Datasets/        # 赛题数据（本地放置，不纳入 Git）
└── README.md
```

## 数据说明

赛题 CSV 数据**不包含在本仓库中**。克隆后请自行下载官方数据包，并按 `code/Datasets/README.md` 放置。

> 注意：赛题数据禁止公开传播，建议仓库设为 **Private**，或确保 `.gitignore` 已排除数据目录。

## 提交比赛

将 `code/outputs/result.csv` 单独打包为 ZIP（包内文件名必须为 `result.csv`），按赛题要求命名后上传平台。

## License

代码仅供学习与研究；赛题数据版权归赛事主办方所有。
