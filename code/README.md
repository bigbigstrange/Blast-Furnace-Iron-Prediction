# 高炉铁次预测 — LightGBM Baseline

基于多表时序特征工程 + LightGBM 级联回归的单铁次出铁量/出铁时长预测 baseline。

## 目录结构

```
code/
├── Datasets/初赛数据集/     # 官方数据（train / test）
├── src/
│   ├── config.py            # 路径与超参数
│   ├── data_loader.py       # 数据读取
│   ├── metrics.py           # WMAPE / Score 评估
│   ├── train.py             # 训练与验证
│   ├── predict.py           # 测试推理
│   └── features/
│       ├── history.py       # 历史铁次特征
│       ├── process.py       # 小时级炉况特征
│       ├── burden.py        # 变料特征
│       └── builder.py       # 特征总装
├── models/                  # 训练产出模型（运行后生成）
├── outputs/                 # 验证指标、result.csv（运行后生成）
├── run_train.py
├── run_predict.py
└── requirements.txt
```

## 环境安装

```bash
cd code
pip install -r requirements.txt
```

要求 Python 3.10+。

## 训练

默认以 **2024-11-01** 为验证集起点（3–10 月训练，11 月验证）：

```bash
cd code
python run_train.py
```

自定义验证起始日期：

```bash
python run_train.py --val-start 2024-10-01
```

训练完成后输出：
- `models/iron_model.pkl` / `time_model.pkl` — LightGBM 模型（主存储，兼容中文路径）
- `models/model_meta.json` — 特征列名与验证指标
- `outputs/feature_importance_*.csv` — 特征重要性

> 若项目路径含中文，LightGBM 原生 `.txt` 模型可能无法写入，已自动降级为 pickle 存储。

## 推理

```bash
python run_predict.py --test test_a --output result.csv
```

生成 `outputs/result.csv`，字段：`sample_id`, `pred_tap_iron`, `pred_tap_time_len`。

复赛：

```bash
python run_predict.py --test test_b --output result.csv
```

## 特征说明

| 模块 | 来源 | 要点 |
|------|------|------|
| history | tap_history_train | 前 N 次出铁量/时长、同铁口历史、24h/48h 累计铁量 |
| process | operation_hourly | 1/6/24/72h 窗口统计 + 6h 斜率 + 机理组合特征 |
| burden | burden_change | asof 最近变料 + 变化量 + 滞后小时 |
| time | reference_time | 小时、星期、月份 |

## 建模策略

1. **出铁量模型**：LightGBM 回归，独立特征集
2. **出铁时长模型**：级联结构，额外加入 `iron_hint`（训练用真实铁量，推理用预测铁量）
3. **测试推理**：按时间顺序 sequential 更新历史库（模拟真实部署）
4. **后处理**：物理范围 clip + 铁量/时长比例软约束

## 评估指标

```
WMAPE_iron = Σ|pred - true| / Σ|true|
WMAPE_time = Σ|pred - true| / Σ|true|
Score_main = 100 × (1 - 0.5×WMAPE_iron - 0.5×WMAPE_time)
```

## 注意事项

- 特征构建严格遵守 `reference_time` 及之前数据，不使用未来信息
- 测试集无标签，历史库初始为 `tap_history_train.csv`（训练期实绩）
- 推理时按时间顺序将预测结果追加进历史，供后续样本使用
