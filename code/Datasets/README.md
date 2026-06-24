# 数据目录说明

本目录用于存放赛事官方数据，**请勿上传到公开 GitHub 仓库**（赛题数据仅限比赛研究使用）。

## 目录结构

将官方数据包解压后，按以下结构放置：

```
Datasets/初赛数据集/
├── train/
│   ├── train_samples.csv
│   ├── operation_hourly.csv
│   ├── burden_change.csv
│   ├── tap_history_train.csv
│   └── data_dictionary.xlsx
└── test/
    ├── test_a_samples.csv
    ├── test_b_samples.csv
    └── result_template.csv
```

## 获取数据

请从赛事官网或官方渠道下载数据包，解压到本目录即可运行训练与推理脚本。
