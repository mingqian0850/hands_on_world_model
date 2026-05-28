# Data Directory

把 Grid World visual transition 数据集放在这里，例如：

```text
data/
└── dataset/
    ├── metadata.json
    └── frames/
        ├── ep000_step0000.png
        ├── ep000_step0001.png
        └── ...
```

训练脚本默认读取：

```bash
python train/train_diffusion.py --data_dir data/dataset
```

也可以直接指向项目外部的数据集目录。
