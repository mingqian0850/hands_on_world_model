# Mini Diffusion World Model

这是一个 hands-on 教学型 PyTorch 项目，用 Grid World 图片 transition 学习一个极简 visual world model：

```text
obs_t + action_t -> obs_next
```

模型形式是 action-conditioned DDPM/DDIM。训练时只使用 `obs_t` 图片和 `action_t` 作为条件，`state_t`、`state_next`、`hit_boundary` 只用于 debug 和 evaluation。

这个项目故意没有使用 HuggingFace diffusers。DDPM 关键公式和 U-Net 关键连接处用 `TODO` / `HINT` / `raise NotImplementedError` 留空，方便你自己补全。

## 1. 安装依赖

建议在虚拟环境中运行：

```bash
cd mini_diffusion_world_model
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

如果使用 Linux/macOS：

```bash
source .venv/bin/activate
```

## 2. 数据集位置

数据集应类似：

```text
data/
└── dataset/
    ├── metadata.json
    └── frames/
        ├── ep000_step0000.png
        ├── ep000_step0001.png
        └── ...
```

`metadata.json` 中 transition 示例：

```json
{
  "episode_id": 0,
  "step": 0,
  "obs_t_path": "frames/ep000_step0000.png",
  "action": "right",
  "obs_next_path": "frames/ep000_step0001.png",
  "state_t": [3, 4],
  "state_next": [4, 4],
  "hit_boundary": false
}
```

## 3. 先补全 TODO

核心学习入口在：

- `train/unet.py`
  - `SinusoidalTimeEmbedding.forward`
  - `ResBlock.forward`
  - `DownBlock.forward`
  - `UpBlock.forward`
- `train/diffusion.py`
  - `q_sample`
  - `predict_x0_from_noise`
  - `p_sample`
  - `ddim_sample`
  - `training_losses`

这些位置现在会明确抛出 `NotImplementedError`。这是预期行为，避免公式没写完时静默训练出错误模型。

## 4. 训练

补全 TODO 后运行：

```bash
python train/train_diffusion.py ^
  --data_dir data/dataset ^
  --image_size 64 ^
  --epochs 20 ^
  --batch_size 32 ^
  --lr 1e-4 ^
  --timesteps 1000 ^
  --save_path models/gridworld_ddpm.pt
```

训练目标是 epsilon prediction：

```text
true obs_next -> add noise at timestep t -> noisy_obs_next
model(noisy_obs_next, obs_t, action, t) -> predicted_noise
loss = MSE(predicted_noise, true_noise)
```

## 5. 单步采样

给定当前帧和动作，生成预测下一帧：

```bash
python train/sample_next_frame.py ^
  --checkpoint models/gridworld_ddpm.pt ^
  --obs_t data/dataset/frames/ep000_step0000.png ^
  --action right ^
  --output outputs/pred_obs_next.png ^
  --method ddim ^
  --sampling_steps 50
```

## 6. 评估

从数据集中随机采样 transition，保存对比图：

```bash
python train/evaluate.py ^
  --data_dir data/dataset ^
  --checkpoint models/gridworld_ddpm.pt ^
  --output_dir outputs/eval ^
  --num_samples 8 ^
  --method ddim
```

输出图像格式：

```text
obs_t | action label | ground truth obs_next | predicted obs_next
```

## 7. 多步 Rollout

反复使用模型预测下一帧：

```bash
python train/rollout.py ^
  --checkpoint models/gridworld_ddpm.pt ^
  --initial_obs data/dataset/frames/ep000_step0000.png ^
  --actions right,right,down,left,up ^
  --output_dir outputs/rollout ^
  --method ddim
```

注意：rollout 会把模型预测帧作为下一步输入，所以误差会逐步累积。这正是 learned world model 的关键挑战之一。

## 8. 和 DIAMOND-style World Model 的关系

这个项目是极简教学版，不是完整 DIAMOND：

- 相同点：学习视觉动态，目标是 `obs_t + action_t -> obs_next`。
- 相同点：硬编码环境 dynamics 只用于生成数据，训练和推理阶段不参与。
- 简化点：没有 reward、termination、latent compression、policy learning、long-horizon planning。
- 简化点：直接在像素空间训练 diffusion，而不是完整游戏智能体系统。

适合学习路径：

1. 先补全 DDPM 公式并训练单步 next-frame model。
2. 用 `evaluate.py` 看单步预测是否正确。
3. 用 `rollout.py` 观察多步误差累积。
4. 再考虑加入 latent model、obstacles、更复杂动作空间或 planning。
