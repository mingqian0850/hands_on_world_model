from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from dataset import GridWorldTransitionDataset, action_maps
from diffusion import GaussianDiffusion
from unet import TinyUNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visual evaluation for next-frame prediction.")
    parser.add_argument("--data_dir", default="data/dataset", type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output_dir", default="outputs/eval", type=Path)
    parser.add_argument("--num_samples", default=8, type=int)
    parser.add_argument("--method", default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--sampling_steps", default=50, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def denormalize(image: torch.Tensor) -> torch.Tensor:
    return ((image.detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)


def save_comparison(
    *,
    obs_t: torch.Tensor,
    action_name: str,
    obs_next: torch.Tensor,
    pred: torch.Tensor,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(8, 2.2))
    images = [obs_t, None, obs_next, pred]
    titles = ["obs_t", f"action\n{action_name}", "gt obs_next", "pred obs_next"]

    for axis, image, title in zip(axes, images, titles):
        axis.set_title(title)
        axis.axis("off")

        if image is not None:
            axis.imshow(transforms.ToPILImage()(denormalize(image.squeeze(0))))
        else:
            axis.text(0.5, 0.5, action_name, ha="center", va="center", fontsize=14)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint.get("image_size", 64))
    timesteps = int(checkpoint.get("timesteps", 1000))

    dataset = GridWorldTransitionDataset(args.data_dir, image_size=image_size)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model"])
    diffusion = GaussianDiffusion(timesteps=timesteps, device=device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for index, batch in enumerate(loader):
        if index >= args.num_samples:
            break

        obs_t = batch["obs_t"].to(device)
        action = batch["action"].to(device)
        obs_next = batch["obs_next"].to(device)
        maps = action_maps(action, image_size, image_size)
        shape = (1, 3, image_size, image_size)

        if args.method == "ddpm":
            pred = diffusion.ddpm_sample(model, obs_t, maps, shape)
        else:
            pred = diffusion.ddim_sample(model, obs_t, maps, shape, sampling_steps=args.sampling_steps)

        save_comparison(
            obs_t=obs_t,
            action_name=batch["action_name"][0],
            obs_next=obs_next,
            pred=pred,
            output_path=args.output_dir / f"sample_{index:03d}.png",
        )

    print(f"saved evaluation figures to: {args.output_dir}")


if __name__ == "__main__":
    main()
