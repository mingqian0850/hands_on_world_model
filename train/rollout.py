from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from dataset import action_maps, action_to_one_hot
from diffusion import GaussianDiffusion
from unet import TinyUNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Roll out a learned visual world model.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--initial_obs", required=True, type=Path)
    parser.add_argument("--actions", required=True, help="Comma-separated actions, e.g. right,right,down,left")
    parser.add_argument("--output_dir", default="outputs/rollout", type=Path)
    parser.add_argument("--method", default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--sampling_steps", default=50, type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def image_to_tensor(path: Path, image_size: int, device: torch.device) -> torch.Tensor:
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        ]
    )
    return transform(Image.open(path).convert("RGB")).unsqueeze(0).to(device)


def save_tensor_image(tensor: torch.Tensor, path: Path) -> None:
    image = tensor.detach().cpu().squeeze(0).clamp(-1.0, 1.0)
    image = (image + 1.0) * 0.5
    transforms.ToPILImage()(image).save(path)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    actions = [action.strip() for action in args.actions.split(",") if action.strip()]

    for action in actions:
        action_to_one_hot(action)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint.get("image_size", 64))
    timesteps = int(checkpoint.get("timesteps", 1000))
    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model"])
    diffusion = GaussianDiffusion(timesteps=timesteps, device=device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    current_obs = image_to_tensor(args.initial_obs, image_size, device)
    save_tensor_image(current_obs, args.output_dir / "step_000_initial.png")

    for step_id, action_name in enumerate(actions, start=1):
        action = action_to_one_hot(action_name).unsqueeze(0).to(device)
        maps = action_maps(action, image_size, image_size)
        shape = (1, 3, image_size, image_size)

        if args.method == "ddpm":
            current_obs = diffusion.ddpm_sample(model, current_obs, maps, shape)
        else:
            current_obs = diffusion.ddim_sample(
                model,
                current_obs,
                maps,
                shape,
                sampling_steps=args.sampling_steps,
            )

        save_tensor_image(current_obs, args.output_dir / f"step_{step_id:03d}_{action_name}.png")

    print(f"saved rollout frames to: {args.output_dir}")


if __name__ == "__main__":
    main()
