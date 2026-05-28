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
    parser = argparse.ArgumentParser(description="Sample one predicted next frame.")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--obs_t", required=True, type=Path)
    parser.add_argument("--action", required=True, choices=["up", "down", "left", "right"])
    parser.add_argument("--output", default="outputs/pred_obs_next.png", type=Path)
    parser.add_argument("--method", default="ddpm", choices=["ddpm", "ddim"])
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
    image = Image.open(path).convert("RGB")
    return transform(image).unsqueeze(0).to(device)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    tensor = tensor.detach().cpu().squeeze(0).clamp(-1.0, 1.0)
    tensor = (tensor + 1.0) * 0.5
    return transforms.ToPILImage()(tensor)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    image_size = int(checkpoint.get("image_size", 64))
    timesteps = int(checkpoint.get("timesteps", 1000))

    model = TinyUNet().to(device)
    model.load_state_dict(checkpoint["model"])
    diffusion = GaussianDiffusion(timesteps=timesteps, device=device)

    obs_t = image_to_tensor(args.obs_t, image_size, device)
    action = action_to_one_hot(args.action).unsqueeze(0).to(device)
    maps = action_maps(action, image_size, image_size)
    shape = (1, 3, image_size, image_size)

    if args.method == "ddpm":
        pred = diffusion.ddpm_sample(model, obs_t, maps, shape)
    else:
        pred = diffusion.ddim_sample(model, obs_t, maps, shape, sampling_steps=args.sampling_steps)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_image(pred).save(args.output)
    print(f"saved predicted next frame: {args.output}")


if __name__ == "__main__":
    main()
