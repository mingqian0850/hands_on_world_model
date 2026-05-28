from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import GridWorldTransitionDataset, action_maps
from diffusion import GaussianDiffusion
from unet import TinyUNet


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an action-conditioned diffusion world model.")
    parser.add_argument("--data_dir", default="data/dataset", type=Path)
    parser.add_argument("--image_size", default=64, type=int)
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--lr", default=1e-4, type=float)
    parser.add_argument("--timesteps", default=1000, type=int)
    parser.add_argument("--save_path", default="models/gridworld_ddpm.pt", type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--val_fraction", default=0.1, type=float)
    return parser.parse_args()


def run_epoch(
    *,
    model: TinyUNet,
    diffusion: GaussianDiffusion,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_items = 0

    for batch in tqdm(loader, leave=False):
        obs_t = batch["obs_t"].to(device)
        action = batch["action"].to(device)
        obs_next = batch["obs_next"].to(device)
        maps = action_maps(action, obs_t.shape[-2], obs_t.shape[-1])

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        # DDPM training math:
        #   1. Sample timestep t.
        #   2. Add Gaussian noise to the true next frame obs_next -> noisy_obs_next.
        #   3. Predict that noise using condition (obs_t, action).
        #   4. Minimize MSE(predicted_noise, true_noise).
        losses = diffusion.training_losses(model, obs_t, maps, obs_next)
        loss = losses["loss"]

        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = obs_t.shape[0]
        total_loss += loss.item() * batch_size
        total_items += batch_size

    return total_loss / max(total_items, 1)


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    dataset = GridWorldTransitionDataset(args.data_dir, image_size=args.image_size)
    val_size = max(1, int(len(dataset) * args.val_fraction))
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(0),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = TinyUNet().to(device)
    diffusion = GaussianDiffusion(timesteps=args.timesteps, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    args.save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            diffusion=diffusion,
            loader=train_loader,
            device=device,
            optimizer=optimizer,
        )
        with torch.no_grad():
            val_loss = run_epoch(
                model=model,
                diffusion=diffusion,
                loader=val_loader,
                device=device,
                optimizer=None,
            )

        print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "image_size": args.image_size,
                    "timesteps": args.timesteps,
                    "actions": ["up", "down", "left", "right"],
                },
                args.save_path,
            )
            print(f"saved checkpoint: {args.save_path}")


if __name__ == "__main__":
    main()
