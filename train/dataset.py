from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


ACTION_TO_INDEX = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3,
}


def action_to_one_hot(action: str) -> torch.Tensor:
    if action not in ACTION_TO_INDEX:
        raise ValueError(f"Unknown action: {action}. Expected one of {list(ACTION_TO_INDEX)}")

    one_hot = torch.zeros(len(ACTION_TO_INDEX), dtype=torch.float32)
    one_hot[ACTION_TO_INDEX[action]] = 1.0
    return one_hot


def load_rgb_image(path: Path) -> Image.Image:
    return Image.open(path).convert("RGB")


class GridWorldTransitionDataset(Dataset):
    """Loads visual transitions for obs_t + action_t -> obs_next.

    Only images and actions are intended as model inputs. States and boundary flags
    are returned for debugging/evaluation, not for conditioning the world model.
    """

    def __init__(self, data_dir: str | Path, image_size: int = 64) -> None:
        self.data_dir = Path(data_dir)
        self.metadata_path = self.data_dir / "metadata.json"

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"metadata.json not found: {self.metadata_path}")

        payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.metadata: dict[str, Any] = payload["metadata"]
        self.transitions: list[dict[str, Any]] = payload["transitions"]
        self.image_size = image_size
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ]
        )

    def __len__(self) -> int:
        return len(self.transitions)

    def _load_tensor(self, relative_path: str) -> torch.Tensor:
        image_path = self.data_dir / relative_path

        if not image_path.exists():
            raise FileNotFoundError(f"Frame not found: {image_path}")

        return self.transform(load_rgb_image(image_path))

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        item = self.transitions[index]
        obs_t = self._load_tensor(item["obs_t_path"])
        obs_next = self._load_tensor(item["obs_next_path"])
        action = action_to_one_hot(item["action"])

        return {
            "obs_t": obs_t,
            "action": action,
            "action_name": item["action"],
            "obs_next": obs_next,
            "state_t": torch.tensor(item.get("state_t", [-1, -1]), dtype=torch.long),
            "state_next": torch.tensor(item.get("state_next", [-1, -1]), dtype=torch.long),
            "hit_boundary": torch.tensor(bool(item.get("hit_boundary", False)), dtype=torch.bool),
        }


def action_maps(action: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Expands one-hot actions [B, 4] into spatial condition maps [B, 4, H, W]."""

    return action[:, :, None, None].expand(-1, -1, height, width)
