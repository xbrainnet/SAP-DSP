"""Metadata-driven dataset for texture, structure, and hybrid AIGC images."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from .transforms import IMAGENET_MEAN, IMAGENET_STD


PATH_COLUMNS = {"path", "file_name"}
DEFAULT_COLUMNS = {
    "label": 0,
    "domain": "texture",
    "subclass": "unknown",
    "generator": "real",
    "postprocess": "raw",
    "split": "train",
    "language": "unknown",
    "authenticity_type": "unknown",
    "source_dataset": "unknown",
    "dataset_source": "unknown",
    "real_source": "unknown",
}


class TSAIGCDataset(Dataset):
    """Dataset backed by a metadata CSV.

    Each item contains a normalized image for the backbone and a raw [0, 1]
    image for the structural prior module. Tensor shapes are:
        image: Tensor [3, H, W]
        image_raw: Tensor [3, H, W]
        label/domain_id/subclass_id/generator_id/postprocess_id: scalar LongTensor
    """

    def __init__(
        self,
        root,
        metadata,
        split: str = "train",
        transform=None,
        raw_transform=None,
        return_metadata: bool = True,
        label_filter=None,
        return_pil: bool = False,
        pil_max_size: Optional[int] = None,
    ):
        self.root = Path(root).expanduser()
        self.metadata_path = Path(metadata).expanduser()
        self.split = split
        self.transform = transform
        self.raw_transform = raw_transform
        self.return_metadata = return_metadata
        self.label_filter = label_filter
        self.return_pil = return_pil
        self.pil_max_size = int(pil_max_size) if pil_max_size else None

        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Metadata CSV does not exist: {self.metadata_path}")

        full_df = pd.read_csv(self.metadata_path)
        if "path" not in full_df.columns:
            if "file_name" in full_df.columns:
                full_df["path"] = full_df["file_name"]
            else:
                raise ValueError("Metadata CSV must contain either a 'path' or 'file_name' column.")
        for column, default in DEFAULT_COLUMNS.items():
            if column not in full_df.columns:
                full_df[column] = default
        full_df["label"] = full_df["label"].fillna(0).astype(int)
        full_df["domain"] = full_df["domain"].fillna("texture").astype(str)
        full_df["subclass"] = full_df["subclass"].fillna("unknown").astype(str)
        full_df["postprocess"] = full_df["postprocess"].fillna("raw").astype(str)
        if "generator" in full_df.columns:
            full_df["generator"] = full_df["generator"].fillna("unknown").astype(str)
            full_df.loc[full_df["label"] == 0, "generator"] = full_df.loc[full_df["label"] == 0, "generator"].replace(
                {"unknown": "real", "": "real"}
            )

        self.maps = {
            "domain": self._build_mapping(full_df["domain"]),
            "subclass": self._build_mapping(full_df["subclass"]),
            "generator": self._build_mapping(full_df["generator"]),
            "postprocess": self._build_mapping(full_df["postprocess"]),
        }

        df = full_df[full_df["split"].astype(str) == split]
        if label_filter is not None:
            if isinstance(label_filter, (list, tuple, set)):
                labels = {int(label) for label in label_filter}
            else:
                labels = {int(label_filter)}
            df = df[df["label"].isin(labels)]
        self.df = df.reset_index(drop=True)
        if len(self.df) == 0:
            raise ValueError(f"No rows found for split='{split}', label_filter={label_filter} in {self.metadata_path}")

    @staticmethod
    def _build_mapping(series: pd.Series) -> Dict[str, int]:
        values = sorted(str(v) for v in series.fillna("unknown").unique())
        return {value: idx for idx, value in enumerate(values)}

    def __len__(self) -> int:
        return len(self.df)

    def resolve_path(self, path_value: str) -> Path:
        """Resolve absolute and root-relative image paths."""

        path = Path(str(path_value)).expanduser()
        if not path.is_absolute():
            path = self.root / path
        if not path.exists():
            raise FileNotFoundError(f"Image file listed in metadata does not exist: {path}")
        return path

    def _default_transform(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        image_raw = TF.to_tensor(image)
        mean = torch.tensor(IMAGENET_MEAN, dtype=image_raw.dtype).view(3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=image_raw.dtype).view(3, 1, 1)
        return {"image": (image_raw - mean) / std, "image_raw": image_raw}

    def _apply_transform(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        if self.transform is None:
            return self._default_transform(image)

        transformed = self.transform(image)
        if isinstance(transformed, dict):
            if "image" not in transformed or "image_raw" not in transformed:
                raise KeyError("Transform dict must contain 'image' and 'image_raw'.")
            return transformed
        if isinstance(transformed, tuple) and len(transformed) == 2:
            return {"image": transformed[0], "image_raw": transformed[1]}
        if torch.is_tensor(transformed):
            image_raw = self.raw_transform(image) if self.raw_transform is not None else TF.to_tensor(image)
            return {"image": transformed, "image_raw": image_raw}
        raise TypeError("Unsupported transform output. Use dict, tuple(image, image_raw), or Tensor.")

    def __getitem__(self, index: int) -> Dict[str, object]:
        row = self.df.iloc[index]
        image_path = self.resolve_path(row["path"])
        with Image.open(image_path) as opened:
            if self.pil_max_size and max(opened.size) > self.pil_max_size:
                opened.thumbnail((self.pil_max_size, self.pil_max_size), Image.Resampling.BICUBIC)
            image = opened.convert("RGB")
        tensors = None if self.return_pil else self._apply_transform(image)

        domain = str(row["domain"])
        subclass = str(row["subclass"])
        generator = str(row["generator"])
        postprocess = str(row["postprocess"])

        sample: Dict[str, object] = {
            "label": torch.tensor(int(row["label"]), dtype=torch.long),
            "domain_id": torch.tensor(self.maps["domain"][domain], dtype=torch.long),
            "subclass_id": torch.tensor(self.maps["subclass"][subclass], dtype=torch.long),
            "generator_id": torch.tensor(self.maps["generator"][generator], dtype=torch.long),
            "postprocess_id": torch.tensor(self.maps["postprocess"][postprocess], dtype=torch.long),
        }
        if self.return_pil:
            sample["pil_image"] = image
        else:
            sample["image"] = tensors["image"]
            sample["image_raw"] = tensors["image_raw"]
        if self.return_metadata:
            sample.update(
                {
                    "path": str(image_path),
                    "domain": domain,
                    "subclass": subclass,
                    "generator": generator,
                    "postprocess": postprocess,
                }
            )
            for extra_key in ["language", "authenticity_type", "source_dataset", "dataset_source", "real_source"]:
                if extra_key in row.index:
                    sample[extra_key] = str(row[extra_key])
        return sample

