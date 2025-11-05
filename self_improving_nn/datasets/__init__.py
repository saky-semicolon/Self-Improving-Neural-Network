"""Datasets module initialization."""

from .few_shot import (
    FewShotDataset, 
    OmniglotDataset, 
    MiniImageNetDataset, 
    TieredImageNetDataset,
    CombinedDataset,
    create_few_shot_datasets,
    get_dataset_info
)

__all__ = [
    "FewShotDataset", "OmniglotDataset", "MiniImageNetDataset", 
    "TieredImageNetDataset", "CombinedDataset",
    "create_few_shot_datasets", "get_dataset_info"
]
