"""
Few-shot learning datasets for meta-learning experiments.

This module provides dataset wrappers for episodic sampling used in
few-shot learning and meta-learning scenarios.
"""

from typing import Dict, List, Optional, Tuple, Union
import os
import random
from pathlib import Path
from collections import defaultdict

import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

from ..utils.logging import get_logger

logger = get_logger(__name__)


class FewShotDataset:
    """
    Base class for few-shot learning datasets.
    
    Provides episodic sampling functionality for N-way, K-shot learning.
    """
    
    def __init__(self, 
                 class_to_images: Dict[str, List[str]],
                 transform: Optional[transforms.Compose] = None,
                 seed: Optional[int] = None):
        """
        Initialize few-shot dataset.
        
        Args:
            class_to_images: Mapping from class names to list of image paths
            transform: Image transformations to apply
            seed: Random seed for reproducible episode sampling
        """
        self.class_to_images = class_to_images
        self.classes = sorted(list(class_to_images.keys()))
        self.transform = transform or transforms.ToTensor()
        
        if seed is not None:
            random.seed(seed)
        
        if len(self.classes) == 0:
            raise RuntimeError("Empty dataset mapping provided")
        
        logger.info(f"Few-shot dataset initialized with {len(self.classes)} classes")
    
    def sample_episode(self, 
                      n_way: int, 
                      k_shot: int, 
                      q_query: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a few-shot learning episode.
        
        Args:
            n_way: Number of classes in the episode
            k_shot: Number of support examples per class
            q_query: Number of query examples per class
            
        Returns:
            Tuple of (support_images, support_labels, query_images, query_labels)
        """
        if n_way > len(self.classes):
            raise ValueError(f"Not enough classes for {n_way}-way episode")
        
        # Sample classes for this episode
        episode_classes = random.sample(self.classes, n_way)
        
        support_images = []
        support_labels = []
        query_images = []
        query_labels = []
        
        for class_idx, class_name in enumerate(episode_classes):
            class_images = self.class_to_images[class_name]
            
            # Check if we have enough images
            required_images = k_shot + q_query
            if len(class_images) < required_images:
                # Sample with replacement if not enough images
                selected_images = random.choices(class_images, k=required_images)
            else:
                # Sample without replacement
                selected_images = random.sample(class_images, required_images)
            
            # Split into support and query
            support_paths = selected_images[:k_shot]
            query_paths = selected_images[k_shot:k_shot + q_query]
            
            # Load support images
            for img_path in support_paths:
                image = self._load_image(img_path)
                if image is not None:
                    support_images.append(image)
                    support_labels.append(class_idx)
            
            # Load query images  
            for img_path in query_paths:
                image = self._load_image(img_path)
                if image is not None:
                    query_images.append(image)
                    query_labels.append(class_idx)
        
        # Convert to tensors
        support_images = torch.stack(support_images) if support_images else torch.empty(0, 3, 224, 224)
        support_labels = torch.tensor(support_labels, dtype=torch.long)
        query_images = torch.stack(query_images) if query_images else torch.empty(0, 3, 224, 224)
        query_labels = torch.tensor(query_labels, dtype=torch.long)
        
        return support_images, support_labels, query_images, query_labels
    
    def _load_image(self, image_path: str) -> Optional[torch.Tensor]:
        """
        Load and transform an image.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Transformed image tensor or None if loading fails
        """
        try:
            image = Image.open(image_path).convert('RGB')
            if self.transform:
                image = self.transform(image)
            return image
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            return None
    
    def get_class_statistics(self) -> Dict[str, int]:
        """Get statistics about number of images per class."""
        return {class_name: len(images) for class_name, images in self.class_to_images.items()}
    
    def filter_classes(self, min_images: int = 1) -> 'FewShotDataset':
        """
        Filter classes to only include those with minimum number of images.
        
        Args:
            min_images: Minimum number of images required per class
            
        Returns:
            New dataset with filtered classes
        """
        filtered_mapping = {
            class_name: images for class_name, images in self.class_to_images.items()
            if len(images) >= min_images
        }
        
        return FewShotDataset(filtered_mapping, self.transform)


class OmniglotDataset(FewShotDataset):
    """
    Omniglot dataset wrapper for few-shot learning.
    
    Automatically indexes the Omniglot dataset structure.
    """
    
    def __init__(self, 
                 root: str,
                 split: str = 'train',
                 transform: Optional[transforms.Compose] = None,
                 download: bool = True):
        """
        Initialize Omniglot dataset.
        
        Args:
            root: Root directory of the dataset
            split: Dataset split ('train', 'val', 'test')
            transform: Image transformations
            download: Whether to download if not present
        """
        self.root = Path(root)
        self.split = split
        
        # Create default transform if none provided
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize((84, 84)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        
        # Index the dataset
        class_to_images = self._index_omniglot()
        
        super().__init__(class_to_images, transform)
    
    def _index_omniglot(self) -> Dict[str, List[str]]:
        """Index the Omniglot dataset structure."""
        mapping = {}
        
        # Determine which directories to use based on split
        if self.split == 'train':
            dirs_to_use = ['images_background']
        elif self.split == 'val':
            # Use subset of background for validation
            dirs_to_use = ['images_background'] 
        else:  # test
            dirs_to_use = ['images_evaluation']
        
        for dir_name in dirs_to_use:
            dir_path = self.root / dir_name
            
            if not dir_path.exists():
                logger.warning(f"Directory {dir_path} does not exist")
                continue
            
            # Iterate through alphabets
            for alphabet in sorted(os.listdir(dir_path)):
                alphabet_path = dir_path / alphabet
                
                if not alphabet_path.is_dir():
                    continue
                
                # Iterate through characters
                for character in sorted(os.listdir(alphabet_path)):
                    character_path = alphabet_path / character
                    
                    if not character_path.is_dir():
                        continue
                    
                    # Collect image files
                    images = []
                    for img_file in os.listdir(character_path):
                        if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                            images.append(str(character_path / img_file))
                    
                    if images:
                        class_id = f"{alphabet}_{character}"
                        mapping[class_id] = sorted(images)
        
        # For validation split, take subset of background classes
        if self.split == 'val':
            all_classes = list(mapping.keys())
            n_classes = len(all_classes)
            val_size = max(1, n_classes // 5)  # 20% for validation
            val_classes = all_classes[-val_size:]  # Take last 20%
            mapping = {k: v for k, v in mapping.items() if k in val_classes}
        
        logger.info(f"Indexed Omniglot {self.split} split: {len(mapping)} classes")
        
        return mapping


class MiniImageNetDataset(FewShotDataset):
    """
    MiniImageNet dataset wrapper for few-shot learning.
    """
    
    def __init__(self, 
                 root: str,
                 split: str = 'train',
                 transform: Optional[transforms.Compose] = None):
        """
        Initialize MiniImageNet dataset.
        
        Args:
            root: Root directory of the dataset
            split: Dataset split ('train', 'val', 'test')
            transform: Image transformations
        """
        self.root = Path(root)
        self.split = split
        
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize((84, 84)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        class_to_images = self._index_miniimagenet()
        
        super().__init__(class_to_images, transform)
    
    def _index_miniimagenet(self) -> Dict[str, List[str]]:
        """Index the MiniImageNet dataset structure."""
        split_dir = self.root / self.split
        
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory {split_dir} not found")
        
        mapping = {}
        
        for class_dir in sorted(os.listdir(split_dir)):
            class_path = split_dir / class_dir
            
            if not class_path.is_dir():
                continue
            
            images = []
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    images.append(str(class_path / img_file))
            
            if images:
                mapping[class_dir] = sorted(images)
        
        logger.info(f"Indexed MiniImageNet {self.split} split: {len(mapping)} classes")
        
        return mapping


class TieredImageNetDataset(FewShotDataset):
    """
    TieredImageNet dataset wrapper for few-shot learning.
    """
    
    def __init__(self, 
                 root: str,
                 split: str = 'train',
                 transform: Optional[transforms.Compose] = None):
        """
        Initialize TieredImageNet dataset.
        
        Args:
            root: Root directory of the dataset  
            split: Dataset split ('train', 'val', 'test')
            transform: Image transformations
        """
        self.root = Path(root)
        self.split = split
        
        if transform is None:
            transform = transforms.Compose([
                transforms.Resize((84, 84)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        
        class_to_images = self._index_tieredimagenet()
        
        super().__init__(class_to_images, transform)
    
    def _index_tieredimagenet(self) -> Dict[str, List[str]]:
        """Index the TieredImageNet dataset structure."""
        # TieredImageNet typically has a similar structure to MiniImageNet
        split_dir = self.root / self.split
        
        if not split_dir.exists():
            raise FileNotFoundError(f"Split directory {split_dir} not found")
        
        mapping = {}
        
        for class_dir in sorted(os.listdir(split_dir)):
            class_path = split_dir / class_dir
            
            if not class_path.is_dir():
                continue
            
            images = []
            for img_file in os.listdir(class_path):
                if img_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    images.append(str(class_path / img_file))
            
            if images:
                mapping[class_dir] = sorted(images)
        
        logger.info(f"Indexed TieredImageNet {self.split} split: {len(mapping)} classes")
        
        return mapping


class CombinedDataset(FewShotDataset):
    """
    Combines multiple few-shot datasets into a single dataset.
    
    Useful for training on multiple datasets simultaneously.
    """
    
    def __init__(self, 
                 datasets: List[FewShotDataset],
                 merge_strategy: str = 'concatenate'):
        """
        Initialize combined dataset.
        
        Args:
            datasets: List of datasets to combine
            merge_strategy: How to merge datasets ('concatenate' or 'interleave')
        """
        self.datasets = datasets
        self.merge_strategy = merge_strategy
        
        if not datasets:
            raise ValueError("No datasets provided")
        
        # Combine class mappings
        combined_mapping = {}
        
        for dataset_idx, dataset in enumerate(datasets):
            for class_name, images in dataset.class_to_images.items():
                # Add dataset prefix to avoid class name conflicts
                combined_class_name = f"dataset_{dataset_idx}_{class_name}"
                combined_mapping[combined_class_name] = images
        
        # Use transform from first dataset
        transform = datasets[0].transform
        
        super().__init__(combined_mapping, transform)
        
        logger.info(f"Combined {len(datasets)} datasets into {len(self.classes)} classes")


def create_few_shot_datasets(dataset_name: str, 
                            root: str,
                            image_size: int = 84,
                            normalize: bool = True) -> Tuple[FewShotDataset, FewShotDataset, FewShotDataset]:
    """
    Create train, validation, and test few-shot datasets.
    
    Args:
        dataset_name: Name of the dataset ('omniglot', 'miniimagenet', 'tieredimagenet')
        root: Root directory of the dataset
        image_size: Target image size
        normalize: Whether to apply ImageNet normalization
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    # Create transforms
    transform_list = [transforms.Resize((image_size, image_size)), transforms.ToTensor()]
    
    if normalize:
        transform_list.append(transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        ))
    
    transform = transforms.Compose(transform_list)
    
    # Create datasets based on name
    if dataset_name.lower() == 'omniglot':
        train_dataset = OmniglotDataset(root, split='train', transform=transform)
        val_dataset = OmniglotDataset(root, split='val', transform=transform)  
        test_dataset = OmniglotDataset(root, split='test', transform=transform)
        
    elif dataset_name.lower() == 'miniimagenet':
        train_dataset = MiniImageNetDataset(root, split='train', transform=transform)
        val_dataset = MiniImageNetDataset(root, split='val', transform=transform)
        test_dataset = MiniImageNetDataset(root, split='test', transform=transform)
        
    elif dataset_name.lower() == 'tieredimagenet':
        train_dataset = TieredImageNetDataset(root, split='train', transform=transform)
        val_dataset = TieredImageNetDataset(root, split='val', transform=transform)
        test_dataset = TieredImageNetDataset(root, split='test', transform=transform)
        
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return train_dataset, val_dataset, test_dataset


def get_dataset_info(dataset: FewShotDataset) -> Dict[str, any]:
    """
    Get comprehensive information about a few-shot dataset.
    
    Args:
        dataset: The few-shot dataset
        
    Returns:
        Dictionary with dataset information
    """
    class_stats = dataset.get_class_statistics()
    
    return {
        'num_classes': len(dataset.classes),
        'total_images': sum(class_stats.values()),
        'min_images_per_class': min(class_stats.values()) if class_stats else 0,
        'max_images_per_class': max(class_stats.values()) if class_stats else 0,
        'avg_images_per_class': sum(class_stats.values()) / len(class_stats) if class_stats else 0,
        'class_names': list(dataset.classes),
        'class_statistics': class_stats
    }
