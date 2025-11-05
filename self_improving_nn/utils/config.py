"""Configuration management utilities for the Self-Improving Neural Network framework."""

import os
from typing import Any, Dict, Optional, Union
from pathlib import Path
import yaml
import json
from dataclasses import dataclass, asdict
from omegaconf import OmegaConf, DictConfig


class Config:
    """Base configuration class with serialization support."""
    
    def __init__(self, config_dict: Optional[Dict[str, Any]] = None):
        if config_dict:
            for key, value in config_dict.items():
                setattr(self, key, value)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {k: v for k, v in self.__dict__.items() if not k.startswith('_')}
    
    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to file."""
        path = Path(path)
        config_dict = self.to_dict()
        
        if path.suffix == '.yaml' or path.suffix == '.yml':
            with open(path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
        elif path.suffix == '.json':
            with open(path, 'w') as f:
                json.dump(config_dict, f, indent=2)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> 'Config':
        """Load configuration from file."""
        path = Path(path)
        
        if path.suffix == '.yaml' or path.suffix == '.yml':
            with open(path, 'r') as f:
                config_dict = yaml.safe_load(f)
        elif path.suffix == '.json':
            with open(path, 'r') as f:
                config_dict = json.load(f)
        else:
            raise ValueError(f"Unsupported config file format: {path.suffix}")
        
        return cls(config_dict)
    
    def update(self, other: Union['Config', Dict[str, Any]]) -> None:
        """Update configuration with another config or dictionary."""
        if isinstance(other, Config):
            other = other.to_dict()
        
        for key, value in other.items():
            setattr(self, key, value)


@dataclass
class ModelConfig:
    """Configuration for model architecture and training."""
    # Model architecture
    input_channels: int = 3
    hidden_channels: list = None
    output_dim: int = 64
    
    # Training parameters
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 64
    epochs: int = 30
    
    # Device and reproducibility
    device: str = "cuda"
    seed: int = 1234
    
    # Paths
    data_root: str = "./data"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    
    def __post_init__(self):
        if self.hidden_channels is None:
            self.hidden_channels = [64, 64, 64, 64]
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class MetaLearningConfig(ModelConfig):
    """Configuration for meta-learning experiments."""
    # Few-shot learning parameters
    n_way: int = 5
    k_shot: int = 1
    q_query: int = 15
    episodes_per_epoch: int = 100
    val_episodes: int = 200
    
    # Dataset settings
    dataset_name: str = "omniglot"
    image_size: int = 84


@dataclass
class EvolutionConfig(ModelConfig):
    """Configuration for evolutionary strategies."""
    # Evolution parameters
    population_size: int = 6
    generations: int = 10
    mutation_rate: float = 0.3
    crossover_rate: float = 0.5
    
    # Evaluation
    val_episodes: int = 100


@dataclass
class ContinualLearningConfig(ModelConfig):
    """Configuration for continual learning experiments."""
    # Continual learning parameters
    ewc_lambda: float = 1000.0
    replay_capacity: int = 2000
    replay_batch: int = 64
    replay_ratio: float = 0.25
    
    # Task settings
    cifar100_tasks: int = 10
    num_permutations: int = 5
    epochs_per_task: int = 5


@dataclass
class CrossDomainConfig(ModelConfig):
    """Configuration for cross-domain generalization."""
    # Vision settings
    vision_batch: int = 128
    vision_epochs: int = 5
    
    # Text settings
    text_batch: int = 256
    text_epochs: int = 5
    
    # Speech settings
    speech_batch: int = 64
    speech_epochs: int = 5
    mel_sr: int = 16000
    mel_n_mels: int = 64
    mel_hop: int = 160
    mel_n_fft: int = 512


@dataclass
class ExplainabilityConfig(ModelConfig):
    """Configuration for explainability experiments."""
    # XAI parameters
    text_sample_count: int = 5
    grad_cam_layer: str = "encoder.layers.-1"
    
    # Output settings
    output_dir: str = "./xai_outputs"
    save_visualizations: bool = True


def load_config_from_file(path: Union[str, Path], 
                         config_type: str = "model") -> Union[ModelConfig, MetaLearningConfig, 
                                                            EvolutionConfig, ContinualLearningConfig,
                                                            CrossDomainConfig, ExplainabilityConfig]:
    """Load configuration from file and return appropriate config type."""
    config_classes = {
        "model": ModelConfig,
        "meta": MetaLearningConfig,
        "evolution": EvolutionConfig,
        "continual": ContinualLearningConfig,
        "crossdomain": CrossDomainConfig,
        "xai": ExplainabilityConfig
    }
    
    if config_type not in config_classes:
        raise ValueError(f"Unknown config type: {config_type}")
    
    config_cls = config_classes[config_type]
    
    path = Path(path)
    if path.suffix == '.yaml' or path.suffix == '.yml':
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
    elif path.suffix == '.json':
        with open(path, 'r') as f:
            config_dict = json.load(f)
    else:
        raise ValueError(f"Unsupported config file format: {path.suffix}")
    
    return config_cls(**config_dict)


def create_hydra_config(config_dir: str = "config") -> None:
    """Create Hydra configuration files for the project."""
    config_path = Path(config_dir)
    config_path.mkdir(exist_ok=True)
    
    # Create main config
    main_config = {
        "defaults": [
            "_self_",
            "model: prototypical",
            "trainer: meta_learning",
            "dataset: omniglot"
        ],
        "experiment_name": "self_improving_nn",
        "seed": 1234,
        "debug": False
    }
    
    with open(config_path / "config.yaml", 'w') as f:
        yaml.dump(main_config, f, default_flow_style=False)
