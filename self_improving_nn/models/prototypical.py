"""
Prototypical Networks implementation for meta-learning and few-shot learning.

This module provides the core implementation of Prototypical Networks,
a method for few-shot classification that learns a metric space in which 
classification can be performed by computing distances to prototype representations.
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core.base import BaseModel
from ..utils.config import ModelConfig


class ConvBlock(nn.Module):
    """
    Convolutional block with batch normalization, ReLU activation, and max pooling.
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels
        kernel_size: Size of the convolutional kernel
        padding: Padding for the convolution
        use_dropout: Whether to apply dropout after activation
        dropout_rate: Dropout rate if use_dropout is True
    """
    
    def __init__(self, 
                 in_channels: int, 
                 out_channels: int,
                 kernel_size: int = 3,
                 padding: int = 1,
                 use_dropout: bool = False,
                 dropout_rate: float = 0.1):
        super().__init__()
        
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, 
                     padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        
        if use_dropout:
            self.block.add_module("dropout", nn.Dropout2d(dropout_rate))
        
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the convolutional block."""
        x = self.block(x)
        x = self.pool(x)
        return x


class ProtoNetEncoder(nn.Module):
    """
    Convolutional encoder for Prototypical Networks.
    
    Args:
        input_channels: Number of input channels (e.g., 3 for RGB images)
        hidden_channels: List of hidden channel dimensions for each conv layer
        output_dim: Dimension of the output embedding
        use_dropout: Whether to use dropout in conv blocks
        dropout_rate: Dropout rate for conv blocks
    """
    
    def __init__(self, 
                 input_channels: int = 3,
                 hidden_channels: Optional[List[int]] = None,
                 output_dim: int = 64,
                 use_dropout: bool = False,
                 dropout_rate: float = 0.1):
        super().__init__()
        
        if hidden_channels is None:
            hidden_channels = [64, 64, 64, 64]
        
        self.layers = nn.ModuleList()
        in_ch = input_channels
        
        for out_ch in hidden_channels:
            self.layers.append(
                ConvBlock(in_ch, out_ch, use_dropout=use_dropout, 
                         dropout_rate=dropout_rate)
            )
            in_ch = out_ch
        
        # Final projection layer
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.projection = nn.Linear(hidden_channels[-1], output_dim)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the encoder.
        
        Args:
            x: Input tensor of shape (batch_size, channels, height, width)
            
        Returns:
            Encoded features of shape (batch_size, output_dim)
        """
        for layer in self.layers:
            x = layer(x)
        
        # Global average pooling
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        
        # Project to output dimension
        x = self.projection(x)
        
        return x


class PrototypicalNetwork(BaseModel):
    """
    Prototypical Networks for Few-shot Learning.
    
    This implementation supports both episodic training for meta-learning
    and standard classification with a learned classifier head.
    
    Args:
        config: Model configuration
        encoder: Optional pre-initialized encoder
    """
    
    def __init__(self, config: ModelConfig, encoder: Optional[nn.Module] = None):
        super().__init__(config)
        
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = ProtoNetEncoder(
                input_channels=config.input_channels,
                hidden_channels=config.hidden_channels,
                output_dim=config.output_dim,
                use_dropout=getattr(config, 'use_dropout', False),
                dropout_rate=getattr(config, 'dropout_rate', 0.1)
            )
        
        # Optional classifier head for standard classification
        self.classifier = None
        self._num_classes = None
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Encoded features or classification logits (if classifier is set)
        """
        features = self.encoder(x)
        
        if self.classifier is not None:
            return self.classifier(features)
        
        return features
    
    def set_classifier(self, num_classes: int) -> None:
        """
        Set up a classifier head for standard classification.
        
        Args:
            num_classes: Number of output classes
        """
        embed_dim = self.config.output_dim
        self.classifier = nn.Linear(embed_dim, num_classes).to(self.device)
        self._num_classes = num_classes
    
    def compute_prototypes(self, 
                          support_embeddings: torch.Tensor,
                          support_labels: torch.Tensor,
                          n_way: int) -> torch.Tensor:
        """
        Compute class prototypes from support set embeddings.
        
        Args:
            support_embeddings: Support set embeddings (n_support, embedding_dim)
            support_labels: Support set labels (n_support,)
            n_way: Number of classes in the episode
            
        Returns:
            Class prototypes (n_way, embedding_dim)
        """
        embed_dim = support_embeddings.size(-1)
        prototypes = torch.zeros((n_way, embed_dim), 
                               device=support_embeddings.device,
                               dtype=support_embeddings.dtype)
        
        for class_idx in range(n_way):
            # Find indices of samples belonging to this class
            class_mask = (support_labels == class_idx)
            
            if class_mask.sum() > 0:
                # Compute mean of embeddings for this class
                prototypes[class_idx] = support_embeddings[class_mask].mean(dim=0)
            else:
                # Handle case where class has no samples (shouldn't happen in normal usage)
                prototypes[class_idx] = torch.zeros(embed_dim, 
                                                  device=support_embeddings.device,
                                                  dtype=support_embeddings.dtype)
        
        return prototypes
    
    def forward_episode(self, 
                       support_images: torch.Tensor,
                       support_labels: torch.Tensor,
                       query_images: torch.Tensor,
                       n_way: int,
                       k_shot: int) -> torch.Tensor:
        """
        Forward pass for an episodic training/evaluation setup.
        
        Args:
            support_images: Support set images (n_support, channels, height, width)
            support_labels: Support set labels (n_support,)
            query_images: Query set images (n_query, channels, height, width)
            n_way: Number of classes in the episode
            k_shot: Number of support examples per class
            
        Returns:
            Query set logits (n_query, n_way)
        """
        # Encode support and query sets
        support_embeddings = self.encoder(support_images)
        query_embeddings = self.encoder(query_images)
        
        # Compute class prototypes
        prototypes = self.compute_prototypes(support_embeddings, support_labels, n_way)
        
        # Compute distances from query embeddings to prototypes
        distances = torch.cdist(query_embeddings, prototypes, p=2)
        
        # Convert distances to logits (negative distances)
        logits = -distances
        
        return logits
    
    def compute_loss(self, 
                    inputs: torch.Tensor, 
                    targets: torch.Tensor, 
                    **kwargs) -> torch.Tensor:
        """
        Compute loss for the model.
        
        For episodic training, this should be called with the output of forward_episode.
        For standard classification, this computes standard cross-entropy loss.
        
        Args:
            inputs: Model outputs (logits)
            targets: Target labels
            
        Returns:
            Computed loss
        """
        return F.cross_entropy(inputs, targets)
    
    def predict_episode(self, 
                       support_images: torch.Tensor,
                       support_labels: torch.Tensor,
                       query_images: torch.Tensor,
                       n_way: int,
                       k_shot: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Make predictions for a few-shot episode.
        
        Args:
            support_images: Support set images
            support_labels: Support set labels  
            query_images: Query set images
            n_way: Number of classes
            k_shot: Number of support examples per class
            
        Returns:
            Tuple of (predictions, confidence_scores)
        """
        self.eval()
        with torch.no_grad():
            logits = self.forward_episode(support_images, support_labels, 
                                        query_images, n_way, k_shot)
            probabilities = F.softmax(logits, dim=-1)
            predictions = logits.argmax(dim=-1)
            confidence_scores = probabilities.max(dim=-1)[0]
        
        return predictions, confidence_scores
    
    def get_embeddings(self, images: torch.Tensor) -> torch.Tensor:
        """
        Get embeddings for a batch of images.
        
        Args:
            images: Input images
            
        Returns:
            Embeddings
        """
        self.eval()
        with torch.no_grad():
            embeddings = self.encoder(images)
        
        return embeddings


class AdaptivePrototypicalNetwork(PrototypicalNetwork):
    """
    Adaptive Prototypical Network that can modify its architecture.
    
    This version supports dynamic architecture changes for evolutionary strategies.
    """
    
    def __init__(self, config: ModelConfig, encoder: Optional[nn.Module] = None):
        super().__init__(config, encoder)
        self.architecture_history = []
    
    def mutate_architecture(self, mutation_type: str = "channels") -> 'AdaptivePrototypicalNetwork':
        """
        Create a mutated version of the network architecture.
        
        Args:
            mutation_type: Type of mutation to apply
            
        Returns:
            New network with mutated architecture
        """
        import copy
        import random
        
        new_config = copy.deepcopy(self.config)
        
        if mutation_type == "channels":
            # Mutate channel dimensions
            new_channels = new_config.hidden_channels.copy()
            idx = random.randint(0, len(new_channels) - 1)
            
            if random.random() < 0.5 and new_channels[idx] > 16:
                new_channels[idx] = new_channels[idx] // 2  # Reduce channels
            else:
                new_channels[idx] = min(new_channels[idx] * 2, 512)  # Increase channels
            
            new_config.hidden_channels = new_channels
        
        elif mutation_type == "depth":
            # Add or remove a layer
            new_channels = new_config.hidden_channels.copy()
            
            if random.random() < 0.5 and len(new_channels) > 2:
                # Remove a layer
                new_channels.pop(random.randint(0, len(new_channels) - 1))
            elif len(new_channels) < 6:
                # Add a layer
                idx = random.randint(0, len(new_channels))
                base_channels = new_channels[min(idx, len(new_channels) - 1)]
                new_channels.insert(idx, base_channels)
            
            new_config.hidden_channels = new_channels
        
        # Create new network with mutated architecture
        mutated_network = AdaptivePrototypicalNetwork(new_config)
        
        # Record the mutation
        self.architecture_history.append({
            'mutation_type': mutation_type,
            'old_channels': self.config.hidden_channels,
            'new_channels': new_config.hidden_channels
        })
        
        return mutated_network
    
    def crossover_architecture(self, other: 'AdaptivePrototypicalNetwork') -> 'AdaptivePrototypicalNetwork':
        """
        Create offspring network by crossing over with another network.
        
        Args:
            other: Other network to crossover with
            
        Returns:
            New network with crossed-over architecture
        """
        import copy
        import random
        
        new_config = copy.deepcopy(self.config)
        
        # Crossover channel dimensions
        channels1 = self.config.hidden_channels
        channels2 = other.config.hidden_channels
        
        # Take the shorter length to avoid index errors
        min_len = min(len(channels1), len(channels2))
        max_len = max(len(channels1), len(channels2))
        
        # Crossover point
        crossover_point = random.randint(1, min_len - 1)
        
        # Create offspring channels
        new_channels = channels1[:crossover_point] + channels2[crossover_point:min_len]
        
        # If one parent has more layers, randomly decide whether to include them
        if len(channels1) > min_len:
            if random.random() < 0.5:
                new_channels.extend(channels1[min_len:])
        elif len(channels2) > min_len:
            if random.random() < 0.5:
                new_channels.extend(channels2[min_len:])
        
        new_config.hidden_channels = new_channels
        
        return AdaptivePrototypicalNetwork(new_config)
