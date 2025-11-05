"""
Unit tests for model implementations.
"""

import unittest
from unittest.mock import Mock, patch
import torch
import torch.nn as nn

from self_improving_nn.models.prototypical import (
    ConvBlock, 
    ProtoNetEncoder, 
    PrototypicalNetwork,
    AdaptivePrototypicalNetwork
)


class TestConvBlock(unittest.TestCase):
    """Test ConvBlock component."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.conv_block = ConvBlock(in_channels=3, out_channels=64)
    
    def test_initialization(self):
        """Test ConvBlock initialization."""
        self.assertIsInstance(self.conv_block, nn.Module)
        self.assertEqual(self.conv_block.conv.in_channels, 3)
        self.assertEqual(self.conv_block.conv.out_channels, 64)
    
    def test_forward_pass(self):
        """Test forward pass."""
        x = torch.randn(8, 3, 32, 32)
        output = self.conv_block(x)
        
        # Check output shape
        expected_shape = (8, 64, 16, 16)  # After max pooling
        self.assertEqual(output.shape, expected_shape)


class TestProtoNetEncoder(unittest.TestCase):
    """Test ProtoNetEncoder."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.encoder = ProtoNetEncoder(
            input_channels=1,
            hidden_channels=[64, 64, 64, 64],
            output_dim=64
        )
    
    def test_initialization(self):
        """Test encoder initialization."""
        self.assertIsInstance(self.encoder, nn.Module)
        self.assertEqual(len(self.encoder.layers), 4)  # 4 conv blocks
    
    def test_forward_pass(self):
        """Test forward pass."""
        x = torch.randn(16, 1, 28, 28)
        output = self.encoder(x)
        
        # Check output shape
        self.assertEqual(output.shape, (16, 64))
    
    def test_different_input_sizes(self):
        """Test with different input sizes."""
        # Test with 84x84 images (Mini-ImageNet size)
        x_large = torch.randn(8, 1, 84, 84)
        output_large = self.encoder(x_large)
        self.assertEqual(output_large.shape, (8, 64))
        
        # Test with 32x32 images
        x_small = torch.randn(8, 1, 32, 32)
        output_small = self.encoder(x_small)
        self.assertEqual(output_small.shape, (8, 64))


class TestPrototypicalNetwork(unittest.TestCase):
    """Test PrototypicalNetwork."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.proto_net = PrototypicalNetwork(
            input_channels=1,
            hidden_channels=[64, 64, 64, 64],
            output_dim=64
        )
    
    def test_initialization(self):
        """Test model initialization."""
        self.assertIsInstance(self.proto_net, nn.Module)
        self.assertIsInstance(self.proto_net.encoder, ProtoNetEncoder)
    
    def test_compute_prototypes(self):
        """Test prototype computation."""
        # Create sample support set (5-way, 1-shot)
        support_features = torch.randn(5, 1, 64)  # 5 classes, 1 sample each, 64-dim features
        support_labels = torch.arange(5)
        
        prototypes = self.proto_net.compute_prototypes(support_features, support_labels)
        
        # Check prototype shape
        self.assertEqual(prototypes.shape, (5, 64))
    
    def test_forward_pass(self):
        """Test forward pass."""
        # Sample few-shot episode data
        support_images = torch.randn(5, 1, 1, 28, 28)  # 5-way, 1-shot
        support_labels = torch.arange(5)
        query_images = torch.randn(5, 15, 1, 28, 28)  # 5 classes, 15 queries each
        
        logits = self.proto_net(support_images, support_labels, query_images)
        
        # Check output shape (75 queries, 5 classes)
        self.assertEqual(logits.shape, (75, 5))
    
    def test_episodic_training_mode(self):
        """Test episodic training functionality."""
        self.assertTrue(hasattr(self.proto_net, 'episodic_training'))
        
        # Test enabling/disabling episodic training
        self.proto_net.episodic_training = True
        self.assertTrue(self.proto_net.episodic_training)
        
        self.proto_net.episodic_training = False
        self.assertFalse(self.proto_net.episodic_training)


class TestAdaptivePrototypicalNetwork(unittest.TestCase):
    """Test AdaptivePrototypicalNetwork for evolutionary optimization."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.adaptive_net = AdaptivePrototypicalNetwork(
            input_channels=1,
            hidden_channels=[64, 64, 64, 64],
            output_dim=64
        )
    
    def test_initialization(self):
        """Test adaptive network initialization."""
        self.assertIsInstance(self.adaptive_net, PrototypicalNetwork)
        self.assertTrue(hasattr(self.adaptive_net, 'mutation_rate'))
        self.assertTrue(hasattr(self.adaptive_net, 'architecture_params'))
    
    def test_get_architecture_params(self):
        """Test architecture parameter extraction."""
        params = self.adaptive_net.get_architecture_params()
        
        self.assertIsInstance(params, dict)
        self.assertIn('hidden_channels', params)
        self.assertIn('output_dim', params)
        self.assertIn('mutation_rate', params)
    
    def test_mutate_architecture(self):
        """Test architecture mutation."""
        original_params = self.adaptive_net.get_architecture_params().copy()
        
        # Mutate architecture
        self.adaptive_net.mutate_architecture(mutation_rate=0.5)
        
        mutated_params = self.adaptive_net.get_architecture_params()
        
        # Check that some parameters might have changed
        self.assertIsInstance(mutated_params, dict)
        self.assertIn('hidden_channels', mutated_params)
    
    def test_crossover(self):
        """Test crossover between two networks."""
        # Create second network
        other_net = AdaptivePrototypicalNetwork(
            input_channels=1,
            hidden_channels=[32, 32, 32, 32],
            output_dim=32
        )
        
        # Perform crossover
        offspring = self.adaptive_net.crossover(other_net)
        
        # Check that offspring is valid
        self.assertIsInstance(offspring, AdaptivePrototypicalNetwork)
        
        # Test forward pass on offspring
        x = torch.randn(8, 1, 28, 28)
        output = offspring.encoder(x)
        self.assertEqual(len(output.shape), 2)  # Should be 2D (batch_size, features)
    
    def test_clone_architecture(self):
        """Test architecture cloning."""
        clone = self.adaptive_net.clone_architecture()
        
        self.assertIsInstance(clone, AdaptivePrototypicalNetwork)
        
        # Check that architectures are the same
        original_params = self.adaptive_net.get_architecture_params()
        clone_params = clone.get_architecture_params()
        
        self.assertEqual(original_params['hidden_channels'], clone_params['hidden_channels'])
        self.assertEqual(original_params['output_dim'], clone_params['output_dim'])


if __name__ == "__main__":
    unittest.main()
