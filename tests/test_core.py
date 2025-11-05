"""
Unit tests for core base classes.
"""

import unittest
from unittest.mock import Mock, patch
import torch
import torch.nn as nn

from self_improving_nn.core.base import BaseModel, BaseTrainer, BaseDataset


class TestBaseModel(unittest.TestCase):
    """Test BaseModel abstract class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a concrete implementation for testing
        class ConcreteModel(BaseModel):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv2d(1, 64, 3)
                self.fc = nn.Linear(64, 10)
            
            def forward(self, x):
                x = self.conv(x)
                x = x.mean(dim=(2, 3))  # Global average pooling
                return self.fc(x)
        
        self.model = ConcreteModel()
    
    def test_initialization(self):
        """Test model initialization."""
        self.assertIsInstance(self.model, BaseModel)
        self.assertIsInstance(self.model, nn.Module)
    
    def test_device_management(self):
        """Test device management methods."""
        # Test get_device
        device = self.model.get_device()
        self.assertIsInstance(device, torch.device)
        
        # Test move_to_device
        if torch.cuda.is_available():
            cuda_device = torch.device("cuda:0")
            self.model.move_to_device(cuda_device)
            self.assertEqual(self.model.get_device().type, "cuda")
    
    def test_parameter_freezing(self):
        """Test parameter freezing functionality."""
        # Initially all parameters should require grad
        for param in self.model.parameters():
            self.assertTrue(param.requires_grad)
        
        # Freeze parameters
        self.model.freeze_parameters()
        for param in self.model.parameters():
            self.assertFalse(param.requires_grad)
        
        # Unfreeze parameters
        self.model.unfreeze_parameters()
        for param in self.model.parameters():
            self.assertTrue(param.requires_grad)
    
    @patch('torch.save')
    def test_save_checkpoint(self, mock_torch_save):
        """Test checkpoint saving."""
        filepath = "/tmp/test_model.pth"
        metadata = {"epoch": 10, "accuracy": 0.95}
        
        self.model.save_checkpoint(filepath, **metadata)
        
        # Verify torch.save was called
        mock_torch_save.assert_called_once()
        
        # Check the saved data structure
        saved_data = mock_torch_save.call_args[0][0]
        self.assertIn("model_state_dict", saved_data)
        self.assertIn("epoch", saved_data)
        self.assertIn("accuracy", saved_data)
    
    @patch('torch.load')
    @patch('os.path.exists')
    def test_load_checkpoint(self, mock_exists, mock_torch_load):
        """Test checkpoint loading."""
        filepath = "/tmp/test_model.pth"
        mock_exists.return_value = True
        
        # Mock the loaded data
        mock_state_dict = self.model.state_dict()
        mock_torch_load.return_value = {
            "model_state_dict": mock_state_dict,
            "epoch": 10,
            "accuracy": 0.95
        }
        
        result = self.model.load_checkpoint(filepath)
        
        # Verify the method calls
        mock_exists.assert_called_once_with(filepath)
        mock_torch_load.assert_called_once_with(filepath, map_location=self.model.get_device())
        
        # Check returned metadata
        self.assertEqual(result["epoch"], 10)
        self.assertEqual(result["accuracy"], 0.95)


class TestBaseTrainer(unittest.TestCase):
    """Test BaseTrainer abstract class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a concrete implementation for testing
        class ConcreteTrainer(BaseTrainer):
            def train_epoch(self, dataloader):
                return {"loss": 0.5, "accuracy": 0.8}
            
            def validate(self, dataloader):
                return {"val_loss": 0.3, "val_accuracy": 0.9}
        
        self.model = Mock()
        self.trainer = ConcreteTrainer(model=self.model)
    
    def test_initialization(self):
        """Test trainer initialization."""
        self.assertIsInstance(self.trainer, BaseTrainer)
        self.assertEqual(self.trainer.model, self.model)
        self.assertEqual(self.trainer.device.type, "cpu")
    
    def test_device_setting(self):
        """Test device setting."""
        if torch.cuda.is_available():
            cuda_trainer = BaseTrainer.__new__(BaseTrainer)
            cuda_trainer.__init__(model=self.model, device="cuda")
            self.assertEqual(cuda_trainer.device.type, "cuda")


class TestBaseDataset(unittest.TestCase):
    """Test BaseDataset abstract class."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create a concrete implementation for testing
        class ConcreteDataset(BaseDataset):
            def __len__(self):
                return 100
            
            def __getitem__(self, idx):
                return torch.randn(3, 32, 32), torch.randint(0, 10, (1,))
        
        self.dataset = ConcreteDataset()
    
    def test_initialization(self):
        """Test dataset initialization."""
        self.assertIsInstance(self.dataset, BaseDataset)
    
    def test_required_methods(self):
        """Test that required methods are implemented."""
        # Test __len__
        length = len(self.dataset)
        self.assertEqual(length, 100)
        
        # Test __getitem__
        item = self.dataset[0]
        self.assertIsInstance(item, tuple)
        self.assertEqual(len(item), 2)  # (data, label)


if __name__ == "__main__":
    unittest.main()
