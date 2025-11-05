"""
Test configuration for pytest.
"""

import pytest
import torch
import numpy as np
import random
import os
import sys

# Add the project root to Python path
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)


@pytest.fixture(scope="session", autouse=True)
def setup_test_environment():
    """Setup test environment with fixed random seeds."""
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    # Set device to CPU for testing
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    
    # Ensure deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@pytest.fixture
def device():
    """Get device for testing (prefer CPU for consistency)."""
    return torch.device("cpu")


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "model": {
            "input_channels": 1,
            "hidden_channels": [64, 64, 64, 64],
            "output_dim": 64,
        },
        "training": {
            "learning_rate": 0.001,
            "episodes": 10,
        },
        "dataset": {
            "n_way": 5,
            "k_shot": 1,
            "q_query": 15,
        }
    }


@pytest.fixture
def sample_few_shot_data():
    """Generate sample few-shot learning data."""
    n_way = 5
    k_shot = 1
    q_query = 15
    image_size = 28
    
    # Support set
    support_images = torch.randn(n_way, k_shot, 1, image_size, image_size)
    support_labels = torch.arange(n_way).repeat_interleave(k_shot)
    
    # Query set  
    query_images = torch.randn(n_way, q_query, 1, image_size, image_size)
    query_labels = torch.arange(n_way).repeat_interleave(q_query)
    
    return {
        "support_images": support_images,
        "support_labels": support_labels,
        "query_images": query_images,
        "query_labels": query_labels,
    }
