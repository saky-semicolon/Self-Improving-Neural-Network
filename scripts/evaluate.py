#!/usr/bin/env python3
"""
Evaluation script for the Self-Improving Neural Network framework.

This script evaluates trained models on various benchmarks and generates
comprehensive evaluation reports.
"""

import argparse
import sys
from pathlib import Path
import json

import torch

# Add the project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from self_improving_nn.models.prototypical import PrototypicalNetwork
from self_improving_nn.datasets.few_shot import create_few_shot_datasets
from self_improving_nn.evaluation.metrics import BenchmarkEvaluator
from self_improving_nn.utils.config import ModelConfig, load_config_from_file
from self_improving_nn.utils.logging import setup_logging, get_logger


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluate Self-Improving Neural Networks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Model and configuration
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint"
    )
    
    parser.add_argument(
        "--config",
        type=str,
        help="Path to model configuration file"
    )
    
    # Evaluation settings
    parser.add_argument(
        "--eval-mode",
        choices=["few-shot", "continual", "transfer", "computational", "all"],
        default="all",
        help="Evaluation mode"
    )
    
    # Data
    parser.add_argument(
        "--data-root",
        type=str,
        default="./data",
        help="Root directory for datasets"
    )
    
    parser.add_argument(
        "--dataset",
        choices=["omniglot", "miniimagenet", "tieredimagenet"],
        default="omniglot",
        help="Dataset to use for evaluation"
    )
    
    # Few-shot evaluation settings
    parser.add_argument(
        "--n-way",
        type=int,
        nargs='+',
        default=[5, 10],
        help="N-way settings for few-shot evaluation"
    )
    
    parser.add_argument(
        "--k-shot",
        type=int,
        nargs='+',
        default=[1, 5],
        help="K-shot settings for few-shot evaluation"
    )
    
    parser.add_argument(
        "--n-episodes",
        type=int,
        default=600,
        help="Number of episodes for few-shot evaluation"
    )
    
    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./evaluation_results",
        help="Output directory for results"
    )
    
    # Hardware
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, cuda:0, etc.)"
    )
    
    # Logging
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    return parser.parse_args()


def setup_device(device_str: str) -> torch.device:
    """Setup and return the appropriate device."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    
    return device


def load_model_from_checkpoint(checkpoint_path: str, config_path: str = None, device: torch.device = None):
    """Load model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load configuration
    if config_path:
        config = load_config_from_file(config_path, "model")
    elif 'config' in checkpoint:
        config_dict = checkpoint['config']
        config = ModelConfig(**config_dict)
    else:
        # Use default configuration
        config = ModelConfig()
    
    # Create and load model
    model = PrototypicalNetwork(config)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    model.to(device)
    model.eval()
    
    return model, config


def evaluate_few_shot(model, evaluator, dataset, args, logger):
    """Evaluate few-shot learning performance."""
    logger.info("Evaluating few-shot learning performance...")
    
    results = evaluator.evaluate_few_shot_performance(
        model=model,
        dataset=dataset,
        n_way_list=args.n_way,
        k_shot_list=args.k_shot,
        n_episodes=args.n_episodes
    )
    
    # Log results
    for setting, metrics in results.items():
        accuracy = metrics['accuracy_mean']
        ci = metrics['accuracy_ci95']
        logger.info(f"{setting}: {accuracy*100:.2f}% ± {ci*100:.2f}%")
    
    return results


def evaluate_computational_cost(model, evaluator, args, logger):
    """Evaluate computational cost."""
    logger.info("Evaluating computational cost...")
    
    # Default input shape for image models
    input_shape = (32, 3, 84, 84)  # batch_size, channels, height, width
    
    results = evaluator.benchmark_computational_cost(
        model=model,
        input_shape=input_shape,
        n_runs=100
    )
    
    # Log results
    logger.info(f"Forward time: {results['forward_time_mean']*1000:.2f} ms")
    logger.info(f"Memory usage: {results['memory_allocated_mb']:.1f} MB")
    logger.info(f"Model size: {results['model_size_mb']:.1f} MB")
    logger.info(f"Parameters: {results['total_parameters']:,}")
    
    return results


def main():
    """Main evaluation function."""
    args = parse_arguments()
    
    # Setup directories
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logging
    setup_logging(
        level=args.log_level,
        log_file=str(output_dir / "evaluation.log")
    )
    logger = get_logger(__name__)
    
    # Setup device
    device = setup_device(args.device)
    
    logger.info("="*60)
    logger.info("Self-Improving Neural Network Evaluation")
    logger.info("="*60)
    logger.info(f"Checkpoint: {args.checkpoint}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Evaluation mode: {args.eval_mode}")
    logger.info(f"Device: {device}")
    logger.info("="*60)
    
    try:
        # Load model
        logger.info("Loading model...")
        model, config = load_model_from_checkpoint(args.checkpoint, args.config, device)
        logger.info(f"Model loaded successfully")
        
        # Create evaluator
        evaluator = BenchmarkEvaluator(device=device)
        
        # Load datasets
        logger.info("Loading datasets...")
        _, _, test_dataset = create_few_shot_datasets(
            args.dataset, args.data_root, image_size=84
        )
        logger.info(f"Test dataset loaded: {len(test_dataset.classes)} classes")
        
        # Run evaluations
        all_results = {}
        
        if args.eval_mode in ["few-shot", "all"]:
            few_shot_results = evaluate_few_shot(model, evaluator, test_dataset, args, logger)
            all_results['few_shot'] = few_shot_results
        
        if args.eval_mode in ["computational", "all"]:
            computational_results = evaluate_computational_cost(model, evaluator, args, logger)
            all_results['computational_cost'] = computational_results
        
        # Generate and save report
        report_path = output_dir / "evaluation_report.json"
        evaluator.generate_report(all_results, str(report_path))
        
        # Save detailed results
        results_path = output_dir / "detailed_results.json"
        with open(results_path, 'w') as f:
            json.dump(all_results, f, indent=2, default=str)
        
        logger.info(f"Evaluation completed successfully!")
        logger.info(f"Results saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Evaluation failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
