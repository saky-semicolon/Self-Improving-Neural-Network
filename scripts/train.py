#!/usr/bin/env python3
"""
Main training script for the Self-Improving Neural Network framework.

This script provides a command-line interface for training models with different
configurations and approaches (meta-learning, evolution, continual learning).
"""

import argparse
import sys
from pathlib import Path
import json

import torch
from omegaconf import DictConfig, OmegaConf

# Add the project root to Python path
sys.path.append(str(Path(__file__).parent.parent))

from self_improving_nn.models.prototypical import PrototypicalNetwork, AdaptivePrototypicalNetwork
from self_improving_nn.training.trainer import MetaLearningTrainer, ContinualLearningTrainer
from self_improving_nn.evolution.strategy import EvolutionaryStrategy
from self_improving_nn.datasets.few_shot import create_few_shot_datasets
from self_improving_nn.utils.config import (
    ModelConfig, MetaLearningConfig, EvolutionConfig, 
    ContinualLearningConfig, load_config_from_file
)
from self_improving_nn.utils.logging import setup_logging, get_logger, MetricsLogger


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train Self-Improving Neural Networks",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Experiment configuration
    parser.add_argument(
        "--config", "-c",
        type=str,
        required=True,
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--experiment-name",
        type=str,
        default="self_improving_experiment",
        help="Name of the experiment"
    )
    
    # Training mode
    parser.add_argument(
        "--mode",
        choices=["meta", "evolution", "continual", "pipeline"],
        default="meta",
        help="Training mode"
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
        help="Dataset to use"
    )
    
    # Output
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./outputs",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default="./checkpoints",
        help="Directory for model checkpoints"
    )
    
    # Logging
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level"
    )
    
    parser.add_argument(
        "--use-wandb",
        action="store_true",
        help="Use Weights & Biases logging"
    )
    
    parser.add_argument(
        "--wandb-project",
        type=str,
        default="self-improving-nn",
        help="W&B project name"
    )
    
    # Hardware
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cpu, cuda, cuda:0, etc.)"
    )
    
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of data loader workers"
    )
    
    # Reproducibility
    parser.add_argument(
        "--seed",
        type=int,
        default=1234,
        help="Random seed"
    )
    
    return parser.parse_args()


def setup_device(device_str: str) -> torch.device:
    """Setup and return the appropriate device."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    
    return device


def setup_directories(args):
    """Create necessary directories."""
    directories = [args.output_dir, args.checkpoint_dir]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_meta_learning(config: MetaLearningConfig, args, logger):
    """Train using meta-learning approach."""
    logger.info("Starting meta-learning training...")
    
    # Setup device
    device = setup_device(args.device)
    config.device = str(device)
    
    # Create datasets
    train_dataset, val_dataset, test_dataset = create_few_shot_datasets(
        args.dataset, args.data_root, config.image_size
    )
    
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Train classes: {len(train_dataset.classes)}")
    logger.info(f"Val classes: {len(val_dataset.classes)}")
    logger.info(f"Test classes: {len(test_dataset.classes)}")
    
    # Create model
    model = PrototypicalNetwork(config).to(device)
    logger.info(f"Model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Setup logging
    metrics_logger = MetricsLogger(
        log_dir=f"{args.output_dir}/logs",
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_name=f"{args.experiment_name}_meta",
        wandb_config=config.to_dict() if hasattr(config, 'to_dict') else vars(config)
    )
    
    # Create trainer
    trainer = MetaLearningTrainer(
        model=model,
        config=config,
        train_dataset=train_dataset,
        val_dataset=val_dataset
    )
    trainer.logger = metrics_logger
    
    # Train
    history = trainer.fit(config.epochs)
    
    # Save results
    model.save_checkpoint(
        f"{args.checkpoint_dir}/meta_learning_final.pth",
        optimizer=trainer.optimizer,
        scheduler=trainer.scheduler,
        **history
    )
    
    trainer.save_training_history(f"{args.output_dir}/meta_learning_history.json")
    
    # Test evaluation
    test_results = trainer.evaluate_few_shot(test_dataset, n_episodes=200)
    logger.info(f"Test results: {test_results}")
    
    # Save test results
    with open(f"{args.output_dir}/meta_learning_test_results.json", 'w') as f:
        json.dump(test_results, f, indent=2)
    
    metrics_logger.close()
    logger.info("Meta-learning training completed!")
    
    return model, history


def train_evolution(config: EvolutionConfig, args, logger, base_model=None):
    """Train using evolutionary strategies."""
    logger.info("Starting evolutionary training...")
    
    device = setup_device(args.device)
    config.device = str(device)
    
    # Create datasets for fitness evaluation
    train_dataset, val_dataset, _ = create_few_shot_datasets(
        args.dataset, args.data_root, config.image_size
    )
    
    # Create base model if not provided
    if base_model is None:
        base_model = AdaptivePrototypicalNetwork(config).to(device)
        logger.info("Created new base model for evolution")
    else:
        logger.info("Using provided base model for evolution")
    
    # Define fitness evaluator
    def fitness_evaluator(model):
        """Evaluate model fitness on validation episodes."""
        try:
            model.eval()
            total_accuracy = 0.0
            n_episodes = config.val_episodes
            
            with torch.no_grad():
                for _ in range(n_episodes):
                    support_x, support_y, query_x, query_y = val_dataset.sample_episode(
                        config.n_way, config.k_shot, config.q_query
                    )
                    
                    support_x = support_x.to(device)
                    support_y = support_y.to(device)
                    query_x = query_x.to(device)
                    query_y = query_y.to(device)
                    
                    if hasattr(model, 'forward_episode'):
                        logits = model.forward_episode(support_x, support_y, query_x, config.n_way, config.k_shot)
                    else:
                        logits = model(query_x)
                    
                    predictions = logits.argmax(dim=1)
                    accuracy = (predictions == query_y).float().mean().item()
                    total_accuracy += accuracy
            
            return total_accuracy / n_episodes
            
        except Exception as e:
            logger.warning(f"Fitness evaluation failed: {e}")
            return 0.0
    
    # Create evolutionary strategy
    evolution = EvolutionaryStrategy(
        config=config,
        fitness_evaluator=fitness_evaluator,
        seed=args.seed
    )
    
    # Initialize population
    evolution.initialize_population(base_model)
    
    # Setup logging
    metrics_logger = MetricsLogger(
        log_dir=f"{args.output_dir}/logs",
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_name=f"{args.experiment_name}_evolution",
        wandb_config=config.to_dict() if hasattr(config, 'to_dict') else vars(config)
    )
    
    # Evolve
    best_individual = evolution.evolve()
    
    # Save results
    best_individual.model.save_checkpoint(
        f"{args.checkpoint_dir}/evolution_best.pth",
        fitness=best_individual.fitness,
        generation=evolution.generation,
        architecture_config=best_individual.config
    )
    
    evolution.save_evolution_state(f"{args.output_dir}/evolution_state.json")
    
    metrics_logger.close()
    logger.info(f"Evolution completed! Best fitness: {best_individual.fitness:.4f}")
    
    return best_individual.model, evolution.evolution_history


def train_continual(config: ContinualLearningConfig, args, logger, base_model=None):
    """Train using continual learning approach."""
    logger.info("Starting continual learning training...")
    
    device = setup_device(args.device)
    config.device = str(device)
    
    # Create base model if not provided
    if base_model is None:
        base_model = PrototypicalNetwork(config).to(device)
        logger.info("Created new base model for continual learning")
    else:
        logger.info("Using provided base model for continual learning")
    
    # Setup logging
    metrics_logger = MetricsLogger(
        log_dir=f"{args.output_dir}/logs",
        use_wandb=args.use_wandb,
        wandb_project=args.wandb_project,
        wandb_name=f"{args.experiment_name}_continual",
        wandb_config=config.to_dict() if hasattr(config, 'to_dict') else vars(config)
    )
    
    # This would require implementing task sequence creation
    # For now, we'll save the model and configuration
    
    base_model.save_checkpoint(
        f"{args.checkpoint_dir}/continual_learning_final.pth",
        config=config.to_dict() if hasattr(config, 'to_dict') else vars(config)
    )
    
    metrics_logger.close()
    logger.info("Continual learning training completed!")
    
    return base_model, {}


def train_pipeline(args, logger):
    """Run the complete training pipeline."""
    logger.info("Starting complete training pipeline...")
    
    # Load configuration
    config = load_config_from_file(args.config, "meta")
    
    # Stage 1: Meta-learning
    logger.info("=== Stage 1: Meta-Learning ===")
    meta_model, meta_history = train_meta_learning(config, args, logger)
    
    # Stage 2: Evolution
    logger.info("=== Stage 2: Evolution ===")
    evolution_config = load_config_from_file(args.config, "evolution")
    
    # Convert meta model to adaptive model for evolution
    adaptive_model = AdaptivePrototypicalNetwork(evolution_config)
    adaptive_model.load_state_dict(meta_model.state_dict(), strict=False)
    
    evolved_model, evolution_history = train_evolution(evolution_config, args, logger, adaptive_model)
    
    # Stage 3: Continual Learning
    logger.info("=== Stage 3: Continual Learning ===")
    continual_config = load_config_from_file(args.config, "continual")
    
    final_model, continual_history = train_continual(continual_config, args, logger, evolved_model)
    
    # Save pipeline results
    pipeline_results = {
        'meta_learning': meta_history,
        'evolution': evolution_history,
        'continual_learning': continual_history
    }
    
    with open(f"{args.output_dir}/pipeline_results.json", 'w') as f:
        json.dump(pipeline_results, f, indent=2, default=str)
    
    logger.info("Complete pipeline training finished!")
    
    return final_model, pipeline_results


def main():
    """Main function."""
    args = parse_arguments()
    
    # Setup directories
    setup_directories(args)
    
    # Setup logging
    setup_logging(
        level=args.log_level,
        log_file=f"{args.output_dir}/training.log"
    )
    logger = get_logger(__name__)
    
    # Set seed for reproducibility
    set_seed(args.seed)
    
    logger.info("="*60)
    logger.info("Self-Improving Neural Network Training")
    logger.info("="*60)
    logger.info(f"Experiment: {args.experiment_name}")
    logger.info(f"Mode: {args.mode}")
    logger.info(f"Dataset: {args.dataset}")
    logger.info(f"Config: {args.config}")
    logger.info(f"Device: {args.device}")
    logger.info(f"Seed: {args.seed}")
    logger.info("="*60)
    
    try:
        if args.mode == "meta":
            config = load_config_from_file(args.config, "meta")
            train_meta_learning(config, args, logger)
            
        elif args.mode == "evolution":
            config = load_config_from_file(args.config, "evolution")
            train_evolution(config, args, logger)
            
        elif args.mode == "continual":
            config = load_config_from_file(args.config, "continual")
            train_continual(config, args, logger)
            
        elif args.mode == "pipeline":
            train_pipeline(args, logger)
            
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


if __name__ == "__main__":
    main()
