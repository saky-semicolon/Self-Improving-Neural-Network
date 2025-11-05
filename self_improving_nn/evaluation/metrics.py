"""Evaluation and benchmarking utilities for the Self-Improving Neural Network framework."""

from typing import Dict, List, Optional, Any, Tuple
import time
import numpy as np
from collections import defaultdict
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..utils.logging import get_logger

logger = get_logger(__name__)


class MetricTracker:
    """
    Tracks and computes various evaluation metrics.
    """
    
    def __init__(self):
        self.metrics = defaultdict(list)
        self.reset()
    
    def reset(self):
        """Reset all tracked metrics."""
        self.metrics.clear()
    
    def update(self, **kwargs):
        """Update metrics with new values."""
        for key, value in kwargs.items():
            if isinstance(value, (list, tuple)):
                self.metrics[key].extend(value)
            else:
                self.metrics[key].append(value)
    
    def compute_statistics(self) -> Dict[str, Dict[str, float]]:
        """Compute statistics for all tracked metrics."""
        stats = {}
        
        for metric_name, values in self.metrics.items():
            if values:
                values_array = np.array(values)
                stats[metric_name] = {
                    'mean': float(np.mean(values_array)),
                    'std': float(np.std(values_array)),
                    'min': float(np.min(values_array)),
                    'max': float(np.max(values_array)),
                    'median': float(np.median(values_array)),
                    'count': len(values)
                }
            else:
                stats[metric_name] = {
                    'mean': 0.0, 'std': 0.0, 'min': 0.0, 
                    'max': 0.0, 'median': 0.0, 'count': 0
                }
        
        return stats
    
    def get_summary(self) -> Dict[str, float]:
        """Get summary statistics (mean values) for all metrics."""
        stats = self.compute_statistics()
        return {name: stat['mean'] for name, stat in stats.items()}


class BenchmarkEvaluator:
    """
    Comprehensive benchmark evaluator for self-improving neural networks.
    """
    
    def __init__(self, device: torch.device = None):
        self.device = device or torch.device('cpu')
        self.results = {}
        
    def evaluate_few_shot_performance(self, 
                                     model: nn.Module,
                                     dataset,  # FewShotDataset
                                     n_way_list: List[int] = [5, 10],
                                     k_shot_list: List[int] = [1, 5],
                                     n_episodes: int = 100,
                                     q_query: int = 15) -> Dict[str, Any]:
        """
        Evaluate few-shot learning performance across different settings.
        
        Args:
            model: Model to evaluate
            dataset: Few-shot dataset
            n_way_list: List of N-way settings to test
            k_shot_list: List of K-shot settings to test
            n_episodes: Number of episodes per setting
            q_query: Number of query examples per class
            
        Returns:
            Dictionary with evaluation results
        """
        logger.info("Evaluating few-shot performance...")
        
        model.eval()
        results = {}
        
        for n_way in n_way_list:
            for k_shot in k_shot_list:
                setting_name = f"{n_way}way_{k_shot}shot"
                logger.info(f"Evaluating {setting_name}...")
                
                accuracies = []
                losses = []
                
                with torch.no_grad():
                    for episode in range(n_episodes):
                        try:
                            # Sample episode
                            support_x, support_y, query_x, query_y = dataset.sample_episode(
                                n_way, k_shot, q_query
                            )
                            
                            # Move to device
                            support_x = support_x.to(self.device)
                            support_y = support_y.to(self.device)
                            query_x = query_x.to(self.device)
                            query_y = query_y.to(self.device)
                            
                            # Forward pass
                            if hasattr(model, 'forward_episode'):
                                logits = model.forward_episode(support_x, support_y, query_x, n_way, k_shot)
                            else:
                                # Fallback for standard models
                                logits = model(query_x)
                            
                            # Compute metrics
                            loss = nn.functional.cross_entropy(logits, query_y)
                            predictions = logits.argmax(dim=1)
                            accuracy = (predictions == query_y).float().mean()
                            
                            accuracies.append(accuracy.item())
                            losses.append(loss.item())
                            
                        except Exception as e:
                            logger.warning(f"Episode {episode} failed: {e}")
                            continue
                
                # Compute statistics
                if accuracies:
                    results[setting_name] = {
                        'accuracy_mean': np.mean(accuracies),
                        'accuracy_std': np.std(accuracies),
                        'accuracy_ci95': 1.96 * np.std(accuracies) / np.sqrt(len(accuracies)),
                        'loss_mean': np.mean(losses),
                        'loss_std': np.std(losses),
                        'n_episodes': len(accuracies)
                    }
                else:
                    results[setting_name] = {
                        'accuracy_mean': 0.0, 'accuracy_std': 0.0, 'accuracy_ci95': 0.0,
                        'loss_mean': float('inf'), 'loss_std': 0.0, 'n_episodes': 0
                    }
        
        return results
    
    def evaluate_continual_learning(self,
                                   model: nn.Module,
                                   task_loaders: List[DataLoader],
                                   task_names: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Evaluate continual learning performance including forgetting metrics.
        
        Args:
            model: Model to evaluate
            task_loaders: List of data loaders for each task
            task_names: Optional names for tasks
            
        Returns:
            Dictionary with continual learning metrics
        """
        logger.info("Evaluating continual learning performance...")
        
        if task_names is None:
            task_names = [f"Task_{i+1}" for i in range(len(task_loaders))]
        
        model.eval()
        
        # Track performance on each task after training on subsequent tasks
        task_performances = []
        
        for task_idx in range(len(task_loaders)):
            current_performance = {}
            
            # Evaluate on all tasks seen so far
            for eval_task_idx in range(task_idx + 1):
                loader = task_loaders[eval_task_idx]
                task_name = task_names[eval_task_idx]
                
                accuracy = self._evaluate_classification_accuracy(model, loader)
                current_performance[task_name] = accuracy
            
            task_performances.append(current_performance)
        
        # Compute forgetting metrics
        forgetting_metrics = self._compute_forgetting_metrics(task_performances, task_names)
        
        return {
            'task_performances': task_performances,
            'forgetting_metrics': forgetting_metrics,
            'final_average_accuracy': np.mean([perf[task_names[i]] for i, perf in enumerate(task_performances[-1:])])
        }
    
    def evaluate_transfer_learning(self,
                                  source_model: nn.Module,
                                  target_loaders: Dict[str, DataLoader],
                                  adaptation_steps: int = 100) -> Dict[str, Any]:
        """
        Evaluate transfer learning across different domains.
        
        Args:
            source_model: Pre-trained source model
            target_loaders: Dictionary mapping domain names to data loaders
            adaptation_steps: Number of adaptation steps per domain
            
        Returns:
            Transfer learning results
        """
        logger.info("Evaluating transfer learning...")
        
        results = {}
        
        for domain_name, loader in target_loaders.items():
            logger.info(f"Evaluating transfer to {domain_name}...")
            
            # Clone model for this domain
            target_model = copy.deepcopy(source_model)
            
            # Simple fine-tuning (could be more sophisticated)
            optimizer = torch.optim.Adam(target_model.parameters(), lr=1e-4)
            
            # Adaptation phase
            target_model.train()
            adaptation_losses = []
            
            for step in range(adaptation_steps):
                try:
                    batch = next(iter(loader))
                    if len(batch) == 2:
                        inputs, targets = batch
                    else:
                        inputs = batch[0]
                        targets = batch[1]
                    
                    inputs = inputs.to(self.device)
                    targets = targets.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = target_model(inputs)
                    loss = nn.functional.cross_entropy(outputs, targets)
                    loss.backward()
                    optimizer.step()
                    
                    adaptation_losses.append(loss.item())
                    
                except Exception as e:
                    logger.warning(f"Adaptation step {step} failed: {e}")
                    continue
            
            # Evaluation phase
            target_model.eval()
            final_accuracy = self._evaluate_classification_accuracy(target_model, loader)
            
            results[domain_name] = {
                'final_accuracy': final_accuracy,
                'adaptation_loss_mean': np.mean(adaptation_losses) if adaptation_losses else float('inf'),
                'adaptation_loss_std': np.std(adaptation_losses) if adaptation_losses else 0.0
            }
        
        return results
    
    def _evaluate_classification_accuracy(self, model: nn.Module, loader: DataLoader) -> float:
        """Evaluate classification accuracy on a data loader."""
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in loader:
                if len(batch) == 2:
                    inputs, targets = batch
                else:
                    inputs = batch[0]
                    targets = batch[1]
                
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                outputs = model(inputs)
                predictions = outputs.argmax(dim=1)
                
                correct += (predictions == targets).sum().item()
                total += targets.size(0)
        
        return correct / total if total > 0 else 0.0
    
    def _compute_forgetting_metrics(self, 
                                   task_performances: List[Dict[str, float]], 
                                   task_names: List[str]) -> Dict[str, float]:
        """Compute forgetting metrics from task performance history."""
        forgetting_metrics = {}
        
        # Average forgetting
        total_forgetting = 0.0
        n_forgetting_measurements = 0
        
        for task_idx, task_name in enumerate(task_names[:-1]):  # Exclude last task
            # Find maximum performance on this task
            max_performance = 0.0
            for perf_idx in range(task_idx, len(task_performances)):
                if task_name in task_performances[perf_idx]:
                    max_performance = max(max_performance, task_performances[perf_idx][task_name])
            
            # Find final performance on this task
            final_performance = task_performances[-1].get(task_name, 0.0)
            
            # Compute forgetting
            forgetting = max_performance - final_performance
            total_forgetting += forgetting
            n_forgetting_measurements += 1
            
            forgetting_metrics[f'{task_name}_forgetting'] = forgetting
            forgetting_metrics[f'{task_name}_max_performance'] = max_performance
            forgetting_metrics[f'{task_name}_final_performance'] = final_performance
        
        # Average forgetting
        forgetting_metrics['average_forgetting'] = (
            total_forgetting / n_forgetting_measurements if n_forgetting_measurements > 0 else 0.0
        )
        
        return forgetting_metrics
    
    def benchmark_computational_cost(self, 
                                    model: nn.Module,
                                    input_shape: Tuple[int, ...],
                                    n_runs: int = 100) -> Dict[str, float]:
        """
        Benchmark computational cost of the model.
        
        Args:
            model: Model to benchmark
            input_shape: Shape of input tensors (batch_size, channels, height, width)
            n_runs: Number of runs for timing
            
        Returns:
            Computational cost metrics
        """
        logger.info("Benchmarking computational cost...")
        
        model.eval()
        
        # Create dummy input
        dummy_input = torch.randn(*input_shape).to(self.device)
        
        # Warm up
        with torch.no_grad():
            for _ in range(10):
                _ = model(dummy_input)
        
        # Timing runs
        torch.cuda.synchronize() if self.device.type == 'cuda' else None
        
        forward_times = []
        
        with torch.no_grad():
            for _ in range(n_runs):
                start_time = time.time()
                _ = model(dummy_input)
                
                if self.device.type == 'cuda':
                    torch.cuda.synchronize()
                
                end_time = time.time()
                forward_times.append(end_time - start_time)
        
        # Memory usage
        if self.device.type == 'cuda':
            memory_allocated = torch.cuda.memory_allocated(self.device) / 1024**2  # MB
            memory_reserved = torch.cuda.memory_reserved(self.device) / 1024**2  # MB
        else:
            memory_allocated = 0.0
            memory_reserved = 0.0
        
        # Parameter count
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'forward_time_mean': np.mean(forward_times),
            'forward_time_std': np.std(forward_times),
            'forward_time_min': np.min(forward_times),
            'forward_time_max': np.max(forward_times),
            'memory_allocated_mb': memory_allocated,
            'memory_reserved_mb': memory_reserved,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'model_size_mb': total_params * 4 / 1024**2  # Assuming float32
        }
    
    def generate_report(self, results: Dict[str, Any], output_path: str) -> None:
        """Generate a comprehensive evaluation report."""
        logger.info(f"Generating evaluation report at {output_path}")
        
        report = {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'evaluation_results': results,
            'summary': self._generate_summary(results)
        }
        
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Report saved to {output_path}")
    
    def _generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate summary statistics from evaluation results."""
        summary = {}
        
        # Few-shot learning summary
        if 'few_shot' in results:
            few_shot_results = results['few_shot']
            accuracies = [res['accuracy_mean'] for res in few_shot_results.values()]
            
            summary['few_shot'] = {
                'average_accuracy': np.mean(accuracies) if accuracies else 0.0,
                'best_accuracy': np.max(accuracies) if accuracies else 0.0,
                'worst_accuracy': np.min(accuracies) if accuracies else 0.0
            }
        
        # Continual learning summary
        if 'continual_learning' in results:
            cl_results = results['continual_learning']
            
            summary['continual_learning'] = {
                'final_average_accuracy': cl_results.get('final_average_accuracy', 0.0),
                'average_forgetting': cl_results.get('forgetting_metrics', {}).get('average_forgetting', 0.0)
            }
        
        # Transfer learning summary
        if 'transfer_learning' in results:
            tl_results = results['transfer_learning']
            accuracies = [res['final_accuracy'] for res in tl_results.values()]
            
            summary['transfer_learning'] = {
                'average_transfer_accuracy': np.mean(accuracies) if accuracies else 0.0,
                'best_transfer_accuracy': np.max(accuracies) if accuracies else 0.0
            }
        
        # Computational cost summary
        if 'computational_cost' in results:
            cc_results = results['computational_cost']
            
            summary['computational_cost'] = {
                'forward_time_ms': cc_results.get('forward_time_mean', 0.0) * 1000,
                'memory_usage_mb': cc_results.get('memory_allocated_mb', 0.0),
                'model_size_mb': cc_results.get('model_size_mb', 0.0),
                'parameter_count': cc_results.get('total_parameters', 0)
            }
        
        return summary
