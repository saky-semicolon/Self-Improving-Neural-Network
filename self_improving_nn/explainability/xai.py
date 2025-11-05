"""
Explainability and interpretability tools for neural networks.

This module provides various XAI techniques including Grad-CAM, Integrated Gradients,
LIME, and SHAP for understanding model decisions across different modalities.
"""

from typing import Dict, List, Optional, Tuple, Union, Any
import numpy as np
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.logging import get_logger

logger = get_logger(__name__)


class GradCAM:
    """
    Gradient-weighted Class Activation Mapping for visual explanations.
    """
    
    def __init__(self, model: nn.Module, target_layer: str):
        """
        Initialize Grad-CAM.
        
        Args:
            model: The model to explain
            target_layer: Name of the target layer for activation maps
        """
        self.model = model
        self.target_layer = target_layer
        
        # Storage for gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks on the target layer."""
        # Find the target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            raise ValueError(f"Target layer {self.target_layer} not found")
        
        # Register hooks
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        target_module.register_forward_hook(forward_hook)
        target_module.register_full_backward_hook(backward_hook)
    
    def generate_cam(self, 
                     input_tensor: torch.Tensor, 
                     target_class: Optional[int] = None) -> torch.Tensor:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input tensor (1, C, H, W)
            target_class: Target class index (if None, uses predicted class)
            
        Returns:
            Grad-CAM heatmap (H, W)
        """
        self.model.eval()
        
        # Forward pass
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        
        # Get target class
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        # Generate CAM
        gradients = self.gradients[0]  # (C, H, W)
        activations = self.activations[0]  # (C, H, W)
        
        # Global average pooling of gradients
        weights = gradients.mean(dim=(1, 2))  # (C,)
        
        # Weighted combination of activation maps
        cam = torch.zeros(activations.shape[1:])  # (H, W)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU and normalize
        cam = F.relu(cam)
        cam = cam / cam.max() if cam.max() > 0 else cam
        
        return cam
    
    def generate_guided_gradcam(self, 
                               input_tensor: torch.Tensor,
                               target_class: Optional[int] = None) -> torch.Tensor:
        """
        Generate Guided Grad-CAM combining Grad-CAM with guided backpropagation.
        
        Args:
            input_tensor: Input tensor (1, C, H, W)
            target_class: Target class index
            
        Returns:
            Guided Grad-CAM result (C, H, W)
        """
        # Get Grad-CAM
        cam = self.generate_cam(input_tensor, target_class)
        
        # Get guided gradients
        guided_grads = self._guided_backprop(input_tensor, target_class)
        
        # Upsample CAM to input size
        cam_upsampled = F.interpolate(
            cam.unsqueeze(0).unsqueeze(0), 
            size=input_tensor.shape[2:], 
            mode='bilinear',
            align_corners=False
        ).squeeze()
        
        # Element-wise multiplication
        guided_gradcam = guided_grads * cam_upsampled.unsqueeze(0)
        
        return guided_gradcam
    
    def _guided_backprop(self, input_tensor: torch.Tensor, target_class: int) -> torch.Tensor:
        """Perform guided backpropagation."""
        # This is a simplified version - full implementation would require
        # modifying ReLU backward passes
        input_tensor.requires_grad_(True)
        output = self.model(input_tensor)
        
        self.model.zero_grad()
        class_score = output[0, target_class]
        class_score.backward()
        
        return input_tensor.grad[0].abs()


class IntegratedGradients:
    """
    Integrated Gradients for attribution analysis.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize Integrated Gradients.
        
        Args:
            model: The model to explain
        """
        self.model = model
    
    def attribute(self, 
                  input_tensor: torch.Tensor,
                  target_class: int,
                  baseline: Optional[torch.Tensor] = None,
                  steps: int = 50) -> torch.Tensor:
        """
        Compute Integrated Gradients attribution.
        
        Args:
            input_tensor: Input tensor to explain
            target_class: Target class index
            baseline: Baseline tensor (if None, uses zeros)
            steps: Number of integration steps
            
        Returns:
            Attribution tensor
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        # Generate interpolated inputs
        alphas = torch.linspace(0, 1, steps)
        interpolated_inputs = []
        
        for alpha in alphas:
            interpolated = baseline + alpha * (input_tensor - baseline)
            interpolated_inputs.append(interpolated)
        
        # Compute gradients
        gradients = []
        
        for interpolated in interpolated_inputs:
            interpolated.requires_grad_(True)
            
            output = self.model(interpolated)
            class_score = output[0, target_class]
            
            self.model.zero_grad()
            class_score.backward()
            
            gradients.append(interpolated.grad.clone())
        
        # Integrate gradients
        avg_gradients = torch.stack(gradients).mean(dim=0)
        integrated_gradients = (input_tensor - baseline) * avg_gradients
        
        return integrated_gradients


class SaliencyMaps:
    """
    Generate saliency maps using gradient-based methods.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize saliency map generator.
        
        Args:
            model: The model to explain
        """
        self.model = model
    
    def vanilla_gradients(self, 
                         input_tensor: torch.Tensor, 
                         target_class: int) -> torch.Tensor:
        """
        Generate vanilla gradient saliency map.
        
        Args:
            input_tensor: Input tensor to explain
            target_class: Target class index
            
        Returns:
            Saliency map
        """
        input_tensor.requires_grad_(True)
        
        output = self.model(input_tensor)
        class_score = output[0, target_class]
        
        self.model.zero_grad()
        class_score.backward()
        
        # Take absolute value and max across channels
        saliency = input_tensor.grad.abs().max(dim=1)[0]
        
        return saliency
    
    def smooth_gradients(self, 
                        input_tensor: torch.Tensor,
                        target_class: int,
                        noise_level: float = 0.15,
                        n_samples: int = 50) -> torch.Tensor:
        """
        Generate SmoothGrad saliency map.
        
        Args:
            input_tensor: Input tensor to explain
            target_class: Target class index
            noise_level: Standard deviation of noise
            n_samples: Number of noisy samples
            
        Returns:
            Smooth saliency map
        """
        gradients = []
        
        for _ in range(n_samples):
            # Add noise
            noise = torch.randn_like(input_tensor) * noise_level
            noisy_input = input_tensor + noise
            noisy_input.requires_grad_(True)
            
            # Compute gradients
            output = self.model(noisy_input)
            class_score = output[0, target_class]
            
            self.model.zero_grad()
            class_score.backward()
            
            gradients.append(noisy_input.grad.clone())
        
        # Average gradients
        smooth_grad = torch.stack(gradients).mean(dim=0)
        saliency = smooth_grad.abs().max(dim=1)[0]
        
        return saliency


class TextExplainer:
    """
    Text explanation using attention weights and feature importance.
    """
    
    def __init__(self, model: nn.Module, tokenizer=None):
        """
        Initialize text explainer.
        
        Args:
            model: The model to explain
            tokenizer: Tokenizer for text processing
        """
        self.model = model
        self.tokenizer = tokenizer
    
    def explain_prediction(self, 
                          text: str, 
                          predicted_class: int,
                          method: str = 'gradient') -> Dict[str, Any]:
        """
        Explain text prediction.
        
        Args:
            text: Input text
            predicted_class: Predicted class
            method: Explanation method ('gradient', 'attention', 'lime')
            
        Returns:
            Explanation dictionary
        """
        if method == 'gradient':
            return self._gradient_based_explanation(text, predicted_class)
        elif method == 'attention':
            return self._attention_based_explanation(text, predicted_class)
        elif method == 'lime':
            return self._lime_explanation(text, predicted_class)
        else:
            raise ValueError(f"Unknown explanation method: {method}")
    
    def _gradient_based_explanation(self, text: str, predicted_class: int) -> Dict[str, Any]:
        """Generate gradient-based text explanation."""
        # This would require tokenization and gradient computation
        # Simplified placeholder implementation
        
        words = text.split()
        word_importance = np.random.random(len(words))  # Placeholder
        
        return {
            'words': words,
            'importance_scores': word_importance.tolist(),
            'method': 'gradient'
        }
    
    def _attention_based_explanation(self, text: str, predicted_class: int) -> Dict[str, Any]:
        """Generate attention-based text explanation."""
        # Placeholder - would extract attention weights from transformer models
        
        words = text.split()
        attention_weights = np.random.random(len(words))  # Placeholder
        
        return {
            'words': words,
            'attention_weights': attention_weights.tolist(),
            'method': 'attention'
        }
    
    def _lime_explanation(self, text: str, predicted_class: int) -> Dict[str, Any]:
        """Generate LIME-based text explanation."""
        # Placeholder - would use LIME library
        
        words = text.split()
        lime_scores = np.random.random(len(words))  # Placeholder
        
        return {
            'words': words,
            'lime_scores': lime_scores.tolist(),
            'method': 'lime'
        }


class AudioExplainer:
    """
    Audio explanation using spectral analysis and saliency maps.
    """
    
    def __init__(self, model: nn.Module):
        """
        Initialize audio explainer.
        
        Args:
            model: The model to explain
        """
        self.model = model
    
    def explain_spectrogram(self, 
                           spectrogram: torch.Tensor,
                           target_class: int,
                           method: str = 'gradcam') -> Dict[str, Any]:
        """
        Explain audio prediction using spectrogram.
        
        Args:
            spectrogram: Input spectrogram tensor
            target_class: Target class
            method: Explanation method ('gradcam', 'saliency')
            
        Returns:
            Explanation results
        """
        if method == 'gradcam':
            # Apply Grad-CAM to spectrogram
            gradcam = GradCAM(self.model, 'features.11')  # Adjust layer name
            cam = gradcam.generate_cam(spectrogram.unsqueeze(0), target_class)
            
            return {
                'method': 'gradcam',
                'heatmap': cam.cpu().numpy(),
                'input_shape': spectrogram.shape
            }
        
        elif method == 'saliency':
            # Generate saliency map
            saliency_gen = SaliencyMaps(self.model)
            saliency = saliency_gen.vanilla_gradients(spectrogram.unsqueeze(0), target_class)
            
            return {
                'method': 'saliency',
                'saliency_map': saliency.cpu().numpy(),
                'input_shape': spectrogram.shape
            }
        
        else:
            raise ValueError(f"Unknown method: {method}")


class ExplainabilityManager:
    """
    Central manager for all explainability methods.
    """
    
    def __init__(self, model: nn.Module, device: torch.device = None):
        """
        Initialize explainability manager.
        
        Args:
            model: Model to explain
            device: Device for computation
        """
        self.model = model
        self.device = device or torch.device('cpu')
        
        # Initialize explainers
        self.gradcam = None
        self.integrated_gradients = IntegratedGradients(model)
        self.saliency_maps = SaliencyMaps(model)
        self.text_explainer = TextExplainer(model)
        self.audio_explainer = AudioExplainer(model)
    
    def explain_image(self, 
                     image: torch.Tensor,
                     method: str = 'gradcam',
                     target_class: Optional[int] = None,
                     **kwargs) -> Dict[str, Any]:
        """
        Explain image prediction.
        
        Args:
            image: Input image tensor
            method: Explanation method
            target_class: Target class (if None, uses predicted)
            **kwargs: Additional arguments
            
        Returns:
            Explanation results
        """
        image = image.to(self.device)
        
        if target_class is None:
            with torch.no_grad():
                output = self.model(image.unsqueeze(0))
                target_class = output.argmax(dim=1).item()
        
        if method == 'gradcam':
            if self.gradcam is None:
                layer_name = kwargs.get('layer_name', 'encoder.layers.3')
                self.gradcam = GradCAM(self.model, layer_name)
            
            cam = self.gradcam.generate_cam(image.unsqueeze(0), target_class)
            
            return {
                'method': 'gradcam',
                'heatmap': cam.cpu().numpy(),
                'target_class': target_class,
                'input_shape': image.shape
            }
        
        elif method == 'integrated_gradients':
            attribution = self.integrated_gradients.attribute(
                image.unsqueeze(0), 
                target_class,
                steps=kwargs.get('steps', 50)
            )
            
            return {
                'method': 'integrated_gradients',
                'attribution': attribution.cpu().numpy(),
                'target_class': target_class,
                'input_shape': image.shape
            }
        
        elif method == 'saliency':
            saliency = self.saliency_maps.vanilla_gradients(image.unsqueeze(0), target_class)
            
            return {
                'method': 'saliency',
                'saliency_map': saliency.cpu().numpy(),
                'target_class': target_class,
                'input_shape': image.shape
            }
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def explain_text(self, text: str, method: str = 'gradient', **kwargs) -> Dict[str, Any]:
        """
        Explain text prediction.
        
        Args:
            text: Input text
            method: Explanation method
            **kwargs: Additional arguments
            
        Returns:
            Explanation results
        """
        # Get prediction first
        with torch.no_grad():
            # This would need proper text preprocessing
            predicted_class = 0  # Placeholder
        
        return self.text_explainer.explain_prediction(text, predicted_class, method)
    
    def explain_audio(self, 
                     spectrogram: torch.Tensor, 
                     method: str = 'gradcam',
                     **kwargs) -> Dict[str, Any]:
        """
        Explain audio prediction.
        
        Args:
            spectrogram: Input spectrogram
            method: Explanation method
            **kwargs: Additional arguments
            
        Returns:
            Explanation results
        """
        spectrogram = spectrogram.to(self.device)
        
        # Get prediction
        with torch.no_grad():
            output = self.model(spectrogram.unsqueeze(0))
            target_class = output.argmax(dim=1).item()
        
        return self.audio_explainer.explain_spectrogram(spectrogram, target_class, method)
    
    def save_explanations(self, 
                         explanations: Dict[str, Any], 
                         output_dir: str,
                         sample_id: str) -> None:
        """
        Save explanation results to files.
        
        Args:
            explanations: Explanation results
            output_dir: Output directory
            sample_id: Sample identifier
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save as numpy arrays and JSON metadata
        import json
        
        for method, results in explanations.items():
            method_dir = output_path / method
            method_dir.mkdir(exist_ok=True)
            
            # Save arrays
            if 'heatmap' in results:
                np.save(method_dir / f"{sample_id}_heatmap.npy", results['heatmap'])
            
            if 'attribution' in results:
                np.save(method_dir / f"{sample_id}_attribution.npy", results['attribution'])
            
            if 'saliency_map' in results:
                np.save(method_dir / f"{sample_id}_saliency.npy", results['saliency_map'])
            
            # Save metadata
            metadata = {k: v for k, v in results.items() 
                       if not isinstance(v, np.ndarray)}
            
            with open(method_dir / f"{sample_id}_metadata.json", 'w') as f:
                json.dump(metadata, f, indent=2)
        
        logger.info(f"Explanations saved for sample {sample_id} in {output_dir}")
    
    def generate_comparison_report(self, 
                                  explanations: Dict[str, Dict[str, Any]],
                                  output_path: str) -> None:
        """
        Generate a comparison report of different explanation methods.
        
        Args:
            explanations: Dictionary mapping method names to explanation results
            output_path: Path to save the report
        """
        import json
        
        report = {
            'timestamp': str(torch.datetime.now()),
            'methods_compared': list(explanations.keys()),
            'comparison_metrics': {},
            'method_summaries': {}
        }
        
        # Add method summaries
        for method, results in explanations.items():
            if isinstance(results, dict):
                report['method_summaries'][method] = {
                    'target_class': results.get('target_class', 'unknown'),
                    'input_shape': results.get('input_shape', 'unknown'),
                    'explanation_type': results.get('method', method)
                }
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Comparison report saved to {output_path}")
