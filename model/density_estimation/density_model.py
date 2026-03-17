#!/usr/bin/env python3
"""
Density Estimation Model for Shrimp Counting.

This module implements a density estimation model based on CSRNet architecture
for counting shrimp in high-density scenarios where object detection struggles.
"""

import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import cv2

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


class CSRNet(nn.Module):
    """
    CSRNet architecture for density map estimation.
    
    Based on the paper: "CSRNet: Dilated Convolutional Neural Networks for Understanding the Highly Congested Scenes"
    """
    
    def __init__(self, load_weights=False):
        super(CSRNet, self).__init__()
        self.seen = 0
        
        # Frontend layers (VGG-16 backbone)
        self.frontend_feat = [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512]
        self.frontend = self._make_layers(self.frontend_feat)
        
        # Backend layers (dilated convolutions)
        self.backend_feat = [512, 512, 512, 256, 128, 64]
        self.backend = self._make_layers(self.backend_feat, in_channels=512, dilation=True)
        
        # Output layer
        self.output_layer = nn.Conv2d(64, 1, kernel_size=1)
        
        if not load_weights:
            mod = torch.load('vgg16_bn-6c64b313.pth')
            self._initialize_weights()
            self.frontend.load_state_dict(mod)
        else:
            self._initialize_weights()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Density map tensor of shape (batch_size, 1, height/4, width/4)
        """
        x = self.frontend(x)
        x = self.backend(x)
        x = self.output_layer(x)
        x = F.upsample(x, scale_factor=8, mode='bilinear', align_corners=False)
        return x
    
    def _make_layers(self, cfg: List[Union[int, str]], in_channels: int = 3, batch_norm: bool = True, dilation: bool = False) -> nn.Sequential:
        """
        Create layers from configuration.
        
        Args:
            cfg: Layer configuration
            in_channels: Number of input channels
            batch_norm: Whether to use batch normalization
            dilation: Whether to use dilated convolutions
            
        Returns:
            Sequential container with layers
        """
        layers = []
        for v in cfg:
            if v == 'M':
                layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
            else:
                conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1, dilation=2 if dilation else 1)
                if batch_norm:
                    layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                else:
                    layers += [conv2d, nn.ReLU(inplace=True)]
                in_channels = v
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)


class DensityCountingModel:
    """
    Density estimation model for shrimp counting in high-density scenarios.
    
    Features:
    - CSRNet-based architecture for density map estimation
    - Pre-trained VGG-16 backbone
    - Density map to count conversion
    - GPU acceleration support
    - Model optimization options
    """
    
    def __init__(self, model_path: Optional[str] = None, device: str = 'auto'):
        """
        Initialize the density counting model.
        
        Args:
            model_path: Path to pre-trained model weights
            device: Device to run inference on ('auto', 'cpu', 'cuda')
        """
        self.model_path = model_path
        self.device = self._get_device(device)
        self.model: Optional[nn.Module] = None
        self.is_loaded = False
        
        logger.info(f"Initializing DensityCountingModel on device: {self.device}")
    
    def _get_device(self, device: str) -> torch.device:
        """Get the appropriate device for inference."""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        elif device == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        else:
            return torch.device('cpu')
    
    def load_model(self, model_path: Optional[str] = None) -> bool:
        """
        Load the pre-trained density estimation model.
        
        Args:
            model_path: Path to model weights (optional if provided in constructor)
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            if model_path:
                self.model_path = model_path
            
            logger.info("Loading CSRNet density estimation model...")
            
            # Create model
            self.model = CSRNet(load_weights=False)
            
            # Load pre-trained weights if available
            if self.model_path and Path(self.model_path).exists():
                logger.info(f"Loading weights from {self.model_path}")
                checkpoint = torch.load(self.model_path, map_location=self.device)
                if 'state_dict' in checkpoint:
                    self.model.load_state_dict(checkpoint['state_dict'])
                else:
                    self.model.load_state_dict(checkpoint)
            else:
                logger.warning("No pre-trained weights found, using randomly initialized model")
            
            # Move model to device
            self.model.to(self.device)
            self.model.eval()
            
            self.is_loaded = True
            logger.info(f"Density counting model loaded successfully on {self.device}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load density counting model: {e}")
            self.is_loaded = False
            return False
    
    def preprocess_image(self, image: Union[np.ndarray, torch.Tensor]) -> torch.Tensor:
        """
        Preprocess image for density estimation.
        
        Args:
            image: Input image (numpy array or tensor)
            
        Returns:
            Preprocessed tensor ready for inference
        """
        if isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Convert to tensor
            image = torch.from_numpy(image).float()
        
        # Ensure image is in the right format (C, H, W)
        if image.dim() == 3 and image.shape[2] == 3:
            image = image.permute(2, 0, 1)  # HWC to CHW
        elif image.dim() == 2:
            image = image.unsqueeze(0)  # Add channel dimension
        
        # Normalize image (ImageNet normalization)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image = (image / 255.0 - mean) / std
        
        # Add batch dimension
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        return image.to(self.device)
    
    def predict_density_map(self, image: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
        """
        Predict density map for the input image.
        
        Args:
            image: Input image (numpy array or tensor)
            
        Returns:
            Density map as numpy array
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        try:
            # Preprocess image
            input_tensor = self.preprocess_image(image)
            
            # Forward pass
            with torch.no_grad():
                density_map = self.model(input_tensor)
            
            # Convert to numpy and squeeze batch dimension
            density_map_np = density_map.squeeze().cpu().numpy()
            
            logger.debug(f"Density map shape: {density_map_np.shape}, sum: {density_map_np.sum():.2f}")
            return density_map_np
            
        except Exception as e:
            logger.error(f"Error in density map prediction: {e}")
            # Return zero map on error
            if isinstance(image, np.ndarray):
                h, w = image.shape[:2]
                return np.zeros((h//4, w//4), dtype=np.float32)
            else:
                return np.zeros((1, 1), dtype=np.float32)
    
    def estimate_count_from_density(self, density_map: np.ndarray) -> float:
        """
        Estimate shrimp count from density map by summing all values.
        
        Args:
            density_map: Predicted density map
            
        Returns:
            Estimated count as float
        """
        if density_map.size == 0:
            return 0.0
        
        count = float(density_map.sum())
        logger.debug(f"Density map sum: {count:.2f}")
        return max(0.0, count)  # Ensure non-negative count
    
    def predict_single(self, image: Union[np.ndarray, torch.Tensor], return_format: str = 'count') -> Union[float, Dict[str, any]]:
        """
        Predict shrimp count for a single image.
        
        Args:
            image: Input image
            return_format: 'count' or 'dict'
            
        Returns:
            Count or dictionary with results
        """
        density_map = self.predict_density_map(image)
        count = self.estimate_count_from_density(density_map)
        
        if return_format == 'dict':
            return {
                'count': count,
                'density_map': density_map,
                'method': 'density_estimation'
            }
        else:
            return count
    
    def predict_batch(self, images: List[Union[np.ndarray, torch.Tensor]]) -> List[float]:
        """
        Predict shrimp counts for a batch of images.
        
        Args:
            images: List of input images
            
        Returns:
            List of predicted counts
        """
        if not self.is_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        counts = []
        for image in images:
            count = self.predict_single(image)
            counts.append(count)
        
        return counts
    
    def get_model_info(self) -> Dict[str, any]:
        """Get information about the loaded model."""
        info = {
            'model_type': 'CSRNet',
            'device': str(self.device),
            'is_loaded': self.is_loaded,
            'model_path': self.model_path
        }
        
        if self.model:
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            info.update({
                'total_parameters': total_params,
                'trainable_parameters': trainable_params
            })
        
        return info
    
    def cleanup(self):
        """Clean up model resources."""
        if self.model:
            del self.model
            self.model = None
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        self.is_loaded = False
        logger.info("Density counting model cleaned up")


def create_density_model(model_path: Optional[str] = None, device: str = 'auto') -> DensityCountingModel:
    """
    Create and load a density counting model.
    
    Args:
        model_path: Path to model weights
        device: Device for inference
        
    Returns:
        Loaded DensityCountingModel instance
    """
    model = DensityCountingModel(model_path=model_path, device=device)
    success = model.load_model()
    
    if not success:
        logger.warning("Failed to load density model, returning unloaded model")
    
    return model


if __name__ == "__main__":
    # Example usage
    import cv2
    
    # Create model
    model = create_density_model()
    
    if model.is_loaded:
        # Load test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Predict density map
        density_map = model.predict_density_map(test_image)
        count = model.estimate_count_from_density(density_map)
        
        print(f"Estimated count: {count:.2f}")
        print(f"Density map shape: {density_map.shape}")
    else:
        print("Model failed to load")