"""
GPU Inference Engine for Shrimp Detection Models.

This module provides GPU acceleration for shrimp detection inference with automatic
device detection, memory management, and batch processing optimization.
"""

import os
import time
import logging
import torch
import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Union, Tuple
from pathlib import Path
from dataclasses import dataclass, asdict
import json

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


@dataclass
class GPUDeviceInfo:
    """GPU device information structure."""
    device_name: str
    device_index: int
    cuda_capability: Tuple[int, int]
    total_memory_gb: float
    available_memory_gb: float
    driver_version: str
    is_available: bool
    supports_fp16: bool
    compute_capability: float


@dataclass
class InferenceConfig:
    """Configuration for GPU inference."""
    # Device settings
    preferred_device: str = "auto"  # auto, cuda, cpu
    device_index: int = 0
    allow_cpu_fallback: bool = True
    
    # Memory management
    max_memory_usage_gb: Optional[float] = None
    memory_fraction: float = 0.8  # Use 80% of available memory
    
    # Performance settings
    enable_fp16: bool = True
    batch_size: int = 4
    num_workers: int = 4
    
    # Optimization settings
    enable_cudnn_benchmark: bool = True
    enable_cudnn_deterministic: bool = False
    pin_memory: bool = True


class GPUInferenceEngine:
    """
    GPU inference engine for shrimp detection models.
    
    Provides automatic GPU detection, device management, and optimized inference
    with support for batch processing and memory management.
    """
    
    def __init__(self, config: Optional[InferenceConfig] = None):
        """
        Initialize GPU inference engine.
        
        Args:
            config: Inference configuration
        """
        self.config = config or InferenceConfig()
        self.device_info = None
        self.current_device = None
        self.is_gpu_available = False
        self.supports_fp16 = False
        
        # Initialize device detection and configuration
        self._detect_device()
        self._configure_pytorch()
        
        logger.info(f"GPU Inference Engine initialized: {self.device_info}")
    
    def _detect_device(self) -> None:
        """Detect available GPU devices and configure device settings."""
        try:
            # Check CUDA availability
            self.is_gpu_available = torch.cuda.is_available()
            
            if self.is_gpu_available:
                # Get GPU information
                device_count = torch.cuda.device_count()
                device_index = min(self.config.device_index, device_count - 1)
                
                # Get device properties
                device_name = torch.cuda.get_device_name(device_index)
                device_capability = torch.cuda.get_device_capability(device_index)
                total_memory = torch.cuda.get_device_properties(device_index).total_memory / (1024**3)  # GB
                driver_version = torch.version.cuda
                
                # Check FP16 support (compute capability >= 7.0)
                self.supports_fp16 = device_capability[0] >= 7
                
                # Get available memory
                torch.cuda.empty_cache()
                allocated_memory = torch.cuda.memory_allocated(device_index) / (1024**3)  # GB
                available_memory = total_memory - allocated_memory
                
                # Create device info
                self.device_info = GPUDeviceInfo(
                    device_name=device_name,
                    device_index=device_index,
                    cuda_capability=device_capability,
                    total_memory_gb=total_memory,
                    available_memory_gb=available_memory,
                    driver_version=driver_version,
                    is_available=True,
                    supports_fp16=self.supports_fp16,
                    compute_capability=device_capability[0] + device_capability[1] / 10.0
                )
                
                # Set current device
                self.current_device = torch.device(f"cuda:{device_index}")
                
                logger.info(
                    f"GPU detected: {device_name} (CUDA {driver_version}), "
                    f"Memory: {total_memory:.1f}GB total, {available_memory:.1f}GB available, "
                    f"FP16 support: {self.supports_fp16}"
                )
                
            else:
                # CPU fallback
                self.device_info = GPUDeviceInfo(
                    device_name="CPU",
                    device_index=-1,
                    cuda_capability=(0, 0),
                    total_memory_gb=0.0,
                    available_memory_gb=0.0,
                    driver_version="N/A",
                    is_available=False,
                    supports_fp16=False,
                    compute_capability=0.0
                )
                self.current_device = torch.device("cpu")
                
                logger.info("No GPU available, using CPU for inference")
                
        except Exception as e:
            logger.error(f"Error detecting GPU device: {e}")
            self.device_info = None
            self.current_device = torch.device("cpu")
            self.is_gpu_available = False
            self.supports_fp16 = False
    
    def _configure_pytorch(self) -> None:
        """Configure PyTorch settings for optimal performance."""
        try:
            if self.is_gpu_available and self.config.enable_cudnn_benchmark:
                torch.backends.cudnn.benchmark = True
                logger.info("Enabled CUDNN benchmark mode for optimal performance")
            
            if self.config.enable_cudnn_deterministic:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                logger.info("Enabled CUDNN deterministic mode for reproducible results")
            
            # Set memory fraction if specified
            if self.is_gpu_available and self.config.max_memory_usage_gb:
                torch.cuda.set_per_process_memory_fraction(
                    self.config.max_memory_usage_gb / self.device_info.total_memory_gb
                )
                logger.info(f"Set GPU memory limit to {self.config.max_memory_usage_gb}GB")
                
        except Exception as e:
            logger.warning(f"Failed to configure PyTorch settings: {e}")
    
    def detect_device(self) -> Dict[str, Any]:
        """
        Detect and return current device information.
        
        Returns:
            Dictionary containing device information
        """
        if self.device_info:
            return asdict(self.device_info)
        else:
            return {
                "device_name": "Unknown",
                "device_index": -1,
                "is_available": False,
                "supports_fp16": False
            }
    
    def move_model_to_device(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Move model to the appropriate device (GPU or CPU).
        
        Args:
            model: PyTorch model to move
            
        Returns:
            Model moved to the appropriate device
        """
        try:
            # Move model to device
            model = model.to(self.current_device)
            
            # Enable FP16 if supported and enabled in config
            if self.is_gpu_available and self.config.enable_fp16 and self.supports_fp16:
                model = model.half()
                logger.info(f"Model moved to {self.current_device} with FP16 precision")
            else:
                logger.info(f"Model moved to {self.current_device} with FP32 precision")
            
            return model
            
        except Exception as e:
            logger.error(f"Failed to move model to device: {e}")
            raise
    
    def _prepare_batch(self, images: List[np.ndarray]) -> torch.Tensor:
        """
        Prepare batch of images for inference.
        
        Args:
            images: List of numpy arrays (H, W, C) format
            
        Returns:
            Prepared tensor for model input
        """
        try:
            # Convert to tensor and normalize
            tensors = []
            for img in images:
                # Convert BGR to RGB if needed (OpenCV format)
                if img.shape[2] == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                
                # Convert to tensor and normalize to [0, 1]
                tensor = torch.from_numpy(img).float() / 255.0
                tensor = tensor.permute(2, 0, 1)  # HWC to CHW
                tensors.append(tensor)
            
            # Stack into batch
            batch = torch.stack(tensors, dim=0)
            
            # Move to device
            if self.is_gpu_available:
                if self.config.enable_fp16 and self.supports_fp16:
                    batch = batch.half()
                batch = batch.to(self.current_device, non_blocking=self.config.pin_memory)
            
            return batch
            
        except Exception as e:
            logger.error(f"Failed to prepare batch: {e}")
            raise
    
    def run_inference(
        self, 
        model: torch.nn.Module, 
        images: List[np.ndarray],
        return_format: str = "dict"
    ) -> Union[List[Dict], torch.Tensor]:
        """
        Run inference on a batch of images using GPU acceleration.
        
        Args:
            model: PyTorch model
            images: List of input images as numpy arrays
            return_format: Output format ('dict' or 'tensor')
            
        Returns:
            Inference results in specified format
        """
        try:
            # Ensure model is on correct device
            model_device = next(model.parameters()).device
            if model_device != self.current_device:
                model = self.move_model_to_device(model)
            
            # Prepare batch
            batch = self._prepare_batch(images)
            
            # Run inference
            model.eval()
            with torch.no_grad():
                start_time = time.perf_counter()
                outputs = model(batch)
                inference_time = (time.perf_counter() - start_time) * 1000  # ms
            
            # Process outputs
            if return_format == "dict":
                results = self._process_outputs(outputs, inference_time, len(images))
            else:
                results = outputs
            
            # Log performance metrics
            self._log_inference_metrics(len(images), inference_time, batch.element_size() * batch.numel())
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to run inference: {e}")
            raise
    
    def _process_outputs(self, outputs: torch.Tensor, inference_time: float, batch_size: int) -> List[Dict]:
        """
        Process model outputs into structured format.
        
        Args:
            outputs: Raw model outputs
            inference_time: Inference time in milliseconds
            batch_size: Number of images in batch
            
        Returns:
            List of detection results
        """
        results = []
        try:
            # Process each item in batch
            for i in range(batch_size):
                result = {
                    "detections": [],
                    "inference_time_ms": inference_time / batch_size,
                    "device_used": str(self.current_device),
                    "batch_size": batch_size,
                    "memory_usage_mb": self._get_memory_usage()
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"Failed to process outputs: {e}")
            return [{"error": str(e), "inference_time_ms": inference_time}]
    
    def _get_memory_usage(self) -> float:
        """Get current GPU memory usage in MB."""
        try:
            if self.is_gpu_available:
                return torch.cuda.memory_allocated(self.current_device) / (1024**2)
            else:
                return 0.0
        except Exception:
            return 0.0
    
    def _log_inference_metrics(self, batch_size: int, inference_time: float, data_size: int) -> None:
        """Log inference performance metrics."""
        try:
            fps = batch_size / (inference_time / 1000.0) if inference_time > 0 else 0
            throughput = data_size / (inference_time / 1000.0) if inference_time > 0 else 0
            
            logger.info(
                f"Inference: {batch_size} images, {inference_time:.2f}ms, "
                f"{fps:.1f} FPS, {throughput/1e6:.2f} GB/s, "
                f"Device: {self.current_device}, Memory: {self._get_memory_usage():.1f}MB"
            )
            
        except Exception as e:
            logger.warning(f"Failed to log inference metrics: {e}")
    
    def optimize_for_inference(self, model: torch.nn.Module) -> torch.nn.Module:
        """
        Apply inference optimizations to the model.
        
        Args:
            model: PyTorch model to optimize
            
        Returns:
            Optimized model
        """
        try:
            # Move to device
            model = self.move_model_to_device(model)
            
            # Apply optimizations
            model.eval()
            if hasattr(model, 'fuse'):
                model.fuse()  # Fuse conv+bn layers if supported
            
            logger.info("Model optimized for inference")
            return model
            
        except Exception as e:
            logger.warning(f"Failed to optimize model for inference: {e}")
            return model
    
    def get_device_status(self) -> Dict[str, Any]:
        """Get comprehensive device status information."""
        try:
            status = {
                "inference_device": str(self.current_device),
                "gpu_available": self.is_gpu_available,
                "supports_fp16": self.supports_fp16,
                "memory_usage_mb": self._get_memory_usage(),
                "config": asdict(self.config)
            }
            
            if self.device_info:
                status["device_info"] = asdict(self.device_info)
            
            return status
            
        except Exception as e:
            logger.error(f"Failed to get device status: {e}")
            return {"error": str(e)}
    
    def cleanup(self) -> None:
        """Clean up GPU memory and resources."""
        try:
            if self.is_gpu_available:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                logger.info("GPU memory cleaned up")
        except Exception as e:
            logger.warning(f"Failed to cleanup GPU memory: {e}")


def create_gpu_inference_engine(config: Optional[InferenceConfig] = None) -> GPUInferenceEngine:
    """
    Create and configure GPU inference engine.
    
    Args:
        config: Inference configuration
        
    Returns:
        Configured GPU inference engine
    """
    return GPUInferenceEngine(config)


def benchmark_gpu_inference(
    model: torch.nn.Module,
    test_images: List[np.ndarray],
    config: Optional[InferenceConfig] = None
) -> Dict[str, Any]:
    """
    Benchmark GPU inference performance.
    
    Args:
        model: PyTorch model to benchmark
        test_images: Test images for benchmarking
        config: Inference configuration
        
    Returns:
        Benchmark results
    """
    try:
        # Create inference engine
        engine = GPUInferenceEngine(config)
        
        # Optimize model
        model = engine.optimize_for_inference(model)
        
        # Run benchmark
        batch_size = config.batch_size if config else 4
        results = []
        total_time = 0
        
        for i in range(0, len(test_images), batch_size):
            batch = test_images[i:i+batch_size]
            batch_results = engine.run_inference(model, batch)
            results.extend(batch_results)
            total_time += sum(r.get("inference_time_ms", 0) for r in batch_results)
        
        # Calculate statistics
        avg_time = total_time / len(results) if results else 0
        fps = len(test_images) / (total_time / 1000.0) if total_time > 0 else 0
        
        benchmark_result = {
            "success": True,
            "device_used": str(engine.current_device),
            "total_images": len(test_images),
            "total_time_ms": total_time,
            "avg_time_per_image_ms": avg_time,
            "fps": fps,
            "memory_usage_mb": engine._get_memory_usage(),
            "device_info": engine.detect_device()
        }
        
        logger.info(
            f"Benchmark completed: {len(test_images)} images, "
            f"{total_time:.2f}ms total, {avg_time:.2f}ms avg, {fps:.1f} FPS"
        )
        
        return benchmark_result
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        return {"success": False, "error": str(e)}