#!/usr/bin/env python3
"""
NVIDIA Jetson Model Optimizer for Shrimp Counting System.

This module provides TensorRT optimization capabilities specifically designed
for NVIDIA Jetson edge devices, including model conversion, quantization, and
optimization for real-time inference.
"""

import logging
import os
import time
import numpy as np
import torch
import torch.onnx
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
import json

try:
    import tensorrt as trt
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    logging.warning("TensorRT not available. Install tensorrt package for optimization.")

from core.logging import get_logger

logger = get_logger(__name__)


class JetsonModelOptimizer:
    """
    NVIDIA Jetson model optimizer for TensorRT conversion and optimization.
    
    Features:
    - ONNX export from PyTorch models
    - TensorRT engine creation with FP16/INT8 quantization
    - Jetson-specific optimizations
    - Memory usage optimization for edge devices
    - Performance benchmarking and validation
    """
    
    def __init__(self, model_path: str, precision: str = 'fp16', 
                 max_batch_size: int = 1, max_workspace_size: int = 1 << 28):  # 256MB
        """
        Initialize the Jetson model optimizer.
        
        Args:
            model_path: Path to the PyTorch model file
            precision: Target precision ('fp32', 'fp16', 'int8')
            max_batch_size: Maximum batch size for inference
            max_workspace_size: Maximum workspace size for TensorRT (bytes)
        """
        self.model_path = Path(model_path)
        self.precision = precision
        self.max_batch_size = max_batch_size
        self.max_workspace_size = max_workspace_size
        
        # TensorRT components
        self.trt_logger = None
        self.builder = None
        self.network = None
        self.config = None
        self.parser = None
        
        # Optimization settings
        self.optimization_profile = None
        self.calibration_dataset = None
        
        # Performance tracking
        self.optimization_stats = {
            'original_size': 0,
            'optimized_size': 0,
            'optimization_time': 0.0,
            'inference_time': 0.0,
            'memory_usage': 0
        }
        
        logger.info(
            f"Initializing JetsonModelOptimizer with precision={precision}, "
            f"max_batch_size={max_batch_size}, max_workspace_size={max_workspace_size/1e9:.2f}GB"
        )
    
    def optimize_model_for_jetson(self, input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
                                output_dir: Optional[str] = None) -> Optional[str]:
        """
        Complete optimization pipeline for Jetson deployment.
        
        Args:
            input_shape: Input tensor shape (batch, channels, height, width)
            output_dir: Directory to save optimized model
            
        Returns:
            Path to optimized TensorRT engine file, or None if optimization failed
        """
        if not TENSORRT_AVAILABLE:
            logger.error("TensorRT not available. Cannot optimize model.")
            return None
        
        try:
            start_time = time.time()
            
            # Set up output directory
            if output_dir is None:
                output_dir = self.model_path.parent / "jetson_optimized"
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Step 1: Export to ONNX
            onnx_path = output_dir / f"{self.model_path.stem}_optimized.onnx"
            self._export_to_onnx(input_shape, onnx_path)
            
            # Step 2: Create TensorRT engine
            engine_path = output_dir / f"{self.model_path.stem}_jetson.trt"
            self._create_tensorrt_engine(str(onnx_path), str(engine_path), input_shape)
            
            # Step 3: Validate optimization
            self._validate_optimization(str(engine_path), input_shape)
            
            # Step 4: Clean up intermediate files
            if self.precision in ['fp16', 'int8']:
                onnx_path.unlink(missing_ok=True)
            
            optimization_time = time.time() - start_time
            self.optimization_stats['optimization_time'] = optimization_time
            
            logger.info(f"Model optimization completed in {optimization_time:.2f}s")
            logger.info(f"Optimized model saved to: {engine_path}")
            
            return str(engine_path)
            
        except Exception as e:
            logger.error(f"Model optimization failed: {e}")
            return None
    
    def _export_to_onnx(self, input_shape: Tuple[int, int, int, int], onnx_path: Path):
        """Export PyTorch model to ONNX format."""
        logger.info("Exporting model to ONNX format...")
        
        try:
            # Load model
            model = torch.load(self.model_path, map_location='cpu')
            model.eval()
            
            # Create dummy input
            dummy_input = torch.randn(input_shape)
            
            # Export to ONNX
            torch.onnx.export(
                model,
                dummy_input,
                str(onnx_path),
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes={
                    'input': {0: 'batch_size'},
                    'output': {0: 'batch_size'}
                }
            )
            
            # Get model size
            model_size = onnx_path.stat().st_size / (1024 * 1024)  # MB
            self.optimization_stats['original_size'] = model_size
            
            logger.info(f"ONNX model exported successfully: {onnx_path} ({model_size:.2f} MB)")
            
        except Exception as e:
            logger.error(f"ONNX export failed: {e}")
            raise
    
    def _create_tensorrt_engine(self, onnx_path: str, engine_path: str, input_shape: Tuple[int, int, int, int]):
        """Create optimized TensorRT engine from ONNX model."""
        logger.info(f"Creating TensorRT engine with precision: {self.precision}...")
        
        try:
            # Initialize TensorRT
            self.trt_logger = trt.Logger(trt.Logger.WARNING)
            self.builder = trt.Builder(self.trt_logger)
            self.network = self.builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            self.config = self.builder.create_builder_config()
            self.config.max_workspace_size = self.max_workspace_size
            
            # Parse ONNX model
            self.parser = trt.OnnxParser(self.network, self.trt_logger)
            with open(onnx_path, 'rb') as model_file:
                if not self.parser.parse(model_file.read()):
                    logger.error("Failed to parse ONNX model")
                    for error in range(self.parser.num_errors):
                        logger.error(self.parser.get_error(error))
                    raise RuntimeError("ONNX parsing failed")
            
            # Configure precision
            if self.precision == 'fp16':
                if self.builder.platform_has_fast_fp16:
                    self.config.set_flag(trt.BuilderFlag.FP16)
                    logger.info("FP16 precision enabled")
                else:
                    logger.warning("FP16 not supported on this platform, using FP32")
            
            elif self.precision == 'int8':
                if self.builder.platform_has_fast_int8:
                    self.config.set_flag(trt.BuilderFlag.INT8)
                    logger.info("INT8 precision enabled")
                    # TODO: Add calibration data for INT8
                else:
                    logger.warning("INT8 not supported on this platform, using FP32")
            
            # Set optimization profile
            profile = self.builder.create_optimization_profile()
            min_shape = (1, *input_shape[1:])
            opt_shape = input_shape
            max_shape = (self.max_batch_size, *input_shape[1:])
            
            profile.set_shape('input', min_shape, opt_shape, max_shape)
            self.config.add_optimization_profile(profile)
            
            # Build engine
            logger.info("Building TensorRT engine...")
            with self.builder.build_engine(self.network, self.config) as engine:
                # Save engine
                with open(engine_path, 'wb') as f:
                    f.write(engine.serialize())
                
                # Update stats
                engine_size = Path(engine_path).stat().st_size / (1024 * 1024)  # MB
                self.optimization_stats['optimized_size'] = engine_size
                
                logger.info(f"TensorRT engine created: {engine_path} ({engine_size:.2f} MB)")
                
        except Exception as e:
            logger.error(f"TensorRT engine creation failed: {e}")
            raise
    
    def _validate_optimization(self, engine_path: str, input_shape: Tuple[int, int, int, int]):
        """Validate the optimized model performance."""
        logger.info("Validating optimized model performance...")
        
        try:
            # Load and test engine
            with open(engine_path, 'rb') as f:
                runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
                engine = runtime.deserialize_cuda_engine(f.read())
            
            # Create execution context
            context = engine.create_execution_context()
            
            # Allocate buffers
            input_shape_np = np.array(input_shape, dtype=np.int32)
            output_shape = self._get_output_shape(engine, input_shape)
            
            d_input = cuda.mem_alloc(1 * input_shape[0] * input_shape[1] * input_shape[2] * input_shape[3] * 4)
            d_output = cuda.mem_alloc(1 * output_shape[0] * output_shape[1] * output_shape[2] * output_shape[3] * 4)
            bindings = [int(d_input), int(d_output)]
            
            # Warm up
            dummy_input = np.random.randn(*input_shape).astype(np.float32)
            cuda.memcpy_htod(d_input, dummy_input)
            context.execute_v2(bindings)
            cuda.memcpy_dtoh(np.empty(output_shape, dtype=np.float32), d_output)
            
            # Benchmark
            import time
            times = []
            for _ in range(10):
                start = time.time()
                cuda.memcpy_htod(d_input, dummy_input)
                context.execute_v2(bindings)
                cuda.memcpy_dtoh(np.empty(output_shape, dtype=np.float32), d_output)
                times.append(time.time() - start)
            
            avg_time = np.mean(times) * 1000  # ms
            self.optimization_stats['inference_time'] = avg_time
            
            logger.info(f"Validation completed: {avg_time:.2f}ms average inference time")
            logger.info(f"Size reduction: {self.optimization_stats['original_size']:.1f}MB → {self.optimization_stats['optimized_size']:.1f}MB")
            
        except Exception as e:
            logger.error(f"Optimization validation failed: {e}")
            raise
    
    def _get_output_shape(self, engine, input_shape: Tuple[int, int, int, int]) -> Tuple[int, ...]:
        """Get output shape from TensorRT engine."""
        # This is a simplified version - in practice, you'd need to query the engine
        # For YOLOv8, typical output shapes depend on the model variant
        return (input_shape[0], 84, 8400)  # Example for YOLOv8
    
    def get_optimization_report(self) -> Dict[str, Any]:
        """Get comprehensive optimization report."""
        report = {
            'model_path': str(self.model_path),
            'precision': self.precision,
            'optimization_stats': self.optimization_stats.copy(),
            'jetson_compatibility': self._check_jetson_compatibility(),
            'recommendations': self._get_optimization_recommendations()
        }
        return report
    
    def _check_jetson_compatibility(self) -> Dict[str, bool]:
        """Check compatibility with Jetson devices."""
        compatibility = {
            'tensorrt_available': TENSORRT_AVAILABLE,
            'fp16_supported': False,
            'int8_supported': False,
            'cuda_available': torch.cuda.is_available()
        }
        
        if TENSORRT_AVAILABLE:
            builder = trt.Builder(trt.Logger())
            compatibility['fp16_supported'] = builder.platform_has_fast_fp16
            compatibility['int8_supported'] = builder.platform_has_fast_int8
        
        return compatibility
    
    def _get_optimization_recommendations(self) -> List[str]:
        """Get optimization recommendations based on current settings."""
        recommendations = []
        
        if self.precision == 'fp32':
            recommendations.append("Consider using FP16 precision for better performance on Jetson devices")
        
        if self.max_workspace_size < (1 << 30):  # Less than 1GB
            recommendations.append("Consider increasing workspace size for better optimization")
        
        if self.max_batch_size > 1:
            recommendations.append("Multi-batch processing enabled - ensure sufficient memory on Jetson device")
        
        return recommendations


def optimize_model_for_jetson(model_path: str, precision: str = 'fp16', 
                             input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
                             output_dir: Optional[str] = None) -> Optional[str]:
    """
    Convenience function to optimize a model for Jetson deployment.
    
    Args:
        model_path: Path to PyTorch model file
        precision: Target precision ('fp32', 'fp16', 'int8')
        input_shape: Input tensor shape
        output_dir: Output directory for optimized model
        
    Returns:
        Path to optimized TensorRT engine file
    """
    optimizer = JetsonModelOptimizer(model_path, precision=precision)
    return optimizer.optimize_model_for_jetson(input_shape=input_shape, output_dir=output_dir)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python jetson_optimizer.py <model_path> [precision] [output_dir]")
        sys.exit(1)
    
    model_path = sys.argv[1]
    precision = sys.argv[2] if len(sys.argv) > 2 else 'fp16'
    output_dir = sys.argv[3] if len(sys.argv) > 3 else None
    
    print(f"Optimizing model: {model_path}")
    print(f"Target precision: {precision}")
    
    optimizer = JetsonModelOptimizer(model_path, precision=precision)
    optimized_path = optimizer.optimize_model_for_jetson(output_dir=output_dir)
    
    if optimized_path:
        print(f"Optimization successful: {optimized_path}")
        report = optimizer.get_optimization_report()
        print(f"Optimization report: {report}")
    else:
        print("Optimization failed")
        sys.exit(1)