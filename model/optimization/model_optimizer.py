"""
Model optimization module for shrimp detection models.

This module provides functionality to optimize YOLOv8 models for faster inference
through various techniques including FP16 precision, ONNX export, and TensorRT conversion.
"""

import os
import time
import logging
import numpy as np
import torch
import cv2
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
import json

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


@dataclass
class OptimizationConfig:
    """Configuration for model optimization."""
    # ONNX export settings
    opset_version: int = 17
    dynamic_axes: bool = True
    simplify: bool = True
    
    # TensorRT settings
    trt_precision: str = "fp16"  # fp16, fp32, int8
    trt_workspace_size: int = 1024  # MB
    trt_max_batch_size: int = 32
    
    # FP16 settings
    fp16_enabled: bool = True
    
    # Benchmarking settings
    benchmark_iterations: int = 100
    benchmark_warmup_iterations: int = 10
    input_size: Tuple[int, int] = (640, 640)


class ModelOptimizer:
    """
    Model optimizer for shrimp detection models.
    
    Provides methods to optimize YOLOv8 models for faster inference through:
    - FP16 half precision inference
    - ONNX export
    - TensorRT engine generation
    """
    
    def __init__(self, config: Optional[OptimizationConfig] = None):
        """
        Initialize model optimizer.
        
        Args:
            config: Optimization configuration
        """
        self.config = config or OptimizationConfig()
        self.original_model = None
        self.optimized_model = None
        self.optimization_results = {}
        
        # Setup directories
        self.setup_directories()
        
        logger.info(f"ModelOptimizer initialized with config: {self.config}")
    
    def setup_directories(self) -> None:
        """Setup required directories for optimization outputs."""
        self.output_dir = Path(config.storage.results_dir) / "optimization"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.onnx_dir = self.output_dir / "onnx"
        self.onnx_dir.mkdir(exist_ok=True)
        
        self.trt_dir = self.output_dir / "tensorrt"
        self.trt_dir.mkdir(exist_ok=True)
        
        self.benchmark_dir = self.output_dir / "benchmarks"
        self.benchmark_dir.mkdir(exist_ok=True)
    
    def load_model(self, model_path: Union[str, Path]) -> bool:
        """
        Load YOLOv8 model for optimization.
        
        Args:
            model_path: Path to the trained model
            
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            logger.info(f"Loading model from: {model_path}")
            
            # Import YOLOv8
            from ultralytics import YOLO
            
            # Load model
            self.original_model = YOLO(str(model_path))
            
            # Set model to evaluation mode
            self.original_model.model.eval()
            
            logger.info(f"Model loaded successfully: {self.original_model.model.__class__.__name__}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load model from {model_path}: {e}")
            return False
    
    def export_to_onnx(
        self, 
        model_path: Union[str, Path], 
        output_path: Union[str, Path],
        input_shape: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """
        Export model to ONNX format for optimization.
        
        Args:
            model_path: Path to the trained model
            output_path: Path where ONNX model will be saved
            input_shape: Input shape for ONNX export (height, width)
            
        Returns:
            Dictionary containing export results
        """
        try:
            logger.info(f"Exporting model to ONNX: {output_path}")
            
            # Load model if not already loaded
            if self.original_model is None:
                if not self.load_model(model_path):
                    return {"success": False, "error": "Failed to load model"}
            
            # Set input shape
            if input_shape is None:
                input_shape = self.config.input_size
            
            # Prepare export arguments
            export_args = {
                'format': 'onnx',
                'imgsz': input_shape,
                'opset': self.config.opset_version,
                'dynamic': self.config.dynamic_axes,
                'simplify': self.config.simplify,
                'half': self.config.fp16_enabled,
                'device': config.model.device
            }
            
            # Export model
            export_result = self.original_model.export(**export_args)
            
            # Save ONNX model to specified path
            onnx_path = Path(export_result)
            if onnx_path.exists():
                output_path = Path(output_path)
                output_path.parent.mkdir(parents=True, exist_ok=True)
                onnx_path.rename(output_path)
                
                logger.info(f"ONNX model exported successfully: {output_path}")
                
                return {
                    "success": True,
                    "onnx_path": str(output_path),
                    "model_size_mb": output_path.stat().st_size / (1024 * 1024),
                    "input_shape": input_shape,
                    "opset_version": self.config.opset_version,
                    "dynamic_axes": self.config.dynamic_axes,
                    "simplified": self.config.simplify
                }
            else:
                return {"success": False, "error": "ONNX export failed - file not created"}
                
        except Exception as e:
            logger.error(f"Failed to export model to ONNX: {e}")
            return {"success": False, "error": str(e)}
    
    def convert_to_tensorrt(
        self, 
        onnx_path: Union[str, Path], 
        engine_path: Union[str, Path],
        precision: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Convert ONNX model to TensorRT engine for maximum performance.
        
        Args:
            onnx_path: Path to ONNX model
            engine_path: Path where TensorRT engine will be saved
            precision: Precision for TensorRT (fp16, fp32, int8)
            
        Returns:
            Dictionary containing conversion results
        """
        try:
            logger.info(f"Converting ONNX to TensorRT: {engine_path}")
            
            # Check if TensorRT is available
            try:
                import tensorrt as trt
                from cuda import cudart
            except ImportError:
                logger.warning("TensorRT not available. Skipping TensorRT conversion.")
                return {
                    "success": False, 
                    "error": "TensorRT not installed",
                    "skipped": True
                }
            
            # Set precision
            if precision is None:
                precision = self.config.trt_precision
            
            # Create TensorRT builder
            TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(TRT_LOGGER)
            network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
            parser = trt.OnnxParser(network, TRT_LOGGER)
            
            # Parse ONNX model
            onnx_path = Path(onnx_path)
            with open(onnx_path, 'rb') as model_file:
                if not parser.parse(model_file.read()):
                    error_msgs = []
                    for error in range(parser.num_errors):
                        error_msgs.append(str(parser.get_error(error)))
                    return {"success": False, "error": f"Failed to parse ONNX: {'; '.join(error_msgs)}"}
            
            # Configure builder
            config = builder.create_builder_config()
            config.max_workspace_size = self.config.trt_workspace_size * (1024 ** 3)  # Convert MB to bytes
            
            # Set precision
            if precision == "fp16":
                if builder.platform_has_fast_fp16:
                    config.set_flag(trt.BuilderFlag.FP16)
                    logger.info("Using FP16 precision for TensorRT")
                else:
                    logger.warning("FP16 not supported on this platform, using FP32")
            elif precision == "int8":
                if builder.platform_has_fast_int8:
                    config.set_flag(trt.BuilderFlag.INT8)
                    logger.info("Using INT8 precision for TensorRT")
                else:
                    logger.warning("INT8 not supported on this platform, using FP32")
            
            # Build engine
            profile = builder.create_optimization_profile()
            input_tensor = network.get_input(0)
            input_shape = [1, 3] + list(self.config.input_size)  # [batch, channels, height, width]
            
            profile.set_shape(input_tensor.name, input_shape, input_shape, input_shape)
            config.add_optimization_profile(profile)
            
            # Serialize engine
            serialized_engine = builder.build_serialized_network(network, config)
            
            if serialized_engine is None:
                return {"success": False, "error": "Failed to build TensorRT engine"}
            
            # Save engine
            engine_path = Path(engine_path)
            engine_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(engine_path, 'wb') as f:
                f.write(serialized_engine)
            
            logger.info(f"TensorRT engine created successfully: {engine_path}")
            
            return {
                "success": True,
                "engine_path": str(engine_path),
                "engine_size_mb": engine_path.stat().st_size / (1024 * 1024),
                "precision": precision,
                "workspace_size_mb": self.config.trt_workspace_size,
                "max_batch_size": self.config.trt_max_batch_size
            }
            
        except Exception as e:
            logger.error(f"Failed to convert ONNX to TensorRT: {e}")
            return {"success": False, "error": str(e)}
    
    def enable_fp16_inference(self, model_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Enable FP16 half precision inference for the model.
        
        Args:
            model_path: Path to the model
            
        Returns:
            Dictionary containing FP16 optimization results
        """
        try:
            logger.info(f"Enabling FP16 inference for model: {model_path}")
            
            # Load model if not already loaded
            if self.original_model is None:
                if not self.load_model(model_path):
                    return {"success": False, "error": "Failed to load model"}
            
            # Convert model to FP16
            self.original_model.model.half()
            
            # Test FP16 inference
            test_input = torch.randn(1, 3, *self.config.input_size).half().to(config.model.device)
            
            with torch.no_grad():
                _ = self.original_model.model(test_input)
            
            logger.info("FP16 inference enabled successfully")
            
            return {
                "success": True,
                "fp16_enabled": True,
                "model_dtype": str(self.original_model.model.dtype),
                "test_input_shape": list(test_input.shape)
            }
            
        except Exception as e:
            logger.error(f"Failed to enable FP16 inference: {e}")
            return {"success": False, "error": str(e)}
    
    def benchmark_model(
        self, 
        model_path: Union[str, Path],
        test_images: Optional[list] = None,
        input_shape: Optional[Tuple[int, int]] = None
    ) -> Dict[str, Any]:
        """
        Benchmark model inference speed and accuracy.
        
        Args:
            model_path: Path to the model to benchmark
            test_images: List of test images for benchmarking
            input_shape: Input shape for benchmarking
            
        Returns:
            Dictionary containing benchmark results
        """
        try:
            logger.info(f"Benchmarking model: {model_path}")
            
            # Load model if not already loaded
            if self.original_model is None:
                if not self.load_model(model_path):
                    return {"success": False, "error": "Failed to load model"}
            
            # Set input shape
            if input_shape is None:
                input_shape = self.config.input_size
            
            # Generate test data if not provided
            if test_images is None:
                test_images = self._generate_test_images(input_shape, 10)
            
            # Warmup
            logger.info("Starting benchmark warmup...")
            self._warmup_model(test_images[:self.config.benchmark_warmup_iterations])
            
            # Benchmark inference time
            logger.info("Starting inference benchmark...")
            inference_times = self._benchmark_inference(test_images)
            
            # Calculate statistics
            mean_time = np.mean(inference_times)
            std_time = np.std(inference_times)
            min_time = np.min(inference_times)
            max_time = np.max(inference_times)
            fps = 1000.0 / mean_time  # Frames per second
            
            benchmark_result = {
                "success": True,
                "model_path": str(model_path),
                "input_shape": input_shape,
                "iterations": len(test_images),
                "mean_inference_time_ms": float(mean_time),
                "std_inference_time_ms": float(std_time),
                "min_inference_time_ms": float(min_time),
                "max_inference_time_ms": float(max_time),
                "fps": float(fps),
                "total_benchmark_time_ms": float(np.sum(inference_times)),
                "all_times_ms": [float(t) for t in inference_times]
            }
            
            logger.info(
                f"Benchmark completed: {mean_time:.2f}±{std_time:.2f}ms "
                f"(min: {min_time:.2f}ms, max: {max_time:.2f}ms, fps: {fps:.1f})"
            )
            
            return benchmark_result
            
        except Exception as e:
            logger.error(f"Failed to benchmark model: {e}")
            return {"success": False, "error": str(e)}
    
    def _generate_test_images(self, input_shape: Tuple[int, int], count: int) -> list:
        """Generate synthetic test images for benchmarking."""
        test_images = []
        for _ in range(count):
            # Generate random image with shrimp-like features
            img = np.random.randint(0, 255, (*input_shape, 3), dtype=np.uint8)
            test_images.append(img)
        return test_images
    
    def _warmup_model(self, test_images: list) -> None:
        """Warm up the model for stable benchmarking."""
        for img in test_images:
            _ = self.original_model.predict(img, verbose=False)
    
    def _benchmark_inference(self, test_images: list) -> np.ndarray:
        """Benchmark inference time for test images."""
        inference_times = []
        
        for img in test_images:
            # Measure inference time
            start_time = time.perf_counter()
            _ = self.original_model.predict(img, verbose=False)
            end_time = time.perf_counter()
            
            # Convert to milliseconds
            inference_time = (end_time - start_time) * 1000.0
            inference_times.append(inference_time)
        
        return np.array(inference_times)
    
    def optimize_pipeline(
        self, 
        model_path: Union[str, Path],
        output_base_path: Union[str, Path],
        enable_onnx: bool = True,
        enable_tensorrt: bool = True,
        enable_fp16: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete optimization pipeline.
        
        Args:
            model_path: Path to the original model
            output_base_path: Base path for optimized models
            enable_onnx: Enable ONNX export
            enable_tensorrt: Enable TensorRT conversion
            enable_fp16: Enable FP16 optimization
            
        Returns:
            Dictionary containing complete optimization results
        """
        try:
            logger.info("Starting complete optimization pipeline")
            
            output_base_path = Path(output_base_path)
            optimization_results = {
                "original_model": str(model_path),
                "optimization_timestamp": time.time(),
                "steps": {}
            }
            
            # Benchmark original model
            logger.info("Benchmarking original model...")
            original_benchmark = self.benchmark_model(model_path)
            optimization_results["steps"]["original_benchmark"] = original_benchmark
            
            # Step 1: ONNX export
            if enable_onnx:
                logger.info("Step 1: ONNX export")
                onnx_path = output_base_path / "optimized_model.onnx"
                onnx_result = self.export_to_onnx(model_path, onnx_path)
                optimization_results["steps"]["onnx_export"] = onnx_result
                
                if onnx_result["success"]:
                    # Benchmark ONNX model (if we had ONNX runtime, but for now skip)
                    logger.info("ONNX export completed successfully")
                else:
                    logger.warning("ONNX export failed, continuing with other optimizations")
            
            # Step 2: FP16 optimization
            if enable_fp16:
                logger.info("Step 2: FP16 optimization")
                fp16_result = self.enable_fp16_inference(model_path)
                optimization_results["steps"]["fp16_optimization"] = fp16_result
                
                if fp16_result["success"]:
                    # Benchmark FP16 model
                    fp16_benchmark = self.benchmark_model(model_path)
                    optimization_results["steps"]["fp16_benchmark"] = fp16_benchmark
                else:
                    logger.warning("FP16 optimization failed")
            
            # Step 3: TensorRT conversion
            if enable_tensorrt and enable_onnx:
                logger.info("Step 3: TensorRT conversion")
                if optimization_results["steps"]["onnx_export"]["success"]:
                    onnx_path = optimization_results["steps"]["onnx_export"]["onnx_path"]
                    trt_path = output_base_path / "optimized_model.trt"
                    trt_result = self.convert_to_tensorrt(onnx_path, trt_path)
                    optimization_results["steps"]["tensorrt_conversion"] = trt_result
                else:
                    logger.warning("Skipping TensorRT conversion due to ONNX export failure")
            
            # Save optimization results
            results_path = output_base_path / "optimization_results.json"
            with open(results_path, 'w') as f:
                json.dump(optimization_results, f, indent=2, default=str)
            
            # Log summary
            self._log_optimization_summary(optimization_results)
            
            logger.info("Optimization pipeline completed successfully")
            return optimization_results
            
        except Exception as e:
            logger.error(f"Optimization pipeline failed: {e}")
            return {"success": False, "error": str(e)}
    
    def _log_optimization_summary(self, results: Dict[str, Any]) -> None:
        """Log optimization summary with performance improvements."""
        try:
            original_time = results["steps"]["original_benchmark"].get("mean_inference_time_ms", 0)
            fp16_time = results["steps"].get("fp16_benchmark", {}).get("mean_inference_time_ms", original_time)
            
            logger.info("=" * 60)
            logger.info("OPTIMIZATION SUMMARY")
            logger.info("=" * 60)
            logger.info(f"Original inference time: {original_time:.2f}ms")
            logger.info(f"FP16 inference time: {fp16_time:.2f}ms")
            logger.info(f"Speed improvement: {((original_time - fp16_time) / original_time * 100):.1f}%")
            logger.info(f"FPS improvement: {(1000/fp16_time - 1000/original_time):.1f} fps")
            logger.info("=" * 60)
            
        except Exception as e:
            logger.error(f"Failed to log optimization summary: {e}")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.original_model = None
        self.optimized_model = None
        logger.info("ModelOptimizer cleanup completed")


def optimize_shrimp_model(
    model_path: Union[str, Path],
    output_path: Union[str, Path],
    config: Optional[OptimizationConfig] = None
) -> Dict[str, Any]:
    """
    Convenience function to optimize a shrimp detection model.
    
    Args:
        model_path: Path to the trained model
        output_path: Output directory for optimized models
        config: Optimization configuration
        
    Returns:
        Dictionary containing optimization results
    """
    optimizer = ModelOptimizer(config)
    try:
        results = optimizer.optimize_pipeline(
            model_path=model_path,
            output_base_path=output_path,
            enable_onnx=True,
            enable_tensorrt=True,
            enable_fp16=True
        )
        return results
    finally:
        optimizer.cleanup()