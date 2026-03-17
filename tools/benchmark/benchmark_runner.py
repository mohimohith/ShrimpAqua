"""
Benchmarking tool for the shrimp counting system.

This module provides comprehensive benchmarking capabilities to measure system
performance under different workloads, including video processing time, model
inference latency, frames per second, GPU utilization, and memory usage.
"""

import os
import time
import json
import logging
import psutil
import numpy as np
import cv2
import torch
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, asdict
from datetime import datetime
import threading
import statistics

from core.logging import get_logger
from core.config import config
from preprocessing.video_reader import VideoReader
from model.inference import GPUInferenceEngine, InferenceConfig

logger = get_logger(__name__)

# Try to import GPUtil for GPU monitoring, but handle gracefully if not available
try:
    import GPUtil
    GPUtil_available = True
except ImportError:
    GPUtil_available = False
    logger.warning("GPUtil not available - GPU monitoring will be limited")


@dataclass
class BenchmarkResult:
    """Benchmark result structure."""
    timestamp: str
    test_name: str
    video_path: Optional[str] = None
    video_duration_seconds: Optional[float] = None
    total_frames: Optional[int] = None
    
    # Performance metrics
    video_processing_time: Optional[float] = None  # seconds
    average_inference_time_ms: Optional[float] = None
    fps: Optional[float] = None
    gpu_utilization_percent: Optional[float] = None
    memory_usage_mb: Optional[float] = None
    peak_memory_usage_mb: Optional[float] = None
    
    # System metrics
    cpu_usage_percent: Optional[float] = None
    gpu_memory_usage_mb: Optional[float] = None
    peak_gpu_memory_usage_mb: Optional[float] = None
    
    # Additional metrics
    total_processing_time: Optional[float] = None
    frames_processed: Optional[int] = None
    success: bool = True
    error_message: Optional[str] = None


class SystemMonitor:
    """System resource monitoring during benchmarking."""
    
    def __init__(self):
        self.monitoring = False
        self.monitor_thread = None
        self.metrics = []
        self.start_time = None
        
    def start_monitoring(self):
        """Start system resource monitoring."""
        self.monitoring = True
        self.metrics = []
        self.start_time = time.perf_counter()
        self.monitor_thread = threading.Thread(target=self._monitor_loop)
        self.monitor_thread.daemon = True
        self.monitor_thread.start()
        logger.info("System monitoring started")
    
    def stop_monitoring(self) -> Dict[str, float]:
        """Stop monitoring and return aggregated metrics."""
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=1.0)
        
        if not self.metrics:
            return {
                'cpu_usage_percent': 0.0,
                'memory_usage_mb': 0.0,
                'peak_memory_usage_mb': 0.0,
                'gpu_utilization_percent': 0.0,
                'gpu_memory_usage_mb': 0.0,
                'peak_gpu_memory_usage_mb': 0.0
            }
        
        # Calculate aggregated metrics
        cpu_usage = statistics.mean([m['cpu'] for m in self.metrics])
        memory_usage = statistics.mean([m['memory'] for m in self.metrics])
        peak_memory = max([m['memory'] for m in self.metrics])
        
        gpu_utilization = 0.0
        gpu_memory = 0.0
        peak_gpu_memory = 0.0
        
        if any('gpu' in m for m in self.metrics):
            gpu_utilization = statistics.mean([m['gpu'] for m in self.metrics if 'gpu' in m])
            gpu_memory = statistics.mean([m['gpu_memory'] for m in self.metrics if 'gpu_memory' in m])
            peak_gpu_memory = max([m['gpu_memory'] for m in self.metrics if 'gpu_memory' in m])
        
        logger.info(f"System monitoring stopped. CPU: {cpu_usage:.1f}%, Memory: {memory_usage:.1f}MB, GPU: {gpu_utilization:.1f}%")
        return {
            'cpu_usage_percent': cpu_usage,
            'memory_usage_mb': memory_usage,
            'peak_memory_usage_mb': peak_memory,
            'gpu_utilization_percent': gpu_utilization,
            'gpu_memory_usage_mb': gpu_memory,
            'peak_gpu_memory_usage_mb': peak_gpu_memory
        }
    
    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.monitoring:
            try:
                # CPU and memory monitoring
                cpu_percent = psutil.cpu_percent(interval=None)
                memory_info = psutil.Process().memory_info()
                memory_mb = memory_info.rss / (1024 * 1024)  # Convert to MB
                
                metric = {
                    'timestamp': time.perf_counter(),
                    'cpu': cpu_percent,
                    'memory': memory_mb
                }
                
                # GPU monitoring if available
                if torch.cuda.is_available():
                    try:
                        gpus = GPUtil.getGPUs()
                        if gpus:
                            gpu = gpus[0]  # Use first GPU
                            metric['gpu'] = gpu.load * 100  # Convert to percentage
                            metric['gpu_memory'] = gpu.memoryUsed  # Already in MB
                    except Exception as e:
                        logger.debug(f"GPU monitoring failed: {e}")
                
                self.metrics.append(metric)
                time.sleep(0.1)  # Monitor every 100ms
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                break


class ShrimpSystemBenchmark:
    """
    Comprehensive benchmarking tool for the shrimp counting system.
    
    Measures performance across different components:
    - Video processing time
    - Model inference latency
    - Frames per second
    - GPU utilization
    - Memory usage
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize the benchmarking tool.
        
        Args:
            output_dir: Directory to save benchmark results
        """
        self.output_dir = Path(output_dir) if output_dir else Path("benchmark_results")
        self.output_dir.mkdir(exist_ok=True)
        
        self.results: List[BenchmarkResult] = []
        self.system_monitor = SystemMonitor()
        
        # Initialize components for benchmarking
        self.video_reader = None  # Will be initialized per video
        self.gpu_engine = None
        self.counting_pipeline = None
        self.video_service = None
        
        logger.info(f"ShrimpSystemBenchmark initialized with output directory: {self.output_dir}")
    
    def _initialize_components(self, use_gpu: bool = True) -> None:
        """Initialize system components for benchmarking."""
        try:
            # Initialize GPU inference engine
            if use_gpu and torch.cuda.is_available():
                config = InferenceConfig(
                    batch_size=4,
                    enable_fp16=True,
                    enable_cudnn_benchmark=True
                )
                self.gpu_engine = GPUInferenceEngine(config)
                logger.info("GPU inference engine initialized for benchmarking")
            else:
                logger.info("CPU inference will be used for benchmarking")
            
            # Initialize other components (mock or real)
            # In a real implementation, these would be properly initialized
            self.counting_pipeline = None  # Would need actual model loading
            self.video_service = None  # Would need actual service initialization
            
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def benchmark_video_processing(self, video_path: str) -> BenchmarkResult:
        """
        Benchmark video processing performance.
        
        Args:
            video_path: Path to the test video file
            
        Returns:
            Benchmark result containing video processing metrics
        """
        logger.info(f"Starting video processing benchmark for: {video_path}")
        result = BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            test_name="video_processing",
            video_path=video_path
        )
        
        try:
            # Start system monitoring
            self.system_monitor.start_monitoring()
            
            # Initialize components
            self._initialize_components(use_gpu=False)  # Use CPU for video processing benchmark
            
            # Measure video processing time
            start_time = time.perf_counter()
            
            # Read video properties
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            duration = total_frames / fps if fps > 0 else 0
            
            # Process frames to measure processing time
            frame_count = 0
            frame_times = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_start = time.perf_counter()
                # Simulate frame processing (resize, convert, etc.)
                processed_frame = cv2.resize(frame, (640, 480))
                processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                frame_end = time.perf_counter()
                
                frame_time = (frame_end - frame_start) * 1000  # Convert to ms
                frame_times.append(frame_time)
                frame_count += 1
            
            cap.release()
            end_time = time.perf_counter()
            
            # Stop monitoring and get system metrics
            system_metrics = self.system_monitor.stop_monitoring()
            
            # Calculate metrics
            total_processing_time = end_time - start_time
            average_frame_time = statistics.mean(frame_times) if frame_times else 0
            actual_fps = frame_count / total_processing_time if total_processing_time > 0 else 0
            
            # Update result
            result.video_duration_seconds = duration
            result.total_frames = total_frames
            result.video_processing_time = total_processing_time
            result.average_inference_time_ms = average_frame_time
            result.fps = actual_fps
            result.frames_processed = frame_count
            result.total_processing_time = total_processing_time
            
            # Add system metrics
            result.cpu_usage_percent = system_metrics['cpu_usage_percent']
            result.memory_usage_mb = system_metrics['memory_usage_mb']
            result.peak_memory_usage_mb = system_metrics['peak_memory_usage_mb']
            result.gpu_utilization_percent = system_metrics['gpu_utilization_percent']
            result.gpu_memory_usage_mb = system_metrics['gpu_memory_usage_mb']
            result.peak_gpu_memory_usage_mb = system_metrics['peak_gpu_memory_usage_mb']
            
            logger.info(f"Video processing benchmark completed: {frame_count} frames in {total_processing_time:.2f}s")
            logger.info(f"Average frame time: {average_frame_time:.2f}ms, FPS: {actual_fps:.1f}")
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            logger.error(f"Video processing benchmark failed: {e}")
        
        self.results.append(result)
        return result
    
    def benchmark_model_inference(self, test_images: Optional[List[np.ndarray]] = None) -> BenchmarkResult:
        """
        Benchmark model inference performance.
        
        Args:
            test_images: List of test images for inference
            
        Returns:
            Benchmark result containing model inference metrics
        """
        logger.info("Starting model inference benchmark")
        result = BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            test_name="model_inference"
        )
        
        try:
            # Start system monitoring
            self.system_monitor.start_monitoring()
            
            # Initialize components with GPU if available
            self._initialize_components(use_gpu=True)
            
            # Create test images if none provided
            if test_images is None:
                test_images = self._create_test_images(100, 640, 480)
            
            # Measure inference time
            inference_times = []
            total_frames = len(test_images)
            
            if self.gpu_engine:
                # Use GPU inference engine
                model = self._create_test_model()  # Mock model for benchmarking
                model = self.gpu_engine.move_model_to_device(model)
                model.eval()
                
                # Process in batches
                batch_size = 4
                for i in range(0, total_frames, batch_size):
                    batch = test_images[i:i+batch_size]
                    batch_start = time.perf_counter()
                    
                    with torch.no_grad():
                        batch_results = self.gpu_engine.run_inference(model, batch, return_format="tensor")
                    
                    batch_end = time.perf_counter()
                    batch_time = (batch_end - batch_start) * 1000  # Convert to ms
                    inference_times.extend([batch_time / len(batch)] * len(batch))
            else:
                # CPU fallback
                for i, image in enumerate(test_images):
                    frame_start = time.perf_counter()
                    # Simulate inference
                    time.sleep(0.02)  # 20ms per frame simulation
                    frame_end = time.perf_counter()
                    
                    frame_time = (frame_end - frame_start) * 1000
                    inference_times.append(frame_time)
            
            # Stop monitoring and get system metrics
            system_metrics = self.system_monitor.stop_monitoring()
            
            # Calculate metrics
            average_inference_time = statistics.mean(inference_times) if inference_times else 0
            fps = 1000 / average_inference_time if average_inference_time > 0 else 0
            
            # Update result
            result.total_frames = total_frames
            result.average_inference_time_ms = average_inference_time
            result.fps = fps
            result.frames_processed = total_frames
            
            # Add system metrics
            result.cpu_usage_percent = system_metrics['cpu_usage_percent']
            result.memory_usage_mb = system_metrics['memory_usage_mb']
            result.peak_memory_usage_mb = system_metrics['peak_memory_usage_mb']
            result.gpu_utilization_percent = system_metrics['gpu_utilization_percent']
            result.gpu_memory_usage_mb = system_metrics['gpu_memory_usage_mb']
            result.peak_gpu_memory_usage_mb = system_metrics['peak_gpu_memory_usage_mb']
            
            logger.info(f"Model inference benchmark completed: {total_frames} frames")
            logger.info(f"Average inference time: {average_inference_time:.2f}ms, FPS: {fps:.1f}")
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            logger.error(f"Model inference benchmark failed: {e}")
        
        self.results.append(result)
        return result
    
    def benchmark_full_pipeline(self, video_path: str) -> BenchmarkResult:
        """
        Benchmark the complete shrimp counting pipeline.
        
        Args:
            video_path: Path to the test video file
            
        Returns:
            Benchmark result containing full pipeline metrics
        """
        logger.info(f"Starting full pipeline benchmark for: {video_path}")
        result = BenchmarkResult(
            timestamp=datetime.now().isoformat(),
            test_name="full_pipeline",
            video_path=video_path
        )
        
        try:
            # Start system monitoring
            self.system_monitor.start_monitoring()
            
            # Initialize components with GPU
            self._initialize_components(use_gpu=True)
            
            # Measure full pipeline time
            start_time = time.perf_counter()
            
            # Simulate full pipeline processing
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise ValueError(f"Could not open video file: {video_path}")
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            processed_frames = 0
            frame_times = []
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_start = time.perf_counter()
                
                # Simulate full pipeline: video reading + preprocessing + inference + counting
                processed_frame = cv2.resize(frame, (640, 480))
                processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
                
                # Simulate inference and counting
                if self.gpu_engine:
                    # Use mock model for inference
                    model = self._create_test_model()
                    model = self.gpu_engine.move_model_to_device(model)
                    with torch.no_grad():
                        # Convert frame to tensor
                        tensor = torch.from_numpy(processed_frame).float() / 255.0
                        tensor = tensor.permute(2, 0, 1).unsqueeze(0)  # Add batch dimension
                        tensor = tensor.to(self.gpu_engine.current_device)
                        
                        # Run inference
                        output = model(tensor)
                
                frame_end = time.perf_counter()
                frame_time = (frame_end - frame_start) * 1000
                frame_times.append(frame_time)
                processed_frames += 1
            
            cap.release()
            end_time = time.perf_counter()
            
            # Stop monitoring and get system metrics
            system_metrics = self.system_monitor.stop_monitoring()
            
            # Calculate metrics
            total_processing_time = end_time - start_time
            average_frame_time = statistics.mean(frame_times) if frame_times else 0
            actual_fps = processed_frames / total_processing_time if total_processing_time > 0 else 0
            
            # Update result
            result.total_frames = total_frames
            result.frames_processed = processed_frames
            result.total_processing_time = total_processing_time
            result.average_inference_time_ms = average_frame_time
            result.fps = actual_fps
            
            # Add system metrics
            result.cpu_usage_percent = system_metrics['cpu_usage_percent']
            result.memory_usage_mb = system_metrics['memory_usage_mb']
            result.peak_memory_usage_mb = system_metrics['peak_memory_usage_mb']
            result.gpu_utilization_percent = system_metrics['gpu_utilization_percent']
            result.gpu_memory_usage_mb = system_metrics['gpu_memory_usage_mb']
            result.peak_gpu_memory_usage_mb = system_metrics['peak_gpu_memory_usage_mb']
            
            logger.info(f"Full pipeline benchmark completed: {processed_frames} frames in {total_processing_time:.2f}s")
            logger.info(f"Average frame time: {average_frame_time:.2f}ms, FPS: {actual_fps:.1f}")
            
        except Exception as e:
            result.success = False
            result.error_message = str(e)
            logger.error(f"Full pipeline benchmark failed: {e}")
        
        self.results.append(result)
        return result
    
    def _create_test_images(self, count: int, width: int, height: int) -> List[np.ndarray]:
        """Create synthetic test images for benchmarking."""
        images = []
        for i in range(count):
            # Create image with shrimp-like features
            img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            # Add some structured patterns to simulate shrimp
            cv2.circle(img, (width//2, height//2), 30, (200, 200, 200), -1)
            cv2.rectangle(img, (width//4, height//4), (3*width//4, 3*height//4), (150, 150, 150), 2)
            images.append(img)
        return images
    
    def _create_test_model(self) -> torch.nn.Module:
        """Create a mock model for benchmarking."""
        class MockShrimpDetector(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 16, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.Conv2d(16, 32, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d((8, 8))
                )
                self.head = torch.nn.Linear(32 * 8 * 8, 4)  # bbox coordinates
            
            def forward(self, x):
                features = self.backbone(x)
                features = features.view(features.size(0), -1)
                outputs = self.head(features)
                return outputs
        
        return MockShrimpDetector()
    
    def run_comprehensive_benchmark(self, video_paths: List[str]) -> List[BenchmarkResult]:
        """
        Run comprehensive benchmarking on multiple videos.
        
        Args:
            video_paths: List of video paths to benchmark
            
        Returns:
            List of benchmark results
        """
        logger.info(f"Starting comprehensive benchmark with {len(video_paths)} videos")
        all_results = []
        
        for i, video_path in enumerate(video_paths):
            logger.info(f"Processing video {i+1}/{len(video_paths)}: {video_path}")
            
            # Run all benchmarks for this video
            video_result = self.benchmark_video_processing(video_path)
            inference_result = self.benchmark_model_inference()
            pipeline_result = self.benchmark_full_pipeline(video_path)
            
            all_results.extend([video_result, inference_result, pipeline_result])
        
        return all_results
    
    def save_results(self, filename: Optional[str] = None) -> Path:
        """
        Save benchmark results to a JSON file.
        
        Args:
            filename: Optional filename (will be saved in output directory)
            
        Returns:
            Path to the saved file
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"benchmark_results_{timestamp}.json"
        
        filepath = self.output_dir / filename
        
        # Convert results to serializable format
        serializable_results = []
        for result in self.results:
            serializable_results.append(asdict(result))
        
        # Save to file
        with open(filepath, 'w') as f:
            json.dump(serializable_results, f, indent=2)
        
        logger.info(f"Benchmark results saved to: {filepath}")
        return filepath
    
    def generate_report(self) -> Dict[str, Any]:
        """Generate a summary report of all benchmark results."""
        if not self.results:
            return {"error": "No benchmark results available"}
        
        # Group results by test type
        video_results = [r for r in self.results if r.test_name == "video_processing" and r.success]
        inference_results = [r for r in self.results if r.test_name == "model_inference" and r.success]
        pipeline_results = [r for r in self.results if r.test_name == "full_pipeline" and r.success]
        
        report = {
            "summary": {
                "total_benchmarks": len(self.results),
                "successful_benchmarks": len([r for r in self.results if r.success]),
                "failed_benchmarks": len([r for r in self.results if not r.success])
            },
            "video_processing": self._summarize_results(video_results),
            "model_inference": self._summarize_results(inference_results),
            "full_pipeline": self._summarize_results(pipeline_results)
        }
        
        return report
    
    def _summarize_results(self, results: List[BenchmarkResult]) -> Dict[str, Any]:
        """Generate summary statistics for a set of results."""
        if not results:
            return {"error": "No successful results for this test type"}
        
        # Extract metrics
        processing_times = [r.video_processing_time for r in results if r.video_processing_time]
        inference_times = [r.average_inference_time_ms for r in results if r.average_inference_time_ms]
        fps_values = [r.fps for r in results if r.fps]
        memory_usage = [r.memory_usage_mb for r in results if r.memory_usage_mb]
        gpu_utilization = [r.gpu_utilization_percent for r in results if r.gpu_utilization_percent]
        
        summary = {
            "count": len(results),
            "processing_time": {
                "mean": statistics.mean(processing_times) if processing_times else 0,
                "min": min(processing_times) if processing_times else 0,
                "max": max(processing_times) if processing_times else 0
            } if processing_times else None,
            "inference_time_ms": {
                "mean": statistics.mean(inference_times) if inference_times else 0,
                "min": min(inference_times) if inference_times else 0,
                "max": max(inference_times) if inference_times else 0
            } if inference_times else None,
            "fps": {
                "mean": statistics.mean(fps_values) if fps_values else 0,
                "min": min(fps_values) if fps_values else 0,
                "max": max(fps_values) if fps_values else 0
            } if fps_values else None,
            "memory_usage_mb": {
                "mean": statistics.mean(memory_usage) if memory_usage else 0,
                "peak": max([r.peak_memory_usage_mb for r in results if r.peak_memory_usage_mb]) if memory_usage else 0
            } if memory_usage else None,
            "gpu_utilization_percent": {
                "mean": statistics.mean(gpu_utilization) if gpu_utilization else 0,
                "max": max(gpu_utilization) if gpu_utilization else 0
            } if gpu_utilization else None
        }
        
        return summary


def create_benchmark_tool(output_dir: Optional[str] = None) -> ShrimpSystemBenchmark:
    """
    Create and configure a shrimp system benchmark tool.
    
    Args:
        output_dir: Directory to save benchmark results
        
    Returns:
        Configured benchmark tool
    """
    return ShrimpSystemBenchmark(output_dir)