"""
Test script for the shrimp counting system benchmarking tool.

This script tests the ShrimpSystemBenchmark class and demonstrates its usage
for comprehensive system performance measurement.
"""

import os
import sys
import time
import logging
import json
import numpy as np
import cv2
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from tools.benchmark import ShrimpSystemBenchmark, BenchmarkResult, SystemMonitor, create_benchmark_tool
from core.logging import get_logger

logger = get_logger(__name__)


def test_system_monitor():
    """Test system resource monitoring functionality."""
    print("=" * 60)
    print("TESTING SYSTEM MONITORING")
    print("=" * 60)
    
    # Test 1: Basic monitoring
    print("\n--- Test 1: Basic System Monitoring ---")
    try:
        monitor = SystemMonitor()
        monitor.start_monitoring()
        
        # Simulate some work
        time.sleep(1.0)
        for i in range(1000000):
            pass  # CPU work
        
        # Create some memory usage
        data = [np.random.rand(100, 100) for _ in range(100)]
        time.sleep(1.0)
        del data
        
        metrics = monitor.stop_monitoring()
        
        print(f"✓ System monitoring completed successfully")
        print(f"  CPU Usage: {metrics['cpu_usage_percent']:.1f}%")
        print(f"  Memory Usage: {metrics['memory_usage_mb']:.1f} MB")
        print(f"  Peak Memory: {metrics['peak_memory_usage_mb']:.1f} MB")
        print(f"  GPU Utilization: {metrics['gpu_utilization_percent']:.1f}%")
        print(f"  GPU Memory: {metrics['gpu_memory_usage_mb']:.1f} MB")
        print(f"  Peak GPU Memory: {metrics['peak_gpu_memory_usage_mb']:.1f} MB")
        
    except Exception as e:
        print(f"✗ System monitoring failed: {e}")
    
    # Test 2: Monitoring with GPU
    print("\n--- Test 2: GPU Monitoring ---")
    try:
        import torch
        if torch.cuda.is_available():
            monitor = SystemMonitor()
            monitor.start_monitoring()
            
            # Simulate GPU work
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            x = torch.randn(1000, 1000).to(device)
            y = torch.randn(1000, 1000).to(device)
            result = torch.mm(x, y)
            time.sleep(0.5)
            
            metrics = monitor.stop_monitoring()
            print(f"✓ GPU monitoring completed successfully")
            print(f"  GPU Utilization: {metrics['gpu_utilization_percent']:.1f}%")
            print(f"  GPU Memory: {metrics['gpu_memory_usage_mb']:.1f} MB")
        else:
            print("⚠ GPU not available, skipping GPU monitoring test")
            
    except Exception as e:
        print(f"✗ GPU monitoring failed: {e}")


def test_benchmark_result():
    """Test benchmark result structure."""
    print("\n" + "=" * 60)
    print("TESTING BENCHMARK RESULT STRUCTURE")
    print("=" * 60)
    
    print("\n--- Test 1: Create Benchmark Result ---")
    try:
        result = BenchmarkResult(
            timestamp="2026-03-17T12:00:00",
            test_name="test_benchmark",
            video_path="test_video.mp4",
            video_duration_seconds=30.0,
            total_frames=900,
            video_processing_time=2.5,
            average_inference_time_ms=20.5,
            fps=45.2,
            gpu_utilization_percent=68.3,
            memory_usage_mb=512.4,
            peak_memory_usage_mb=768.2,
            cpu_usage_percent=45.1,
            gpu_memory_usage_mb=1024.0,
            peak_gpu_memory_usage_mb=1536.0,
            total_processing_time=3.2,
            frames_processed=900,
            success=True
        )
        
        print(f"✓ Benchmark result created successfully")
        print(f"  Test Name: {result.test_name}")
        print(f"  Video Path: {result.video_path}")
        print(f"  Video Duration: {result.video_duration_seconds}s")
        print(f"  Total Frames: {result.total_frames}")
        print(f"  Processing Time: {result.video_processing_time}s")
        print(f"  Average Inference Time: {result.average_inference_time_ms}ms")
        print(f"  FPS: {result.fps}")
        print(f"  GPU Utilization: {result.gpu_utilization_percent}%")
        print(f"  Memory Usage: {result.memory_usage_mb} MB")
        print(f"  Success: {result.success}")
        
        # Test serialization
        result_dict = result.__dict__
        json_str = json.dumps(result_dict, indent=2)
        print(f"✓ Benchmark result serializable to JSON")
        print(f"  JSON size: {len(json_str)} characters")
        
    except Exception as e:
        print(f"✗ Benchmark result test failed: {e}")


def test_benchmark_creation():
    """Test benchmark tool creation and initialization."""
    print("\n" + "=" * 60)
    print("TESTING BENCHMARK TOOL CREATION")
    print("=" * 60)
    
    print("\n--- Test 1: Create Benchmark Tool ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_benchmark_results")
        print(f"✓ Benchmark tool created successfully")
        print(f"  Output directory: {benchmark_tool.output_dir}")
        print(f"  Results count: {len(benchmark_tool.results)}")
        print(f"  System monitor available: {benchmark_tool.system_monitor is not None}")
        
    except Exception as e:
        print(f"✗ Benchmark tool creation failed: {e}")
    
    print("\n--- Test 2: Create Benchmark Tool with Factory Function ---")
    try:
        benchmark_tool = create_benchmark_tool(output_dir="test_benchmark_results_factory")
        print(f"✓ Benchmark tool created via factory function successfully")
        print(f"  Output directory: {benchmark_tool.output_dir}")
        
    except Exception as e:
        print(f"✗ Benchmark tool factory creation failed: {e}")


def test_video_processing_benchmark():
    """Test video processing benchmark functionality."""
    print("\n" + "=" * 60)
    print("TESTING VIDEO PROCESSING BENCHMARK")
    print("=" * 60)
    
    print("\n--- Test 1: Create Test Video ---")
    try:
        # Create a synthetic test video
        video_path = "test_video.mp4"
        width, height = 640, 480
        fps = 30
        duration = 5  # seconds
        total_frames = fps * duration
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        
        # Generate test frames
        for i in range(total_frames):
            # Create frame with moving pattern
            frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            # Add a moving circle to simulate shrimp movement
            center_x = int(width/2 + (width/4) * np.sin(i * 0.1))
            center_y = int(height/2 + (height/4) * np.cos(i * 0.1))
            cv2.circle(frame, (center_x, center_y), 20, (255, 255, 255), -1)
            out.write(frame)
        
        out.release()
        print(f"✓ Test video created: {video_path} ({total_frames} frames)")
        
    except Exception as e:
        print(f"✗ Test video creation failed: {e}")
        return
    
    print("\n--- Test 2: Run Video Processing Benchmark ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_benchmark_results")
        result = benchmark_tool.benchmark_video_processing(video_path)
        
        print(f"✓ Video processing benchmark completed successfully")
        print(f"  Test Name: {result.test_name}")
        print(f"  Video Path: {result.video_path}")
        print(f"  Video Duration: {result.video_duration_seconds:.2f}s")
        print(f"  Total Frames: {result.total_frames}")
        print(f"  Processing Time: {result.video_processing_time:.2f}s")
        print(f"  Average Frame Time: {result.average_inference_time_ms:.2f}ms")
        print(f"  FPS: {result.fps:.1f}")
        print(f"  Frames Processed: {result.frames_processed}")
        print(f"  Success: {result.success}")
        print(f"  CPU Usage: {result.cpu_usage_percent:.1f}%")
        print(f"  Memory Usage: {result.memory_usage_mb:.1f} MB")
        print(f"  Peak Memory: {result.peak_memory_usage_mb:.1f} MB")
        
        # Clean up test video
        if os.path.exists(video_path):
            os.remove(video_path)
            print(f"✓ Test video cleaned up: {video_path}")
        
    except Exception as e:
        print(f"✗ Video processing benchmark failed: {e}")
        # Clean up test video on error
        if os.path.exists(video_path):
            os.remove(video_path)


def test_model_inference_benchmark():
    """Test model inference benchmark functionality."""
    print("\n" + "=" * 60)
    print("TESTING MODEL INFERENCE BENCHMARK")
    print("=" * 60)
    
    print("\n--- Test 1: Run Model Inference Benchmark ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_benchmark_results")
        result = benchmark_tool.benchmark_model_inference()
        
        print(f"✓ Model inference benchmark completed successfully")
        print(f"  Test Name: {result.test_name}")
        print(f"  Total Frames: {result.total_frames}")
        print(f"  Average Inference Time: {result.average_inference_time_ms:.2f}ms")
        print(f"  FPS: {result.fps:.1f}")
        print(f"  Frames Processed: {result.frames_processed}")
        print(f"  Success: {result.success}")
        print(f"  CPU Usage: {result.cpu_usage_percent:.1f}%")
        print(f"  Memory Usage: {result.memory_usage_mb:.1f} MB")
        print(f"  Peak Memory: {result.peak_memory_usage_mb:.1f} MB")
        if torch.cuda.is_available():
            print(f"  GPU Utilization: {result.gpu_utilization_percent:.1f}%")
            print(f"  GPU Memory: {result.gpu_memory_usage_mb:.1f} MB")
            print(f"  Peak GPU Memory: {result.peak_gpu_memory_usage_mb:.1f} MB")
        
    except Exception as e:
        print(f"✗ Model inference benchmark failed: {e}")


def test_full_pipeline_benchmark():
    """Test full pipeline benchmark functionality."""
    print("\n" + "=" * 60)
    print("TESTING FULL PIPELINE BENCHMARK")
    print("=" * 60)
    
    print("\n--- Test 1: Create Test Video for Pipeline ---")
    try:
        # Create a synthetic test video
        video_path = "test_pipeline_video.mp4"
        width, height = 640, 480
        fps = 30
        duration = 3  # seconds
        total_frames = fps * duration
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
        
        # Generate test frames
        for i in range(total_frames):
            frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            # Add patterns to simulate shrimp
            cv2.circle(frame, (width//2, height//2), 15, (200, 200, 200), -1)
            cv2.rectangle(frame, (width//3, height//3), (2*width//3, 2*height//3), (150, 150, 150), 2)
            out.write(frame)
        
        out.release()
        print(f"✓ Test pipeline video created: {video_path} ({total_frames} frames)")
        
    except Exception as e:
        print(f"✗ Test pipeline video creation failed: {e}")
        return
    
    print("\n--- Test 2: Run Full Pipeline Benchmark ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_benchmark_results")
        result = benchmark_tool.benchmark_full_pipeline(video_path)
        
        print(f"✓ Full pipeline benchmark completed successfully")
        print(f"  Test Name: {result.test_name}")
        print(f"  Video Path: {result.video_path}")
        print(f"  Total Frames: {result.total_frames}")
        print(f"  Frames Processed: {result.frames_processed}")
        print(f"  Total Processing Time: {result.total_processing_time:.2f}s")
        print(f"  Average Frame Time: {result.average_inference_time_ms:.2f}ms")
        print(f"  FPS: {result.fps:.1f}")
        print(f"  Success: {result.success}")
        print(f"  CPU Usage: {result.cpu_usage_percent:.1f}%")
        print(f"  Memory Usage: {result.memory_usage_mb:.1f} MB")
        print(f"  Peak Memory: {result.peak_memory_usage_mb:.1f} MB")
        if torch.cuda.is_available():
            print(f"  GPU Utilization: {result.gpu_utilization_percent:.1f}%")
            print(f"  GPU Memory: {result.gpu_memory_usage_mb:.1f} MB")
            print(f"  Peak GPU Memory: {result.peak_gpu_memory_usage_mb:.1f} MB")
        
        # Clean up test video
        if os.path.exists(video_path):
            os.remove(video_path)
            print(f"✓ Test pipeline video cleaned up: {video_path}")
        
    except Exception as e:
        print(f"✗ Full pipeline benchmark failed: {e}")
        # Clean up test video on error
        if os.path.exists(video_path):
            os.remove(video_path)


def test_comprehensive_benchmark():
    """Test comprehensive benchmarking with multiple videos."""
    print("\n" + "=" * 60)
    print("TESTING COMPREHENSIVE BENCHMARKING")
    print("=" * 60)
    
    print("\n--- Test 1: Create Multiple Test Videos ---")
    video_paths = []
    try:
        for i in range(2):
            video_path = f"test_video_{i+1}.mp4"
            width, height = 640, 480
            fps = 30
            duration = 2  # seconds
            total_frames = fps * duration
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(video_path, fourcc, fps, (width, height))
            
            # Generate test frames with different patterns
            for j in range(total_frames):
                frame = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
                # Add different patterns for each video
                if i == 0:
                    cv2.circle(frame, (width//2, height//2), 20, (255, 0, 0), -1)
                else:
                    cv2.rectangle(frame, (width//4, height//4), (3*width//4, 3*height//4), (0, 255, 0), 3)
                out.write(frame)
            
            out.release()
            video_paths.append(video_path)
            print(f"✓ Test video {i+1} created: {video_path}")
        
    except Exception as e:
        print(f"✗ Multiple test video creation failed: {e}")
        return
    
    print("\n--- Test 2: Run Comprehensive Benchmark ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_comprehensive_results")
        results = benchmark_tool.run_comprehensive_benchmark(video_paths)
        
        print(f"✓ Comprehensive benchmark completed successfully")
        print(f"  Total results: {len(results)}")
        print(f"  Successful results: {len([r for r in results if r.success])}")
        print(f"  Failed results: {len([r for r in results if not r.success])}")
        
        # Print summary of results
        for i, result in enumerate(results):
            print(f"  Result {i+1}: {result.test_name} - {'✓' if result.success else '✗'}")
            if result.success:
                if result.test_name == "video_processing":
                    print(f"    Processing Time: {result.video_processing_time:.2f}s, FPS: {result.fps:.1f}")
                elif result.test_name == "model_inference":
                    print(f"    Inference Time: {result.average_inference_time_ms:.2f}ms, FPS: {result.fps:.1f}")
                elif result.test_name == "full_pipeline":
                    print(f"    Total Time: {result.total_processing_time:.2f}s, FPS: {result.fps:.1f}")
        
        # Generate and print report
        report = benchmark_tool.generate_report()
        print(f"\n--- Benchmark Report ---")
        print(f"Total Benchmarks: {report['summary']['total_benchmarks']}")
        print(f"Successful: {report['summary']['successful_benchmarks']}")
        print(f"Failed: {report['summary']['failed_benchmarks']}")
        
        # Save results
        saved_file = benchmark_tool.save_results("comprehensive_benchmark_results.json")
        print(f"✓ Results saved to: {saved_file}")
        
    except Exception as e:
        print(f"✗ Comprehensive benchmark failed: {e}")
    
    finally:
        # Clean up test videos
        for video_path in video_paths:
            if os.path.exists(video_path):
                os.remove(video_path)
                print(f"✓ Test video cleaned up: {video_path}")


def test_result_logging():
    """Test benchmark result logging and file output."""
    print("\n" + "=" * 60)
    print("TESTING RESULT LOGGING AND OUTPUT")
    print("=" * 60)
    
    print("\n--- Test 1: Save Individual Results ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_logging_results")
        
        # Create some test results
        result1 = BenchmarkResult(
            timestamp="2026-03-17T12:00:00",
            test_name="video_processing",
            video_path="test1.mp4",
            video_processing_time=2.5,
            fps=30.0,
            success=True
        )
        result2 = BenchmarkResult(
            timestamp="2026-03-17T12:01:00",
            test_name="model_inference",
            average_inference_time_ms=20.5,
            fps=45.0,
            success=True
        )
        
        benchmark_tool.results = [result1, result2]
        saved_file = benchmark_tool.save_results("test_results.json")
        
        print(f"✓ Results saved successfully: {saved_file}")
        print(f"  File exists: {os.path.exists(saved_file)}")
        print(f"  File size: {os.path.getsize(saved_file)} bytes")
        
        # Verify file content
        with open(saved_file, 'r') as f:
            content = json.load(f)
        print(f"  Results count in file: {len(content)}")
        print(f"  First result test name: {content[0]['test_name']}")
        print(f"  Second result test name: {content[1]['test_name']}")
        
    except Exception as e:
        print(f"✗ Result logging test failed: {e}")
    
    print("\n--- Test 2: Generate Summary Report ---")
    try:
        benchmark_tool = ShrimpSystemBenchmark(output_dir="test_report_results")
        
        # Create test results for different categories
        results = [
            BenchmarkResult(timestamp="2026-03-17T12:00:00", test_name="video_processing", video_processing_time=2.5, fps=30.0, success=True),
            BenchmarkResult(timestamp="2026-03-17T12:00:01", test_name="video_processing", video_processing_time=2.8, fps=28.5, success=True),
            BenchmarkResult(timestamp="2026-03-17T12:00:02", test_name="model_inference", average_inference_time_ms=20.5, fps=45.0, success=True),
            BenchmarkResult(timestamp="2026-03-17T12:00:03", test_name="model_inference", average_inference_time_ms=22.0, fps=42.0, success=True),
            BenchmarkResult(timestamp="2026-03-17T12:00:04", test_name="full_pipeline", total_processing_time=3.2, fps=25.0, success=True),
            BenchmarkResult(timestamp="2026-03-17T12:00:05", test_name="full_pipeline", total_processing_time=3.5, fps=23.5, success=True),
        ]
        benchmark_tool.results = results
        
        report = benchmark_tool.generate_report()
        print(f"✓ Summary report generated successfully")
        print(f"  Total benchmarks: {report['summary']['total_benchmarks']}")
        print(f"  Successful: {report['summary']['successful_benchmarks']}")
        print(f"  Failed: {report['summary']['failed_benchmarks']}")
        
        # Print detailed report
        for test_type, test_data in report.items():
            if test_type != "summary":
                print(f"\n  {test_type.upper()}:")
                if "count" in test_data:
                    print(f"    Count: {test_data['count']}")
                if "processing_time" in test_data and test_data["processing_time"]:
                    pt = test_data["processing_time"]
                    print(f"    Processing Time - Mean: {pt['mean']:.2f}s, Min: {pt['min']:.2f}s, Max: {pt['max']:.2f}s")
                if "inference_time_ms" in test_data and test_data["inference_time_ms"]:
                    it = test_data["inference_time_ms"]
                    print(f"    Inference Time - Mean: {it['mean']:.2f}ms, Min: {it['min']:.2f}ms, Max: {it['max']:.2f}ms")
                if "fps" in test_data and test_data["fps"]:
                    fps = test_data["fps"]
                    print(f"    FPS - Mean: {fps['mean']:.1f}, Min: {fps['min']:.1f}, Max: {fps['max']:.1f}")
        
    except Exception as e:
        print(f"✗ Summary report generation failed: {e}")


def main():
    """Run all benchmark tests."""
    print("Starting Shrimp System Benchmark Tests...")
    print(f"Working directory: {os.getcwd()}")
    print(f"PyTorch available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Run tests
    test_system_monitor()
    test_benchmark_result()
    test_benchmark_creation()
    test_video_processing_benchmark()
    test_model_inference_benchmark()
    test_full_pipeline_benchmark()
    test_comprehensive_benchmark()
    test_result_logging()
    
    print("\n" + "=" * 80)
    print("ALL BENCHMARK TESTS COMPLETED")
    print("=" * 80)
    print("\nTo use the ShrimpSystemBenchmark in your application:")
    print("1. Import: from tools.benchmark import ShrimpSystemBenchmark, create_benchmark_tool")
    print("2. Create: benchmark = ShrimpSystemBenchmark(output_dir='results')")
    print("3. Run benchmarks:")
    print("   - video_result = benchmark.benchmark_video_processing('video.mp4')")
    print("   - inference_result = benchmark.benchmark_model_inference()")
    print("   - pipeline_result = benchmark.benchmark_full_pipeline('video.mp4')")
    print("4. Generate report: report = benchmark.generate_report()")
    print("5. Save results: benchmark.save_results('benchmark_results.json')")


if __name__ == "__main__":
    # Add OpenCV import for video processing
    try:
        import cv2
        print("OpenCV available for video processing")
    except ImportError:
        print("OpenCV not available - some video processing features may be limited")
        # Create a minimal cv2 mock for testing
        class MockCV2:
            @staticmethod
            def VideoWriter(*args, **kwargs):
                class MockWriter:
                    def write(self, frame): pass
                    def release(self): pass
                return MockWriter()
            @staticmethod
            def VideoCapture(*args, **kwargs):
                class MockCapture:
                    def isOpened(self): return True
                    def get(self, prop): return 30 if prop == 5 else 100  # CAP_PROP_FPS, CAP_PROP_FRAME_COUNT
                    def read(self): return False, None  # No frames
                    def release(self): pass
                return MockCapture()
            @staticmethod
            def circle(*args, **kwargs): pass
            @staticmethod
            def rectangle(*args, **kwargs): pass
            @staticmethod
            def resize(*args, **kwargs): return args[0]
            @staticmethod
            def cvtColor(*args, **kwargs): return args[0]
        sys.modules['cv2'] = MockCV2()
    
    # Add GPUtil import for GPU monitoring
    try:
        import GPUtil
        print("GPUtil available for GPU monitoring")
    except ImportError:
        print("GPUtil not available - GPU monitoring may be limited")
        # Create a minimal GPUtil mock for testing
        class MockGPU:
            def __init__(self):
                self.load = 0.5
                self.memoryUsed = 512.0
        class MockGPUtil:
            @staticmethod
            def getGPUs(): return [MockGPU()]
        sys.modules['GPUtil'] = MockGPUtil()
    
    # Add torch import for GPU detection
    try:
        import torch
        print(f"PyTorch available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    except ImportError:
        print("PyTorch not available - GPU features will be limited")
        # Create a minimal torch mock for testing
        class MockCuda:
            @staticmethod
            def is_available(): return False
            @staticmethod
            def device_count(): return 0
            @staticmethod
            def get_device_name(i): return "Mock GPU"
        class MockTorch:
            cuda = MockCuda()
        sys.modules['torch'] = MockTorch()
    
    main()
