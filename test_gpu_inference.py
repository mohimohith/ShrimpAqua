"""
Test script for GPU inference engine functionality.

This script tests the GPUInferenceEngine class and demonstrates its usage
for GPU-accelerated shrimp detection inference.
"""

import os
import sys
import time
import logging
import numpy as np
import torch
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from model.inference.gpu_inference_engine import GPUInferenceEngine, InferenceConfig, GPUDeviceInfo
from core.logging import get_logger

logger = get_logger(__name__)


def test_device_detection():
    """Test GPU device detection functionality."""
    print("=" * 60)
    print("TESTING DEVICE DETECTION")
    print("=" * 60)
    
    # Test 1: Default configuration
    print("\n--- Test 1: Default Configuration ---")
    try:
        engine = GPUInferenceEngine()
        device_info = engine.detect_device()
        
        print(f"✓ Device detection successful")
        print(f"  Device: {device_info.get('device_name', 'Unknown')}")
        print(f"  Available: {device_info.get('is_available', False)}")
        print(f"  FP16 Support: {device_info.get('supports_fp16', False)}")
        print(f"  Device Used: {engine.current_device}")
        
        # Test device status
        status = engine.get_device_status()
        print(f"  Memory Usage: {status.get('memory_usage_mb', 0):.1f} MB")
        
    except Exception as e:
        print(f"✗ Device detection failed: {e}")
    
    # Test 2: CPU-only configuration
    print("\n--- Test 2: CPU-Only Configuration ---")
    try:
        config = InferenceConfig(preferred_device="cpu")
        engine_cpu = GPUInferenceEngine(config)
        device_info_cpu = engine_cpu.detect_device()
        
        print(f"✓ CPU configuration successful")
        print(f"  Device: {device_info_cpu.get('device_name', 'Unknown')}")
        print(f"  Device Used: {engine_cpu.current_device}")
        
    except Exception as e:
        print(f"✗ CPU configuration failed: {e}")
    
    # Test 3: Custom configuration
    print("\n--- Test 3: Custom Configuration ---")
    try:
        config = InferenceConfig(
            preferred_device="auto",
            enable_fp16=True,
            batch_size=8,
            enable_cudnn_benchmark=True
        )
        engine_custom = GPUInferenceEngine(config)
        device_info_custom = engine_custom.detect_device()
        
        print(f"✓ Custom configuration successful")
        print(f"  Device: {device_info_custom.get('device_name', 'Unknown')}")
        print(f"  Batch Size: {config.batch_size}")
        print(f"  FP16 Enabled: {config.enable_fp16}")
        print(f"  CUDNN Benchmark: {config.enable_cudnn_benchmark}")
        
    except Exception as e:
        print(f"✗ Custom configuration failed: {e}")


def test_model_movement():
    """Test model movement to different devices."""
    print("\n" + "=" * 60)
    print("TESTING MODEL MOVEMENT")
    print("=" * 60)
    
    # Create a simple test model
    class SimpleTestModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.relu = torch.nn.ReLU()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
            self.fc = torch.nn.Linear(16, 1)
        
        def forward(self, x):
            x = self.conv(x)
            x = self.relu(x)
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x
    
    # Test 1: Move model to GPU (if available)
    print("\n--- Test 1: Model Movement to GPU ---")
    try:
        engine = GPUInferenceEngine()
        model = SimpleTestModel()
        
        print(f"Original model device: {next(model.parameters()).device}")
        
        # Move to device
        moved_model = engine.move_model_to_device(model)
        print(f"Moved model device: {next(moved_model.parameters()).device}")
        print(f"✓ Model successfully moved to {engine.current_device}")
        
        # Check FP16 if supported
        if engine.supports_fp16 and engine.config.enable_fp16:
            print(f"Model precision: {next(moved_model.parameters()).dtype}")
        
    except Exception as e:
        print(f"✗ Model movement to GPU failed: {e}")
    
    # Test 2: Move model to CPU
    print("\n--- Test 2: Model Movement to CPU ---")
    try:
        config = InferenceConfig(preferred_device="cpu")
        engine_cpu = GPUInferenceEngine(config)
        model = SimpleTestModel()
        
        moved_model = engine_cpu.move_model_to_device(model)
        print(f"✓ Model successfully moved to CPU: {engine_cpu.current_device}")
        print(f"Model device: {next(moved_model.parameters()).device}")
        
    except Exception as e:
        print(f"✗ Model movement to CPU failed: {e}")


def test_batch_inference():
    """Test batch inference functionality."""
    print("\n" + "=" * 60)
    print("TESTING BATCH INFERENCE")
    print("=" * 60)
    
    # Create test images
    def create_test_images(count: int, height: int = 640, width: int = 640) -> list:
        """Create synthetic test images."""
        images = []
        for i in range(count):
            # Create image with shrimp-like features (random patterns)
            img = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            # Add some structured patterns to simulate shrimp
            cv2.circle(img, (width//2, height//2), 50, (200, 200, 200), -1)
            cv2.rectangle(img, (width//4, height//4), (3*width//4, 3*height//4), (150, 150, 150), 2)
            images.append(img)
        return images
    
    # Test 1: GPU inference (if available)
    print("\n--- Test 1: GPU Batch Inference ---")
    try:
        engine = GPUInferenceEngine()
        if engine.is_gpu_available:
            # Create test model
            class SimpleDetectionModel(torch.nn.Module):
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
            
            model = SimpleDetectionModel()
            model = engine.move_model_to_device(model)
            model.eval()
            
            # Create test images
            test_images = create_test_images(8, 640, 640)
            print(f"Created {len(test_images)} test images")
            
            # Run inference
            with torch.no_grad():
                results = engine.run_inference(model, test_images, return_format="dict")
            
            print(f"✓ GPU inference completed successfully")
            print(f"  Batch size: {len(test_images)}")
            print(f"  Results count: {len(results)}")
            if results:
                print(f"  Inference time per image: {results[0].get('inference_time_ms', 0):.2f}ms")
                print(f"  Device used: {results[0].get('device_used', 'Unknown')}")
        else:
            print("⚠ GPU not available, skipping GPU inference test")
            
    except Exception as e:
        print(f"✗ GPU inference test failed: {e}")
    
    # Test 2: CPU inference
    print("\n--- Test 2: CPU Batch Inference ---")
    try:
        config = InferenceConfig(preferred_device="cpu", batch_size=4)
        engine_cpu = GPUInferenceEngine(config)
        
        # Create test model
        class SimpleDetectionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Sequential(
                    torch.nn.Conv2d(3, 8, 3, padding=1),
                    torch.nn.ReLU(),
                    torch.nn.AdaptiveAvgPool2d((4, 4))
                )
                self.head = torch.nn.Linear(8 * 4 * 4, 4)
            
            def forward(self, x):
                features = self.backbone(x)
                features = features.view(features.size(0), -1)
                outputs = self.head(features)
                return outputs
        
        model = SimpleDetectionModel()
        model = engine_cpu.move_model_to_device(model)
        model.eval()
        
        # Create test images
        test_images = create_test_images(4, 320, 320)
        print(f"Created {len(test_images)} test images")
        
        # Run inference
        with torch.no_grad():
            results = engine_cpu.run_inference(model, test_images, return_format="dict")
        
        print(f"✓ CPU inference completed successfully")
        print(f"  Batch size: {len(test_images)}")
        print(f"  Results count: {len(results)}")
        if results:
            print(f"  Inference time per image: {results[0].get('inference_time_ms', 0):.2f}ms")
            print(f"  Device used: {results[0].get('device_used', 'Unknown')}")
        
    except Exception as e:
        print(f"✗ CPU inference test failed: {e}")


def test_memory_management():
    """Test GPU memory management."""
    print("\n" + "=" * 60)
    print("TESTING MEMORY MANAGEMENT")
    print("=" * 60)
    
    print("\n--- Test 1: Memory Usage Monitoring ---")
    try:
        engine = GPUInferenceEngine()
        initial_memory = engine._get_memory_usage()
        print(f"Initial memory usage: {initial_memory:.1f} MB")
        
        # Create and move a large model to test memory usage
        if engine.is_gpu_available:
            large_model = torch.nn.Sequential(*[
                torch.nn.Conv2d(3, 64, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(64, 128, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.Conv2d(128, 256, 3, padding=1),
                torch.nn.ReLU(),
                torch.nn.AdaptiveAvgPool2d((16, 16))
            ])
            large_model = engine.move_model_to_device(large_model)
            
            after_model_memory = engine._get_memory_usage()
            print(f"Memory after loading large model: {after_model_memory:.1f} MB")
            print(f"Model memory usage: {after_model_memory - initial_memory:.1f} MB")
            
            # Cleanup
            del large_model
            engine.cleanup()
            final_memory = engine._get_memory_usage()
            print(f"Memory after cleanup: {final_memory:.1f} MB")
            
        else:
            print("⚠ GPU not available, skipping memory management test")
            
    except Exception as e:
        print(f"✗ Memory management test failed: {e}")


def test_configuration_validation():
    """Test configuration validation and edge cases."""
    print("\n" + "=" * 60)
    print("TESTING CONFIGURATION VALIDATION")
    print("=" * 60)
    
    # Test 1: Invalid configuration
    print("\n--- Test 1: Invalid Configuration ---")
    try:
        # This should work but may log warnings
        config = InferenceConfig(
            preferred_device="invalid_device",
            batch_size=-1,  # Invalid
            memory_fraction=2.0  # Invalid
        )
        engine = GPUInferenceEngine(config)
        print("✓ Invalid configuration handled gracefully")
        print(f"  Device used: {engine.current_device}")
        
    except Exception as e:
        print(f"⚠ Configuration validation error (expected): {e}")
    
    # Test 2: Memory limits
    print("\n--- Test 2: Memory Limits ---")
    try:
        if torch.cuda.is_available():
            config = InferenceConfig(
                max_memory_usage_gb=0.1,  # Very small limit
                memory_fraction=0.1
            )
            engine = GPUInferenceEngine(config)
            print("✓ Memory limit configuration applied")
        else:
            print("⚠ GPU not available, skipping memory limit test")
            
    except Exception as e:
        print(f"⚠ Memory limit test failed: {e}")


def test_benchmarking():
    """Test benchmarking functionality."""
    print("\n" + "=" * 60)
    print("TESTING BENCHMARKING")
    print("=" * 60)
    
    print("\n--- Test 1: GPU Benchmarking ---")
    try:
        engine = GPUInferenceEngine()
        if engine.is_gpu_available:
            # Create test model
            class BenchmarkModel(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.net = torch.nn.Sequential(*[
                        torch.nn.Conv2d(3, 32, 3, padding=1),
                        torch.nn.ReLU(),
                        torch.nn.Conv2d(32, 64, 3, padding=1),
                        torch.nn.ReLU(),
                        torch.nn.AdaptiveAvgPool2d((8, 8)),
                        torch.nn.Flatten(),
                        torch.nn.Linear(64 * 8 * 8, 10)
                    ])
                
                def forward(self, x):
                    return self.net(x)
            
            model = BenchmarkModel()
            test_images = [np.random.randint(0, 255, (416, 416, 3), dtype=np.uint8) for _ in range(20)]
            
            # Run benchmark
            from model.inference.gpu_inference_engine import benchmark_gpu_inference
            
            benchmark_config = InferenceConfig(batch_size=4)
            results = benchmark_gpu_inference(model, test_images, benchmark_config)
            
            if results.get("success", False):
                print("✓ GPU benchmarking completed successfully")
                print(f"  Total images: {results.get('total_images', 0)}")
                print(f"  Total time: {results.get('total_time_ms', 0):.2f} ms")
                print(f"  FPS: {results.get('fps', 0):.1f}")
                print(f"  Device: {results.get('device_used', 'Unknown')}")
            else:
                print(f"✗ Benchmark failed: {results.get('error', 'Unknown error')}")
        else:
            print("⚠ GPU not available, skipping GPU benchmarking")
            
    except Exception as e:
        print(f"✗ GPU benchmarking failed: {e}")


def main():
    """Run all GPU inference tests."""
    print("Starting GPU Inference Engine Tests...")
    print(f"Working directory: {os.getcwd()}")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    
    # Run tests
    test_device_detection()
    test_model_movement()
    test_batch_inference()
    test_memory_management()
    test_configuration_validation()
    test_benchmarking()
    
    print("\n" + "=" * 80)
    print("ALL GPU INFERENCE TESTS COMPLETED")
    print("=" * 80)
    print("\nTo use the GPUInferenceEngine in your application:")
    print("1. Import: from model.inference import GPUInferenceEngine, InferenceConfig")
    print("2. Configure: config = InferenceConfig(batch_size=4, enable_fp16=True)")
    print("3. Initialize: engine = GPUInferenceEngine(config)")
    print("4. Move model: model = engine.move_model_to_device(model)")
    print("5. Run inference: results = engine.run_inference(model, images)")
    print("6. Cleanup: engine.cleanup()")


if __name__ == "__main__":
    # Add OpenCV import for image processing
    try:
        import cv2
        print("OpenCV available for image processing")
    except ImportError:
        print("OpenCV not available - some image processing features may be limited")
        # Create a minimal cv2 mock for testing
        class MockCV2:
            @staticmethod
            def cvtColor(img, code):
                return img  # Return original image
        sys.modules['cv2'] = MockCV2()
    
    main()