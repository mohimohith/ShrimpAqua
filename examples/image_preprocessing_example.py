#!/usr/bin/env python3
"""
Example script demonstrating the ImagePreprocessor for shrimp larvae detection.

This script shows how to:
1. Preprocess single images with CLAHE enhancement
2. Process batches of images efficiently
3. Handle different image sizes and aspect ratios
4. Integrate with PyTorch models
5. Monitor performance and timing
"""

import os
import sys
import time
import numpy as np
import cv2
import torch
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from preprocessing.image_preprocessor import (
    ImagePreprocessor, 
    preprocess_shrimp_image, 
    preprocess_shrimp_batch,
    ShrimpImageProcessor
)


def create_sample_shrimp_image(
    width: int = 640, 
    height: int = 480, 
    num_shrimp: int = 5
) -> np.ndarray:
    """
    Create a synthetic shrimp-like image for testing.
    
    Args:
        width: Image width
        height: Image height
        num_shrimp: Number of shrimp to draw
        
    Returns:
        Synthetic image with shrimp-like objects
    """
    # Create a dark background to simulate water
    image = np.random.randint(20, 60, (height, width, 3), dtype=np.uint8)
    
    # Add some noise to simulate water particles
    noise = np.random.randint(0, 20, (height, width, 3), dtype=np.uint8)
    image = cv2.add(image, noise)
    
    # Draw shrimp-like objects (small, semi-transparent ellipses)
    for _ in range(num_shrimp):
        # Random position
        center_x = np.random.randint(50, width - 50)
        center_y = np.random.randint(50, height - 50)
        
        # Small size to simulate shrimp PL
        axes_x = np.random.randint(10, 25)
        axes_y = np.random.randint(3, 8)
        
        # Random angle
        angle = np.random.randint(0, 180)
        
        # Semi-transparent white/gray color
        color = (np.random.randint(150, 255), np.random.randint(150, 255), np.random.randint(150, 255))
        
        # Draw ellipse
        cv2.ellipse(image, (center_x, center_y), (axes_x, axes_y), angle, 0, 360, color, -1)
    
    # Add some vignette effect to simulate camera
    rows, cols = image.shape[:2]
    X_resultant_kernel = cv2.getGaussianKernel(cols, cols/2)
    Y_resultant_kernel = cv2.getGaussianKernel(rows, rows/2)
    kernel = Y_resultant_kernel * X_resultant_kernel.T
    mask = 255 * kernel / np.linalg.norm(kernel)
    image_vignette = np.copy(image)
    
    for i in range(3):
        image_vignette[:,:,i] = image_vignette[:,:,i] * mask
    
    return image_vignette


def demonstrate_single_image_preprocessing():
    """Demonstrate single image preprocessing."""
    print("\n=== Single Image Preprocessing ===")
    
    # Create sample image
    sample_image = create_sample_shrimp_image(800, 600, num_shrimp=8)
    
    # Test different configurations
    configs = [
        {"target_size": 640, "enable_clahe": False, "name": "640x640, no CLAHE"},
        {"target_size": 640, "enable_clahe": True, "name": "640x640, with CLAHE"},
        {"target_size": 1280, "enable_clahe": True, "name": "1280x1280, with CLAHE"},
    ]
    
    for config in configs:
        print(f"\nTesting: {config['name']}")
        
        # Create preprocessor
        preprocessor = ImagePreprocessor(
            target_image_size=config['target_size'],
            enable_clahe=config['enable_clahe'],
            device='cpu'
        )
        
        # Preprocess image
        start_time = time.time()
        tensor, original_size = preprocessor.preprocess_single(
            sample_image, return_original_size=True
        )
        processing_time = time.time() - start_time
        
        print(f"  Original size: {original_size}")
        print(f"  Processed size: {tensor.shape}")
        print(f"  Processing time: {processing_time*1000:.2f}ms")
        print(f"  Tensor range: [{tensor.min():.3f}, {tensor.max():.3f}]")
        print(f"  Data type: {tensor.dtype}")


def demonstrate_batch_preprocessing():
    """Demonstrate batch image preprocessing."""
    print("\n=== Batch Image Preprocessing ===")
    
    # Create batch of images with different sizes
    image_sizes = [(640, 480), (800, 600), (1280, 720), (1920, 1080)]
    images = []
    
    for width, height in image_sizes:
        image = create_sample_shrimp_image(width, height, num_shrimp=5)
        images.append(image)
        print(f"Created image: {width}x{height}")
    
    # Test batch processing
    preprocessor = ImagePreprocessor(
        target_image_size=1280,
        enable_clahe=True,
        device='cpu'
    )
    
    start_time = time.time()
    batch_tensor = preprocessor.preprocess_batch(images)
    processing_time = time.time() - start_time
    
    print(f"\nBatch processing results:")
    print(f"  Batch shape: {batch_tensor.shape}")
    print(f"  Processing time: {processing_time*1000:.2f}ms")
    print(f"  Avg time per image: {(processing_time/len(images))*1000:.2f}ms")
    print(f"  Tensor range: [{batch_tensor.min():.3f}, {batch_tensor.max():.3f}]")


def demonstrate_aspect_ratio_preservation():
    """Demonstrate aspect ratio preservation during resizing."""
    print("\n=== Aspect Ratio Preservation ===")
    
    # Create images with different aspect ratios
    test_images = [
        create_sample_shrimp_image(1000, 500, num_shrimp=3),  # Wide
        create_sample_shrimp_image(500, 1000, num_shrimp=3),  # Tall
        create_sample_shrimp_image(800, 800, num_shrimp=5),   # Square
    ]
    
    preprocessor = ImagePreprocessor(target_image_size=640, enable_clahe=True)
    
    for i, image in enumerate(test_images):
        original_h, original_w = image.shape[:2]
        print(f"\nImage {i+1}: Original {original_w}x{original_h}")
        
        tensor = preprocessor.preprocess_single(image)
        processed_h, processed_w = tensor.shape[1], tensor.shape[2]
        
        print(f"  Processed: {processed_w}x{processed_h}")
        print(f"  Aspect ratio preserved: {abs((original_w/original_h) - (processed_w/processed_h)) < 0.1}")


def demonstrate_clahe_effect():
    """Demonstrate the effect of CLAHE enhancement."""
    print("\n=== CLAHE Enhancement Effect ===")
    
    # Create a low-contrast image
    low_contrast_image = create_sample_shrimp_image(800, 600, num_shrimp=10)
    
    # Add extra blur to reduce contrast
    low_contrast_image = cv2.GaussianBlur(low_contrast_image, (5, 5), 0)
    
    # Process with and without CLAHE
    preprocessor_no_clahe = ImagePreprocessor(enable_clahe=False, target_size=640)
    preprocessor_with_clahe = ImagePreprocessor(enable_clahe=True, target_size=640)
    
    tensor_no_clahe = preprocessor_no_clahe.preprocess_single(low_contrast_image)
    tensor_with_clahe = preprocessor_with_clahe.preprocess_single(low_contrast_image)
    
    # Calculate contrast metrics
    def calculate_contrast(tensor):
        # Convert to grayscale for contrast calculation
        gray = torch.mean(tensor, dim=0)  # Average across channels
        return torch.std(gray).item()
    
    contrast_no_clahe = calculate_contrast(tensor_no_clahe)
    contrast_with_clahe = calculate_contrast(tensor_with_clahe)
    
    print(f"  Contrast without CLAHE: {contrast_no_clahe:.4f}")
    print(f"  Contrast with CLAHE: {contrast_with_clahe:.4f}")
    print(f"  Contrast improvement: {((contrast_with_clahe/contrast_no_clahe - 1) * 100):.1f}%")


def demonstrate_performance_timing():
    """Demonstrate performance timing and optimization."""
    print("\n=== Performance Timing ===")
    
    # Test different image sizes
    test_sizes = [
        (640, 480),
        (1280, 720),
        (1920, 1080),
        (2560, 1440),
    ]
    
    preprocessor = ImagePreprocessor(target_image_size=1280, enable_clahe=True)
    
    for width, height in test_sizes:
        print(f"\nTesting {width}x{height} images:")
        
        # Create test images
        test_images = [create_sample_shrimp_image(width, height, num_shrimp=5) for _ in range(10)]
        
        # Single image timing
        start_time = time.time()
        for image in test_images[:5]:  # Test 5 images
            preprocessor.preprocess_single(image)
        single_time = (time.time() - start_time) / 5
        
        # Batch timing
        start_time = time.time()
        preprocessor.preprocess_batch(test_images)
        batch_time = time.time() - start_time
        
        print(f"  Single image avg: {single_time*1000:.2f}ms")
        print(f"  Batch avg: {batch_time/10*1000:.2f}ms")
        print(f"  Batch speedup: {single_time/(batch_time/10):.1f}x")


def demonstrate_pytorch_integration():
    """Demonstrate integration with PyTorch models."""
    print("\n=== PyTorch Integration ===")
    
    # Create sample images
    images = [create_sample_shrimp_image(800, 600, num_shrimp=5) for _ in range(4)]
    
    # Preprocess for model input
    preprocessor = ImagePreprocessor(
        target_image_size=640,
        enable_clahe=True,
        device='cpu'  # Use 'cuda' if GPU available
    )
    
    batch_tensor = preprocessor.preprocess_batch(images)
    
    print(f"Preprocessed batch shape: {batch_tensor.shape}")
    print(f"Data type: {batch_tensor.dtype}")
    print(f"Device: {batch_tensor.device}")
    
    # Simulate model inference
    print("\nSimulating model inference...")
    
    # Create a simple dummy model for demonstration
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 16, 3, padding=1)
            self.relu = torch.nn.ReLU()
            self.pool = torch.nn.AdaptiveAvgPool2d((1, 1))
        
        def forward(self, x):
            x = self.conv(x)
            x = self.relu(x)
            x = self.pool(x)
            return x.view(x.size(0), -1)
    
    model = DummyModel()
    model.eval()
    
    with torch.no_grad():
        start_time = time.time()
        outputs = model(batch_tensor)
        inference_time = time.time() - start_time
    
    print(f"Model output shape: {outputs.shape}")
    print(f"Inference time: {inference_time*1000:.2f}ms")
    print(f"Output range: [{outputs.min():.3f}, {outputs.max():.3f}]")


def demonstrate_error_handling():
    """Demonstrate error handling and edge cases."""
    print("\n=== Error Handling ===")
    
    preprocessor = ImagePreprocessor()
    
    # Test invalid inputs
    test_cases = [
        (None, "None image"),
        (np.array([]), "Empty array"),
        (np.random.randint(0, 255, (100, 100), dtype=np.uint8), "2D array (missing channel)"),
        (np.random.randint(0, 255, (100, 100, 4), dtype=np.uint8), "4-channel image"),
    ]
    
    for test_input, description in test_cases:
        try:
            tensor = preprocessor.preprocess_single(test_input)
            print(f"  ✗ {description}: Should have failed but didn't")
        except ValueError as e:
            print(f"  ✓ {description}: Correctly handled - {str(e)[:50]}...")
        except Exception as e:
            print(f"  ? {description}: Unexpected error - {type(e).__name__}")
    
    # Test empty batch
    try:
        batch_tensor = preprocessor.preprocess_batch([])
        print("  ✗ Empty batch: Should have failed but didn't")
    except ValueError as e:
        print(f"  ✓ Empty batch: Correctly handled - {str(e)}")


def save_processed_images(images, output_dir):
    """Save processed images for visualization."""
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True)
    
    preprocessor = ImagePreprocessor(target_image_size=640, enable_clahe=True)
    
    for i, image in enumerate(images):
        # Process image
        tensor = preprocessor.preprocess_single(image)
        
        # Convert back to numpy for saving
        processed_image = tensor.permute(1, 2, 0).cpu().numpy()
        processed_image = (processed_image * 255).astype(np.uint8)
        
        # Save original and processed
        cv2.imwrite(str(output_dir / f"original_{i:03d}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(output_dir / f"processed_{i:03d}.jpg"), cv2.cvtColor(processed_image, cv2.COLOR_RGB2BGR))
    
    print(f"\nSaved processed images to {output_dir}")


def main():
    """Main demonstration function."""
    print("Shrimp Counting System - Image Preprocessor Examples")
    print("=" * 60)
    
    # Set up logging
    import logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    demonstrate_single_image_preprocessing()
    demonstrate_batch_preprocessing()
    demonstrate_aspect_ratio_preservation()
    demonstrate_clahe_effect()
    demonstrate_performance_timing()
    demonstrate_pytorch_integration()
    demonstrate_error_handling()
    
    # Create and save some example images
    print("\n=== Creating Example Images ===")
    sample_images = [
        create_sample_shrimp_image(800, 600, num_shrimp=8),
        create_sample_shrimp_image(1280, 720, num_shrimp=12),
        create_sample_shrimp_image(1920, 1080, num_shrimp=15),
    ]
    
    save_processed_images(sample_images, "preprocessed_examples")
    
    print("\n=== Summary ===")
    print("✓ Single image preprocessing with CLAHE enhancement")
    print("✓ Batch processing for efficiency")
    print("✓ Aspect ratio preservation during resizing")
    print("✓ Performance optimization and timing")
    print("✓ PyTorch integration for model inference")
    print("✓ Comprehensive error handling")
    print("✓ Configuration flexibility")
    print()
    print("The ImagePreprocessor is optimized for shrimp larvae detection")
    print("and ready for production use in the shrimp counting system!")


if __name__ == "__main__":
    main()