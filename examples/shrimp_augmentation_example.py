"""
Example script demonstrating the ShrimpAugmentationPipeline usage.

This script shows how to use the ShrimpAugmentationPipeline for augmenting
shrimp larvae images with bounding boxes, including configuration options
and visualization capabilities.
"""

import numpy as np
import cv2
from pathlib import Path

from dataset.shrimp_augmentation import (
    ShrimpAugmentationPipeline,
    create_default_augmentation_pipeline,
    create_minimal_augmentation_pipeline,
    create_aggressive_augmentation_pipeline
)


def create_sample_image_with_bboxes():
    """Create a sample image with bounding boxes for demonstration."""
    # Create a sample image (simulating a shrimp tank background)
    image = np.random.randint(50, 100, (480, 640, 3), dtype=np.uint8)
    
    # Add some noise and patterns to simulate water
    noise = np.random.normal(0, 10, (480, 640, 3))
    image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    
    # Draw some "shrimp" (small white ellipses)
    shrimp_positions = [
        (100, 150, 20, 10),   # x, y, width, height
        (300, 200, 15, 8),
        (500, 300, 18, 12),
        (200, 400, 16, 9),
        (400, 100, 22, 11)
    ]
    
    for x, y, w, h in shrimp_positions:
        center = (x, y)
        axes = (w, h)
        cv2.ellipse(image, center, axes, 0, 0, 360, (255, 255, 255), -1)
    
    # Convert to RGB for albumentations
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Create bounding boxes in YOLO format (normalized)
    height, width = image.shape[:2]
    bboxes = []
    for x, y, w, h in shrimp_positions:
        # Convert to YOLO format: (x_center, y_center, width, height) - normalized
        x_center = (x + w/2) / width
        y_center = (y + h/2) / height
        bbox_width = w / width
        bbox_height = h / height
        bboxes.append((x_center, y_center, bbox_width, bbox_height))
    
    return image, bboxes


def demonstrate_basic_usage():
    """Demonstrate basic usage of ShrimpAugmentationPipeline."""
    print("=== Basic Usage Example ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)  # All shrimp class
    
    # Create augmentation pipeline with default settings
    pipeline = ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        brightness_limit=0.2,
        contrast_limit=0.2,
        enable_gaussian_blur=True,
        blur_limit=(1, 3),
        blur_probability=0.3,
        enable_noise=True,
        noise_limit=0.05,
        noise_probability=0.3,
        enable_rotation=True,
        rotation_limit=10.0,
        rotation_probability=0.5,
        enable_horizontal_flip=True,
        flip_probability=0.5,
        enable_perspective=True,
        perspective_scale=0.05,
        perspective_probability=0.3,
        image_size=(416, 416),  # Smaller size for faster processing
        normalize=False  # Disable for visualization
    )
    
    # Apply augmentation
    result = pipeline.augment(image, bboxes, class_labels)
    
    print(f"Original image shape: {image.shape}")
    print(f"Augmented image shape: {result['image'].shape}")
    print(f"Original bounding boxes: {len(bboxes)}")
    print(f"Augmented bounding boxes: {len(result['bounding_boxes'])}")
    print(f"Bounding boxes validated: {len(result['bounding_boxes']) == len(bboxes)}")
    
    return image, result


def demonstrate_configuration_options():
    """Demonstrate configuration options for enabling/disabling augmentations."""
    print("\n=== Configuration Options Example ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Create pipeline with specific augmentations disabled
    pipeline = ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        enable_gaussian_blur=False,  # Disable blur
        enable_noise=False,          # Disable noise
        enable_rotation=True,
        enable_horizontal_flip=False,  # Disable flip
        enable_perspective=False,     # Disable perspective
        image_size=(416, 416),
        normalize=False
    )
    
    # Get configuration summary
    summary = pipeline.get_augmentation_summary()
    print("Enabled augmentations:", summary['enabled_augmentations'])
    print("Disabled augmentations:", summary['disabled_augmentations'])
    print("Image size:", summary['image_size'])
    print("Normalization enabled:", summary['normalization']['enabled'])
    
    # Apply augmentation
    result = pipeline.augment(image, bboxes, class_labels)
    print(f"Applied augmentations to {len(result['bounding_boxes'])} bounding boxes")
    
    # Dynamically enable/disable augmentations
    print("\nDynamically enabling Gaussian blur...")
    pipeline.enable_augmentation('gaussian_blur')
    summary = pipeline.get_augmentation_summary()
    print("Now enabled:", summary['enabled_augmentations'])
    
    print("\nDynamically disabling rotation...")
    pipeline.disable_augmentation('rotation')
    summary = pipeline.get_augmentation_summary()
    print("Now enabled:", summary['enabled_augmentations'])


def demonstrate_factory_functions():
    """Demonstrate factory functions for different pipeline configurations."""
    print("\n=== Factory Functions Example ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Default pipeline (all augmentations enabled)
    print("Creating default pipeline...")
    default_pipeline = create_default_augmentation_pipeline(
        image_size=(416, 416),
        enable_all=True
    )
    default_result = default_pipeline.augment(image, bboxes, class_labels)
    print(f"Default pipeline: {len(default_result['bounding_boxes'])} bounding boxes")
    
    # Minimal pipeline (conservative augmentation)
    print("Creating minimal pipeline...")
    minimal_pipeline = create_minimal_augmentation_pipeline(image_size=(416, 416))
    minimal_result = minimal_pipeline.augment(image, bboxes, class_labels)
    print(f"Minimal pipeline: {len(minimal_result['bounding_boxes'])} bounding boxes")
    
    # Aggressive pipeline (maximum robustness)
    print("Creating aggressive pipeline...")
    aggressive_pipeline = create_aggressive_augmentation_pipeline(image_size=(416, 416))
    aggressive_result = aggressive_pipeline.augment(image, bboxes, class_labels)
    print(f"Aggressive pipeline: {len(aggressive_result['bounding_boxes'])} bounding boxes")


def demonstrate_bounding_box_validation():
    """Demonstrate bounding box validation and clipping."""
    print("\n=== Bounding Box Validation Example ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Create pipeline
    pipeline = ShrimpAugmentationPipeline(
        enable_rotation=True,
        rotation_limit=45.0,  # Large rotation to test clipping
        rotation_probability=1.0,  # Always apply
        image_size=(416, 416),
        normalize=False
    )
    
    # Apply augmentation multiple times to see validation in action
    for i in range(3):
        result = pipeline.augment(image, bboxes, class_labels)
        print(f"Augmentation {i+1}: {len(result['bounding_boxes'])} valid bounding boxes")
        
        # Check if all bounding boxes are within valid range
        all_valid = True
        for bbox in result['bounding_boxes']:
            x_center, y_center, width, height = bbox
            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
                all_valid = False
                break
        
        print(f"  All bounding boxes valid: {all_valid}")


def demonstrate_visualization():
    """Demonstrate visualization capabilities."""
    print("\n=== Visualization Example ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Create pipeline
    pipeline = ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        enable_rotation=True,
        enable_horizontal_flip=True,
        image_size=(416, 416),
        normalize=False
    )
    
    # Visualize augmentation
    viz_result = pipeline.visualize_augmentation(image)
    
    print("Visualization result keys:", list(viz_result.keys()))
    print(f"Original image shape: {viz_result['original_image'].shape}")
    print(f"Augmented image shape: {viz_result['augmented_image'].shape}")
    print(f"Bounding boxes before: {len(viz_result['bounding_boxes_before'])}")
    print(f"Bounding boxes after: {len(viz_result['bounding_boxes_after'])}")


def main():
    """Main function to run all examples."""
    print("Shrimp Augmentation Pipeline Examples")
    print("=" * 50)
    
    try:
        # Run all examples
        demonstrate_basic_usage()
        demonstrate_configuration_options()
        demonstrate_factory_functions()
        demonstrate_bounding_box_validation()
        demonstrate_visualization()
        
        print("\n" + "=" * 50)
        print("All examples completed successfully!")
        print("\nKey features demonstrated:")
        print("✓ Basic augmentation with bounding box handling")
        print("✓ Configuration options for enabling/disabling augmentations")
        print("✓ Factory functions for different pipeline types")
        print("✓ Bounding box validation and clipping")
        print("✓ Visualization capabilities")
        print("✓ Comprehensive logging and error handling")
        
    except Exception as e:
        print(f"Error during examples: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()