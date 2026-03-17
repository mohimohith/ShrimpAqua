#!/usr/bin/env python3
"""
Example script demonstrating the ShrimpAugmentationPipeline.

This script shows how to:
1. Create mock shrimp larvae images and bounding boxes
2. Initialize different augmentation pipeline configurations
3. Apply augmentations to images and bounding boxes
4. Validate bounding box integrity after augmentation
5. Visualize augmentation effects
6. Configure individual augmentation types
7. Use predefined pipeline configurations
8. Handle edge cases and error scenarios
"""

import os
import sys
import logging
import random
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Any

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dataset.augmentation import (
    ShrimpAugmentationPipeline,
    create_default_augmentation_pipeline,
    create_minimal_augmentation_pipeline,
    create_aggressive_augmentation_pipeline
)


def create_mock_shrimp_image(
    width: int = 640,
    height: int = 480,
    num_shrimp: int = 5
) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]], List[int]]:
    """
    Create a mock shrimp larvae image with bounding boxes.
    
    Args:
        width: Image width
        height: Image height
        num_shrimp: Number of shrimp to create
        
    Returns:
        Tuple of (image, bounding_boxes, class_labels)
    """
    # Create a mock hatchery background (light blue/green water)
    background = np.random.normal(100, 20, (height, width, 3)).astype(np.uint8)
    background[:, :, 0] = np.clip(background[:, :, 0] + 50, 0, 255)  # More blue
    background[:, :, 1] = np.clip(background[:, :, 1] + 30, 0, 255)  # More green
    
    # Add some noise and texture to simulate water
    noise = np.random.normal(0, 10, (height, width, 3)).astype(np.int16)
    background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    bounding_boxes = []
    class_labels = []
    
    for i in range(num_shrimp):
        # Create shrimp as small white/transparent ellipses
        shrimp_length = random.randint(10, 30)
        shrimp_width = random.randint(5, 15)
        
        # Random position
        center_x = random.randint(shrimp_width, width - shrimp_width)
        center_y = random.randint(shrimp_width, height - shrimp_width)
        
        # Draw shrimp
        color = (200, 220, 240)  # Light color for semi-transparent shrimp
        cv2.ellipse(background, (center_x, center_y), 
                   (shrimp_length//2, shrimp_width//2), 
                   random.randint(0, 360), 0, 360, color, -1)
        
        # Add some transparency effect
        overlay = background.copy()
        cv2.ellipse(overlay, (center_x, center_y), 
                   (shrimp_length//2, shrimp_width//2), 
                   random.randint(0, 360), 0, 360, (255, 255, 255), -1)
        alpha = 0.3
        background = cv2.addWeighted(overlay, alpha, background, 1 - alpha, 0)
        
        # Create bounding box in YOLO format (normalized)
        x_center = center_x / width
        y_center = center_y / height
        bbox_width = shrimp_length / width
        bbox_height = shrimp_width / height
        
        bounding_boxes.append((x_center, y_center, bbox_width, bbox_height))
        class_labels.append(0)  # shrimp_larvae class
    
    return background, bounding_boxes, class_labels


def demonstrate_basic_augmentation():
    """Demonstrate basic augmentation functionality."""
    print("\n=== Basic Augmentation ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    # Initialize augmentation pipeline
    augmentation_pipeline = ShrimpAugmentationPipeline(
        enable_brightness_contrast=True,
        brightness_limit=0.2,
        contrast_limit=0.2,
        
        enable_gaussian_blur=True,
        blur_limit=(1, 3),
        blur_probability=0.5,
        
        enable_noise=True,
        noise_limit=0.05,
        noise_probability=0.5,
        
        enable_rotation=True,
        rotation_limit=10.0,
        rotation_probability=0.5,
        
        enable_horizontal_flip=True,
        flip_probability=0.5,
        
        enable_perspective=True,
        perspective_scale=0.05,
        perspective_probability=0.3,
        
        image_size=(640, 640),
        normalize=True
    )
    
    print(f"✓ Augmentation pipeline initialized")
    print(f"  Image size: {augmentation_pipeline.image_size}")
    print(f"  Normalization: {augmentation_pipeline.normalize}")
    
    # Apply augmentation
    result = augmentation_pipeline.augment(image, bounding_boxes, class_labels)
    
    print(f"✓ Augmentation applied:")
    print(f"  Original bounding boxes: {len(bounding_boxes)}")
    print(f"  Augmented bounding boxes: {len(result['bounding_boxes'])}")
    print(f"  Image shape: {result['image'].shape}")
    
    # Validate bounding boxes
    for i, (orig_bbox, aug_bbox) in enumerate(zip(bounding_boxes, result['bounding_boxes'])):
        x_c, y_c, w, h = aug_bbox
        if not (0 <= x_c <= 1 and 0 <= y_c <= 1 and 0 < w <= 1 and 0 < h <= 1):
            print(f"  ⚠ Invalid bounding box {i}: {aug_bbox}")
        else:
            print(f"  ✓ Bounding box {i} valid: {aug_bbox}")
    
    return result


def demonstrate_predefined_pipelines():
    """Demonstrate predefined pipeline configurations."""
    print("\n=== Predefined Pipeline Configurations ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    configurations = [
        ("Default", create_default_augmentation_pipeline()),
        ("Minimal", create_minimal_augmentation_pipeline()),
        ("Aggressive", create_aggressive_augmentation_pipeline())
    ]
    
    results = {}
    
    for name, pipeline in configurations:
        print(f"\n{name} Pipeline:")
        summary = pipeline.get_augmentation_summary()
        
        print(f"  Enabled augmentations: {summary['enabled_augmentations']}")
        print(f"  Disabled augmentations: {summary['disabled_augmentations']}")
        print(f"  Image size: {summary['image_size']}")
        print(f"  Normalization: {summary['normalization']['enabled']}")
        
        # Apply augmentation
        result = pipeline.augment(image, bounding_boxes, class_labels)
        results[name] = result
        
        print(f"  ✓ Applied: {len(bounding_boxes)} -> {len(result['bounding_boxes'])} bounding boxes")
    
    return results


def demonstrate_configuration_control():
    """Demonstrate dynamic configuration control."""
    print("\n=== Configuration Control ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    # Start with default pipeline
    pipeline = create_default_augmentation_pipeline()
    
    print("Initial configuration:")
    summary = pipeline.get_augmentation_summary()
    print(f"  Enabled: {summary['enabled_augmentations']}")
    
    # Disable some augmentations
    pipeline.disable_augmentation('gaussian_blur')
    pipeline.disable_augmentation('noise')
    
    print("\nAfter disabling blur and noise:")
    summary = pipeline.get_augmentation_summary()
    print(f"  Enabled: {summary['enabled_augmentations']}")
    print(f"  Disabled: {summary['disabled_augmentations']}")
    
    # Enable perspective
    pipeline.enable_augmentation('perspective')
    
    print("\nAfter enabling perspective:")
    summary = pipeline.get_augmentation_summary()
    print(f"  Enabled: {summary['enabled_augmentations']}")
    
    # Change probabilities
    pipeline.set_probability('rotation', 0.8)
    pipeline.set_probability('horizontal_flip', 0.2)
    
    print("\nAfter changing probabilities:")
    print(f"  Rotation probability: {pipeline.config['rotation']['probability']}")
    print(f"  Flip probability: {pipeline.config['horizontal_flip']['probability']}")
    
    # Apply augmentation
    result = pipeline.augment(image, bounding_boxes, class_labels)
    print(f"\n✓ Applied augmentation: {len(bounding_boxes)} -> {len(result['bounding_boxes'])} bounding boxes")
    
    return pipeline


def demonstrate_edge_cases():
    """Demonstrate handling of edge cases."""
    print("\n=== Edge Cases ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    pipeline = create_default_augmentation_pipeline()
    
    # Test with no bounding boxes
    print("Testing with no bounding boxes:")
    result_no_boxes = pipeline.augment(image, [], [])
    print(f"  ✓ Handled: {len(result_no_boxes['bounding_boxes'])} bounding boxes")
    
    # Test with single bounding box
    print("\nTesting with single bounding box:")
    single_box = [bounding_boxes[0]]
    single_label = [class_labels[0]]
    result_single = pipeline.augment(image, single_box, single_label)
    print(f"  ✓ Handled: {len(single_box)} -> {len(result_single['bounding_boxes'])} bounding boxes")
    
    # Test with path input
    print("\nTesting with image path input:")
    temp_path = Path("temp_test_image.jpg")
    cv2.imwrite(str(temp_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    
    try:
        result_path = pipeline.augment(temp_path, bounding_boxes, class_labels)
        print(f"  ✓ Loaded from path: {len(result_path['bounding_boxes'])} bounding boxes")
    finally:
        if temp_path.exists():
            temp_path.unlink()
    
    # Test with invalid path
    print("\nTesting with invalid path:")
    try:
        result_invalid = pipeline.augment("nonexistent.jpg", bounding_boxes, class_labels)
        print("  ✗ Should have failed")
    except ValueError as e:
        print(f"  ✓ Correctly handled invalid path: {e}")
    
    return True


def demonstrate_augmentation_effects():
    """Demonstrate specific augmentation effects."""
    print("\n=== Augmentation Effects ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    # Test individual augmentations
    augmentations = [
        ("Brightness/Contrast", {
            'enable_brightness_contrast': True,
            'enable_gaussian_blur': False,
            'enable_noise': False,
            'enable_rotation': False,
            'enable_horizontal_flip': False,
            'enable_perspective': False
        }),
        ("Gaussian Blur", {
            'enable_brightness_contrast': False,
            'enable_gaussian_blur': True,
            'enable_noise': False,
            'enable_rotation': False,
            'enable_horizontal_flip': False,
            'enable_perspective': False
        }),
        ("Rotation", {
            'enable_brightness_contrast': False,
            'enable_gaussian_blur': False,
            'enable_noise': False,
            'enable_rotation': True,
            'enable_horizontal_flip': False,
            'enable_perspective': False
        }),
        ("Horizontal Flip", {
            'enable_brightness_contrast': False,
            'enable_gaussian_blur': False,
            'enable_noise': False,
            'enable_rotation': False,
            'enable_horizontal_flip': True,
            'enable_perspective': False
        })
    ]
    
    for name, config in augmentations:
        print(f"\n{name} Augmentation:")
        
        # Create pipeline with specific configuration
        pipeline = ShrimpAugmentationPipeline(**config, image_size=(640, 640))
        
        # Apply augmentation
        result = pipeline.augment(image, bounding_boxes, class_labels)
        
        print(f"  ✓ Applied: {len(bounding_boxes)} -> {len(result['bounding_boxes'])} bounding boxes")
        
        # Check if augmentation was applied (some may be probabilistic)
        if len(result['bounding_boxes']) > 0:
            print(f"  ✓ Bounding boxes preserved")
        else:
            print(f"  ⚠ All bounding boxes lost (may be due to probability)")


def demonstrate_visualization():
    """Demonstrate augmentation visualization."""
    print("\n=== Augmentation Visualization ===")
    
    # Create mock image
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    pipeline = create_default_augmentation_pipeline()
    
    # Visualize augmentation
    visualization = pipeline.visualize_augmentation(image)
    
    print("✓ Augmentation visualization created:")
    print(f"  Original image shape: {visualization['original_image'].shape}")
    print(f"  Augmented image shape: {visualization['augmented_image'].shape}")
    print(f"  Bounding boxes before: {len(visualization['bounding_boxes_before'])}")
    print(f"  Bounding boxes after: {len(visualization['bounding_boxes_after'])}")
    
    # Save visualization images for inspection
    try:
        # Convert tensors back to numpy for saving
        import torch
        
        if isinstance(visualization['augmented_image'], torch.Tensor):
            # Convert from tensor to numpy
            aug_image = visualization['augmented_image'].permute(1, 2, 0).cpu().numpy()
            # Denormalize if normalized
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            aug_image = (aug_image * std + mean) * 255
            aug_image = np.clip(aug_image, 0, 255).astype(np.uint8)
        else:
            aug_image = visualization['augmented_image']
        
        # Save images
        cv2.imwrite("original_shrimp_image.jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        cv2.imwrite("augmented_shrimp_image.jpg", cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
        
        print("  ✓ Images saved for inspection:")
        print("    original_shrimp_image.jpg")
        print("    augmented_shrimp_image.jpg")
        
    except Exception as e:
        print(f"  ⚠ Could not save visualization images: {e}")
    
    return visualization


def demonstrate_hatchery_simulation():
    """Demonstrate hatchery environment simulation."""
    print("\n=== Hatchery Environment Simulation ===")
    
    # Create pipeline that simulates hatchery conditions
    hatchery_pipeline = ShrimpAugmentationPipeline(
        # Lighting variations common in hatcheries
        enable_brightness_contrast=True,
        brightness_limit=0.3,  # Stronger lighting variations
        contrast_limit=0.2,
        
        # Water movement and bubbles
        enable_gaussian_blur=True,
        blur_limit=(1, 5),  # More blur for water movement
        blur_probability=0.6,
        
        # Sensor noise and water particles
        enable_noise=True,
        noise_limit=0.08,  # More noise
        noise_probability=0.7,
        
        # Camera movement
        enable_rotation=True,
        rotation_limit=5.0,  # Small rotations
        rotation_probability=0.4,
        
        # Reflections and shadows
        enable_horizontal_flip=True,
        flip_probability=0.3,
        
        # Water surface distortion
        enable_perspective=True,
        perspective_scale=0.08,  # More perspective distortion
        perspective_probability=0.5,
        
        image_size=(640, 640),
        normalize=True
    )
    
    print("✓ Hatchery simulation pipeline created")
    summary = hatchery_pipeline.get_augmentation_summary()
    print(f"  Enabled augmentations: {summary['enabled_augmentations']}")
    
    # Create multiple augmented versions
    image, bounding_boxes, class_labels = create_mock_shrimp_image()
    
    augmented_images = []
    for i in range(5):
        result = hatchery_pipeline.augment(image, bounding_boxes, class_labels)
        augmented_images.append(result['image'])
        print(f"  ✓ Generated variation {i+1}: {len(result['bounding_boxes'])} bounding boxes")
    
    print(f"\n✓ Generated {len(augmented_images)} hatchery-simulated variations")
    
    return augmented_images


def main():
    """Main demonstration function."""
    print("Shrimp Augmentation Pipeline - Complete Examples")
    print("=" * 60)
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    demonstrations = [
        ("Basic Augmentation", demonstrate_basic_augmentation),
        ("Predefined Pipelines", demonstrate_predefined_pipelines),
        ("Configuration Control", demonstrate_configuration_control),
        ("Edge Cases", demonstrate_edge_cases),
        ("Augmentation Effects", demonstrate_augmentation_effects),
        ("Visualization", demonstrate_visualization),
        ("Hatchery Simulation", demonstrate_hatchery_simulation)
    ]
    
    results = []
    
    for name, demo_func in demonstrations:
        try:
            print(f"\n{'='*20} {name} {'='*20}")
            result = demo_func()
            results.append((name, True, result))
        except Exception as e:
            print(f"✗ {name} failed with exception: {e}")
            results.append((name, False, None))
    
    # Summary
    print("\n" + "="*60)
    print("DEMONSTRATION SUMMARY")
    print("="*60)
    
    successful = sum(1 for _, success, _ in results if success)
    total = len(results)
    
    for name, success, _ in results:
        status = "✓" if success else "✗"
        print(f"{status} {name}")
    
    print(f"\nResults: {successful}/{total} demonstrations successful")
    
    if successful == total:
        print("🎉 All demonstrations completed successfully!")
        print("\nThe ShrimpAugmentationPipeline provides:")
        print("✓ Albumentations-based augmentation with YOLO format support")
        print("✓ Comprehensive bounding box validation and clipping")
        print("✓ Realistic hatchery environment simulation")
        print("✓ Flexible configuration with individual augmentation control")
        print("✓ Multiple predefined pipeline configurations")
        print("✓ Robust error handling and edge case management")
        print("✓ Integration with PyTorch training pipelines")
    else:
        print("⚠ Some demonstrations failed. Please check the errors above.")
    
    print("\n" + "="*60)
    print("AUGMENTATION PIPELINE FEATURES")
    print("="*60)
    print("Required Augmentations:")
    print("  ✓ Brightness/contrast adjustment")
    print("  ✓ Gaussian blur")
    print("  ✓ Image noise")
    print("  ✓ Rotation (-10° to +10°)")
    print("  ✓ Horizontal flip")
    print("  ✓ Slight perspective distortion")
    print("\nAdditional Features:")
    print("  ✓ Bounding box validation and clipping")
    print("  ✓ YOLO format support")
    print("  ✓ Hatchery environment simulation")
    print("  ✓ Configurable probabilities")
    print("  ✓ PyTorch integration")
    print("  ✓ Error handling and logging")


if __name__ == "__main__":
    main()