"""
Example usage of the Synthetic Dataset Generator for Shrimp Detection.

This script demonstrates how to use the SyntheticDatasetGenerator to create
synthetic training images for shrimp detection models.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

# Add the project root to the path so we can import modules
sys.path.append(str(Path(__file__).parent.parent))

from tools.synthetic_dataset_generator import SyntheticDatasetGenerator, generate_synthetic_dataset
from core.config import config


def create_sample_assets():
    """Create sample shrimp cutouts and background images for demonstration."""
    assets_dir = Path("./sample_assets")
    cutouts_dir = assets_dir / "shrimp_cutouts"
    backgrounds_dir = assets_dir / "backgrounds"
    
    cutouts_dir.mkdir(parents=True, exist_ok=True)
    backgrounds_dir.mkdir(parents=True, exist_ok=True)
    
    # Create sample shrimp cutout (transparent PNG)
    shrimp_size = (100, 30)  # Width x Height
    shrimp_image = np.zeros((shrimp_size[1], shrimp_size[0], 4), dtype=np.uint8)
    
    # Draw a simple shrimp shape (ellipse with tail)
    center = (shrimp_size[0] // 2, shrimp_size[1] // 2)
    axes = (shrimp_size[0] // 3, shrimp_size[1] // 2)
    cv2.ellipse(shrimp_image, center, axes, 0, 0, 360, (255, 100, 50, 255), -1)  # Body
    
    # Add tail
    tail_points = np.array([
        [shrimp_size[0] - 10, shrimp_size[1] // 2],
        [shrimp_size[0], shrimp_size[1] // 4],
        [shrimp_size[0], 3 * shrimp_size[1] // 4]
    ])
    cv2.fillPoly(shrimp_image, [tail_points], (255, 100, 50, 255))
    
    # Save shrimp cutout
    shrimp_path = cutouts_dir / "shrimp_cutout.png"
    cv2.imwrite(str(shrimp_path), shrimp_image)
    print(f"Created sample shrimp cutout: {shrimp_path}")
    
    # Create sample background images (tray-like)
    bg_size = (1280, 720)
    for i in range(3):
        # Create different background textures
        background = np.random.randint(100, 200, bg_size + (3,), dtype=np.uint8)
        
        # Add some noise/texture to simulate tray surface
        noise = np.random.randint(-20, 20, bg_size + (3,), dtype=np.int16)
        background = np.clip(background.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        
        # Add some shadows/lighting variations
        rows, cols = bg_size
        for y in range(rows):
            for x in range(cols):
                # Simulate lighting gradient
                light_factor = 0.8 + 0.4 * (x / cols) + 0.2 * (y / rows)
                background[y, x] = np.clip(background[y, x] * light_factor, 0, 255).astype(np.uint8)
        
        bg_path = backgrounds_dir / f"background_{i:03d}.jpg"
        cv2.imwrite(str(bg_path), background)
        print(f"Created sample background: {bg_path}")
    
    return str(cutouts_dir), str(backgrounds_dir)


def example_basic_generation():
    """Example of basic synthetic dataset generation."""
    print("\n=== Basic Synthetic Dataset Generation ===")
    
    # Create sample assets
    shrimp_cutouts_dir, backgrounds_dir = create_sample_assets()
    
    # Create output directory
    output_dir = "./sample_synthetic_dataset"
    
    # Create generator
    generator = SyntheticDatasetGenerator(
        output_dir=output_dir,
        shrimp_cutouts_dir=shrimp_cutouts_dir,
        backgrounds_dir=backgrounds_dir,
        config={
            'image_size': (1280, 720),
            'min_shrimp_per_image': 3,
            'max_shrimp_per_image': 10,
            'placement': {
                'min_scale': 0.5,
                'max_scale': 1.5,
                'min_rotation': -20,
                'max_rotation': 20,
                'min_overlap': 0.2
            }
        }
    )
    
    # Load assets
    if not generator.load_shrimp_cutouts():
        print("Failed to load shrimp cutouts")
        return
    
    if not generator.load_backgrounds():
        print("Failed to load background images")
        return
    
    # Generate dataset
    print("Generating 10 synthetic images...")
    success = generator.save_synthetic_dataset(num_images=10)
    
    if success:
        print(f"Successfully generated synthetic dataset in {output_dir}")
        print(f"Generated {generator.stats['images_generated']} images")
        print(f"Placed {generator.stats['total_shrimp_placed']} shrimp total")
        print(f"Average shrimp per image: {generator.stats['average_shrimp_per_image']:.2f}")
    else:
        print("Failed to generate dataset")


def example_advanced_generation():
    """Example of advanced synthetic dataset generation with custom configuration."""
    print("\n=== Advanced Synthetic Dataset Generation ===")
    
    # Create sample assets
    shrimp_cutouts_dir, backgrounds_dir = create_sample_assets()
    
    # Advanced configuration
    config = {
        'image_size': (1920, 1080),  # HD resolution
        'min_shrimp_per_image': 10,
        'max_shrimp_per_image': 50,  # Dense populations
        'placement': {
            'min_scale': 0.3,        # Small shrimp
            'max_scale': 2.5,        # Large shrimp
            'min_rotation': -45,     # Wide rotation range
            'max_rotation': 45,
            'min_overlap': 0.1,      # Allow some overlap
            'max_attempts': 200      # More placement attempts
        }
    }
    
    # Generate using convenience function
    output_dir = "./advanced_synthetic_dataset"
    success = generate_synthetic_dataset(
        output_dir=output_dir,
        shrimp_cutouts_dir=shrimp_cutouts_dir,
        backgrounds_dir=backgrounds_dir,
        num_images=20,
        config=config
    )
    
    if success:
        print(f"Advanced dataset generated successfully in {output_dir}")
    else:
        print("Failed to generate advanced dataset")


def example_configuration_from_file():
    """Example of creating generator from configuration file."""
    print("\n=== Configuration-based Generation ===")
    
    # Create sample assets
    shrimp_cutouts_dir, backgrounds_dir = create_sample_assets()
    
    # Example configuration dictionary (could be loaded from JSON/YAML)
    config = {
        'synthetic_generator': {
            'output_dir': './config_based_dataset',
            'shrimp_cutouts_dir': shrimp_cutouts_dir,
            'backgrounds_dir': backgrounds_dir,
            'generation_config': {
                'image_size': (1280, 720),
                'min_shrimp_per_image': 5,
                'max_shrimp_per_image': 30,
                'placement': {
                    'min_scale': 0.6,
                    'max_scale': 1.8,
                    'min_rotation': -15,
                    'max_rotation': 15,
                    'min_overlap': 0.15
                }
            }
        }
    }
    
    # Create generator from config
    from tools.synthetic_dataset_generator import create_synthetic_generator_from_config
    generator = create_synthetic_generator_from_config(config)
    
    # Generate dataset
    success = generator.save_synthetic_dataset(num_images=15)
    
    if success:
        print("Configuration-based dataset generated successfully")
    else:
        print("Failed to generate configuration-based dataset")


def example_with_yaml_creation():
    """Example of generating dataset with YAML file for training."""
    print("\n=== Dataset with YAML Configuration ===")
    
    # Create sample assets
    shrimp_cutouts_dir, backgrounds_dir = create_sample_assets()
    
    # Create generator
    generator = SyntheticDatasetGenerator(
        output_dir="./yaml_dataset",
        shrimp_cutouts_dir=shrimp_cutouts_dir,
        backgrounds_dir=backgrounds_dir,
        config={
            'image_size': (1280, 720),
            'min_shrimp_per_image': 8,
            'max_shrimp_per_image': 25
        }
    )
    
    # Generate dataset
    if generator.save_synthetic_dataset(num_images=25):
        # Create dataset YAML for training
        if generator.create_dataset_yaml(train_split=0.7, val_split=0.2):
            print("Dataset generated with YAML configuration for training")
            print("Files created:")
            print("  - dataset.yaml: YOLO dataset configuration")
            print("  - train.txt: Training image list")
            print("  - val.txt: Validation image list")
            print("  - test.txt: Test image list (if any)")
        else:
            print("Dataset generated but YAML creation failed")
    else:
        print("Failed to generate dataset")


def analyze_generated_dataset(dataset_dir: str):
    """Analyze the generated synthetic dataset."""
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        print(f"Dataset directory not found: {dataset_dir}")
        return
    
    images_dir = dataset_path / "images"
    labels_dir = dataset_path / "labels"
    
    if not images_dir.exists() or not labels_dir.exists():
        print("Invalid dataset structure - missing images or labels directory")
        return
    
    # Count files
    image_files = list(images_dir.glob("*.jpg"))
    label_files = list(labels_dir.glob("*.txt"))
    
    print(f"\nDataset Analysis for {dataset_dir}:")
    print(f"  Images: {len(image_files)}")
    print(f"  Labels: {len(label_files)}")
    
    # Analyze label statistics
    total_annotations = 0
    shrimp_counts = []
    
    for label_file in label_files:
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
                shrimp_count = len(lines)
                total_annotations += shrimp_count
                shrimp_counts.append(shrimp_count)
        except Exception as e:
            print(f"Error reading {label_file}: {e}")
    
    if shrimp_counts:
        print(f"  Total annotations: {total_annotations}")
        print(f"  Average shrimp per image: {np.mean(shrimp_counts):.2f}")
        print(f"  Min shrimp per image: {min(shrimp_counts)}")
        print(f"  Max shrimp per image: {max(shrimp_counts)}")
        print(f"  Standard deviation: {np.std(shrimp_counts):.2f}")


def main():
    """Main function to run all examples."""
    print("Synthetic Shrimp Dataset Generator Examples")
    print("=" * 50)
    
    try:
        import cv2
    except ImportError:
        print("Error: OpenCV is required for the synthetic dataset generator.")
        print("Install it with: pip install opencv-python")
        return
    
    # Run examples
    example_basic_generation()
    example_advanced_generation()
    example_configuration_from_file()
    example_with_yaml_creation()
    
    # Analyze generated datasets
    print("\n" + "=" * 50)
    print("Dataset Analysis")
    print("=" * 50)
    
    analyze_generated_dataset("./sample_synthetic_dataset")
    analyze_generated_dataset("./advanced_synthetic_dataset")
    analyze_generated_dataset("./yaml_dataset")
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo generate your own synthetic dataset:")
    print("1. Prepare shrimp cutout images (PNG with transparency)")
    print("2. Prepare background images (tray images)")
    print("3. Use the SyntheticDatasetGenerator class or command-line interface")
    print("4. Generate images and use the resulting YOLO labels for training")


if __name__ == "__main__":
    main()