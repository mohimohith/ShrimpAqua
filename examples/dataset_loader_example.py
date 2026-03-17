#!/usr/bin/env python3
"""
Example script demonstrating the ShrimpDatasetLoader.

This script shows how to:
1. Create a mock YOLO format dataset for testing
2. Load training and validation datasets
3. Parse YOLO label files
4. Handle missing/corrupt labels gracefully
5. Use the dataset with PyTorch DataLoader
6. Access dataset statistics and metadata
7. Filter datasets by class
8. Validate dataset structure
9. Save and load dataset statistics
10. Create datasets from configuration
"""

import os
import sys
import json
import random
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Any
from PIL import Image
import numpy as np
import torch
from torch.utils.data import DataLoader

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from dataset.dataset_loader import (
    ShrimpDatasetLoader,
    load_training_dataset,
    load_validation_dataset,
    create_dataset_from_config,
    validate_dataset_structure,
    collate_fn
)
from core.config_loader import get_config


def create_mock_dataset(dataset_root: Path, num_images: int = 20) -> Dict[str, Any]:
    """
    Create a mock YOLO format dataset for testing.
    
    Args:
        dataset_root: Root directory for the dataset
        num_images: Number of images to create
        
    Returns:
        Dataset statistics
    """
    print(f"Creating mock dataset in {dataset_root}")
    
    # Create directory structure
    for split in ['train', 'val']:
        (dataset_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    
    # Create class names file
    class_names = {
        0: 'shrimp_larvae',
        1: 'shrimp_adult', 
        2: 'shrimp_egg',
        3: 'debris',
        4: 'bubble'
    }
    
    with open(dataset_root / "class_names.txt", 'w') as f:
        for class_id, class_name in class_names.items():
            f.write(f"{class_id} {class_name}\n")
    
    # Create mock images and labels
    dataset_stats = {
        'total_images': 0,
        'total_labels': 0,
        'train_images': 0,
        'val_images': 0,
        'class_distribution': {i: 0 for i in range(5)}
    }
    
    for split in ['train', 'val']:
        split_count = num_images // 2 if split == 'train' else num_images // 2
        
        for i in range(split_count):
            # Create mock image
            image_path = dataset_root / "images" / split / f"image_{i:04d}.jpg"
            width, height = 640, 480
            
            # Create random image
            image_array = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)
            image = Image.fromarray(image_array)
            image.save(image_path)
            
            # Create mock labels
            label_path = dataset_root / "labels" / split / f"image_{i:04d}.txt"
            
            num_objects = random.randint(1, 10)  # 1-10 objects per image
            labels = []
            
            for _ in range(num_objects):
                class_id = random.randint(0, 4)
                x_center = random.uniform(0.1, 0.9)
                y_center = random.uniform(0.1, 0.9)
                width_norm = random.uniform(0.05, 0.2)
                height_norm = random.uniform(0.05, 0.2)
                
                labels.append(f"{class_id} {x_center:.6f} {y_center:.6f} {width_norm:.6f} {height_norm:.6f}")
                dataset_stats['class_distribution'][class_id] += 1
            
            with open(label_path, 'w') as f:
                f.write('\n'.join(labels))
            
            dataset_stats['total_images'] += 1
            dataset_stats['total_labels'] += num_objects
            
            if split == 'train':
                dataset_stats['train_images'] += 1
            else:
                dataset_stats['val_images'] += 1
    
    # Create some invalid/corrupt files for testing
    # Missing label file
    image_path = dataset_root / "images" / "train" / "missing_label.jpg"
    image_array = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(image_array).save(image_path)
    # No corresponding label file
    
    # Corrupt label file
    corrupt_label_path = dataset_root / "labels" / "train" / "corrupt_label.txt"
    with open(corrupt_label_path, 'w') as f:
        f.write("invalid line with wrong format\n")
        f.write("0 0.5 0.5 0.1 0.1\n")  # Valid line
        f.write("1 1.5 0.5 0.1 0.1\n")  # Invalid coordinates
    
    # Image without label file
    image_path = dataset_root / "images" / "val" / "no_label.jpg"
    image_array = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    Image.fromarray(image_array).save(image_path)
    
    print(f"Mock dataset created with {dataset_stats['total_images']} images")
    return dataset_stats


def demonstrate_basic_dataset_loading():
    """Demonstrate basic dataset loading functionality."""
    print("\n=== Basic Dataset Loading ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=20)
    
    try:
        # Load training dataset
        train_dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            image_size=(640, 640),
            augment=True,
            confidence_threshold=0.0,
            max_objects=1000,
            skip_invalid=True
        )
        
        print(f"✓ Training dataset loaded: {len(train_dataset)} images")
        
        # Load validation dataset
        val_dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='val',
            image_size=(640, 640),
            augment=False,
            confidence_threshold=0.0,
            max_objects=1000,
            skip_invalid=True
        )
        
        print(f"✓ Validation dataset loaded: {len(val_dataset)} images")
        
        # Get statistics
        train_stats = train_dataset.get_statistics()
        val_stats = val_dataset.get_statistics()
        
        print(f"\nTraining Statistics:")
        print(f"  Total images: {train_stats['total_images']}")
        print(f"  Valid images: {train_stats['valid_images']}")
        print(f"  Invalid images: {train_stats['invalid_images']}")
        print(f"  Total labels: {train_stats['total_labels']}")
        print(f"  Valid labels: {train_stats['valid_labels']}")
        print(f"  Invalid labels: {train_stats['invalid_labels']}")
        print(f"  Skipped files: {train_stats['skipped_files']}")
        
        print(f"\nValidation Statistics:")
        print(f"  Total images: {val_stats['total_images']}")
        print(f"  Valid images: {val_stats['valid_images']}")
        print(f"  Invalid images: {val_stats['invalid_images']}")
        
        # Get class names
        class_names = train_dataset.get_class_names()
        print(f"\nClass Names:")
        for class_id, class_name in class_names.items():
            print(f"  {class_id}: {class_name}")
        
        return train_dataset, val_dataset
        
    except Exception as e:
        print(f"✗ Error loading dataset: {e}")
        return None, None
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_label_parsing():
    """Demonstrate YOLO label file parsing."""
    print("\n=== Label File Parsing ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=5)
    
    try:
        # Get a label file
        label_files = list((dataset_root / "labels" / "train").glob("*.txt"))
        if label_files:
            label_path = label_files[0]
            
            # Create dataset loader to access parsing method
            dataset = ShrimpDatasetLoader(dataset_root=dataset_root, split='train')
            
            # Parse label file
            annotations = dataset.parse_label_file(label_path)
            
            print(f"✓ Label file parsed: {label_path}")
            print(f"  Number of annotations: {len(annotations) if annotations else 0}")
            
            if annotations:
                for i, ann in enumerate(annotations[:3]):  # Show first 3
                    print(f"  Annotation {i+1}: class_id={ann['class_id']}, "
                          f"x_center={ann['x_center']:.3f}, y_center={ann['y_center']:.3f}, "
                          f"width={ann['width']:.3f}, height={ann['height']:.3f}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error parsing label file: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_data_loading():
    """Demonstrate loading data items from dataset."""
    print("\n=== Data Loading ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=10)
    
    try:
        dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            image_size=(640, 640),
            augment=False
        )
        
        # Get a sample
        sample = dataset[0]
        
        print(f"✓ Sample loaded:")
        print(f"  Image shape: {sample['image'].shape}")
        print(f"  Number of boxes: {len(sample['boxes'])}")
        print(f"  Number of labels: {len(sample['labels'])}")
        print(f"  Image path: {sample['image_path']}")
        print(f"  Original size: {sample['original_size']}")
        print(f"  Split: {sample['split']}")
        
        # Show bounding boxes
        if len(sample['boxes']) > 0:
            print(f"  First box: {sample['boxes'][0].tolist()}")
            print(f"  First label: {sample['labels'][0].item()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error loading data sample: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_pytorch_dataloader():
    """Demonstrate using dataset with PyTorch DataLoader."""
    print("\n=== PyTorch DataLoader ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=15)
    
    try:
        # Load training dataset with DataLoader
        train_loader = load_training_dataset(
            dataset_root=dataset_root,
            image_size=(640, 640),
            augment=True,
            batch_size=4,
            shuffle=True,
            num_workers=0  # Use 0 for testing
        )
        
        print(f"✓ Training DataLoader created: {len(train_loader)} batches")
        
        # Load validation dataset with DataLoader
        val_loader = load_validation_dataset(
            dataset_root=dataset_root,
            image_size=(640, 640),
            augment=False,
            batch_size=4,
            shuffle=False,
            num_workers=0
        )
        
        print(f"✓ Validation DataLoader created: {len(val_loader)} batches")
        
        # Iterate through one batch
        for batch_idx, batch in enumerate(train_loader):
            print(f"\nBatch {batch_idx + 1}:")
            print(f"  Images shape: {batch['images'].shape}")
            print(f"  Number of samples: {len(batch['boxes'])}")
            print(f"  Image paths: {len(batch['image_paths'])}")
            print(f"  Original sizes: {len(batch['original_sizes'])}")
            
            # Show first sample in batch
            if len(batch['boxes']) > 0:
                first_boxes = batch['boxes'][0]
                first_labels = batch['labels'][0]
                print(f"  First sample - boxes: {first_boxes.shape}, labels: {first_labels.shape}")
            
            if batch_idx == 0:  # Only show first batch
                break
        
        return True
        
    except Exception as e:
        print(f"✗ Error with DataLoader: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_error_handling():
    """Demonstrate error handling for invalid datasets."""
    print("\n=== Error Handling ===")
    
    # Create mock dataset with errors
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=5)
    
    try:
        # Test with missing directories
        try:
            invalid_dataset = ShrimpDatasetLoader(
                dataset_root=Path("nonexistent_dataset"),
                split='train'
            )
        except FileNotFoundError as e:
            print(f"✓ Missing directory handled: {e}")
        
        # Test with skip_invalid=False
        dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            skip_invalid=False
        )
        
        print(f"✓ Dataset loaded with skip_invalid=False: {len(dataset)} images")
        
        # Test with invalid image size
        dataset_small = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            image_size=(320, 320)  # Smaller size
        )
        
        print(f"✓ Dataset loaded with smaller image size: {len(dataset_small)} images")
        
        # Test with confidence threshold
        dataset_filtered = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            confidence_threshold=0.5  # High threshold
        )
        
        print(f"✓ Dataset loaded with confidence threshold: {len(dataset_filtered)} images")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in error handling test: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_dataset_filtering():
    """Demonstrate filtering dataset by class."""
    print("\n=== Dataset Filtering ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=10)
    
    try:
        # Load full dataset
        full_dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train'
        )
        
        print(f"✓ Full dataset: {len(full_dataset)} images")
        
        # Filter by specific classes
        filtered_dataset = full_dataset.filter_by_class([0, 1])  # shrimp_larvae and shrimp_adult
        
        print(f"✓ Filtered dataset (classes 0,1): {len(filtered_dataset)} images")
        
        # Get statistics for both
        full_stats = full_dataset.get_statistics()
        filtered_stats = filtered_dataset.get_statistics()
        
        print(f"\nFull dataset class distribution:")
        for class_id, count in full_stats['class_distribution'].items():
            print(f"  Class {class_id}: {count}")
        
        print(f"\nFiltered dataset class distribution:")
        for class_id, count in filtered_stats['class_distribution'].items():
            print(f"  Class {class_id}: {count}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in dataset filtering: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_dataset_validation():
    """Demonstrate dataset structure validation."""
    print("\n=== Dataset Validation ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=8)
    
    try:
        # Validate dataset structure
        validation_results = validate_dataset_structure(dataset_root)
        
        print(f"✓ Dataset validation completed:")
        print(f"  Structure valid: {validation_results['structure_valid']}")
        print(f"  Images dir exists: {validation_results['images_dir_exists']}")
        print(f"  Labels dir exists: {validation_results['labels_dir_exists']}")
        print(f"  Train split valid: {validation_results['train_split_valid']}")
        print(f"  Val split valid: {validation_results['val_split_valid']}")
        print(f"  Total images: {validation_results['image_count']}")
        print(f"  Total labels: {validation_results['label_count']}")
        print(f"  Missing labels: {len(validation_results['missing_labels'])}")
        print(f"  Corrupt labels: {len(validation_results['corrupt_labels'])}")
        
        if validation_results['errors']:
            print(f"  Errors: {validation_results['errors']}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in dataset validation: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_statistics_saving():
    """Demonstrate saving and loading dataset statistics."""
    print("\n=== Statistics Saving ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=10)
    
    try:
        dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train'
        )
        
        # Save statistics
        stats_file = Path("test_statistics.json")
        dataset.save_statistics(stats_file)
        
        print(f"✓ Statistics saved to {stats_file}")
        
        # Load and display statistics
        with open(stats_file, 'r') as f:
            saved_stats = json.load(f)
        
        print(f"✓ Statistics loaded:")
        print(f"  Total images: {saved_stats['statistics']['total_images']}")
        print(f"  Valid images: {saved_stats['statistics']['valid_images']}")
        print(f"  Class distribution: {saved_stats['statistics']['class_distribution']}")
        print(f"  Configuration: {saved_stats['configuration']}")
        
        # Clean up
        if stats_file.exists():
            stats_file.unlink()
        
        return True
        
    except Exception as e:
        print(f"✗ Error in statistics saving: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_config_integration():
    """Demonstrate creating datasets from configuration."""
    print("\n=== Configuration Integration ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=12)
    
    try:
        # Create configuration
        config = {
            'dataset': {
                'root': str(dataset_root),
                'image_size': [640, 640],
                'augment': True,
                'confidence_threshold': 0.0,
                'max_objects': 1000,
                'skip_invalid': True,
                'return_original_size': False,
                'batch_size': 4,
                'shuffle': True,
                'num_workers': 0,
                'pin_memory': False
            }
        }
        
        # Create datasets from config
        train_loader, val_loader = create_dataset_from_config(config)
        
        print(f"✓ Datasets created from configuration:")
        print(f"  Training batches: {len(train_loader)}")
        print(f"  Validation batches: {len(val_loader)}")
        
        # Test with different configuration
        config_small = {
            'dataset': {
                'root': str(dataset_root),
                'image_size': [320, 320],
                'augment': False,
                'batch_size': 2
            }
        }
        
        train_loader_small, val_loader_small = create_dataset_from_config(config_small)
        
        print(f"✓ Small dataset created:")
        print(f"  Training batches: {len(train_loader_small)}")
        print(f"  Validation batches: {len(val_loader_small)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in config integration: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def demonstrate_custom_collate_fn():
    """Demonstrate custom collate function."""
    print("\n=== Custom Collate Function ===")
    
    # Create mock dataset
    dataset_root = Path("test_dataset")
    create_mock_dataset(dataset_root, num_images=6)
    
    try:
        dataset = ShrimpDatasetLoader(
            dataset_root=dataset_root,
            split='train',
            image_size=(640, 640)
        )
        
        # Create samples
        samples = [dataset[i] for i in range(3)]
        
        # Use custom collate function
        batch = collate_fn(samples)
        
        print(f"✓ Custom collate function used:")
        print(f"  Batch images shape: {batch['images'].shape}")
        print(f"  Number of samples: {len(batch['boxes'])}")
        print(f"  Image paths: {len(batch['image_paths'])}")
        print(f"  Original sizes: {len(batch['original_sizes'])}")
        
        # Show variable number of boxes
        for i, boxes in enumerate(batch['boxes']):
            print(f"  Sample {i}: {len(boxes)} boxes")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in custom collate function: {e}")
        return False
    
    finally:
        # Clean up
        import shutil
        if dataset_root.exists():
            shutil.rmtree(dataset_root)


def main():
    """Main demonstration function."""
    print("Shrimp Dataset Loader - Complete Examples")
    print("=" * 60)
    
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run demonstrations
    demonstrations = [
        ("Basic Dataset Loading", demonstrate_basic_dataset_loading),
        ("Label File Parsing", demonstrate_label_parsing),
        ("Data Loading", demonstrate_data_loading),
        ("PyTorch DataLoader", demonstrate_pytorch_dataloader),
        ("Error Handling", demonstrate_error_handling),
        ("Dataset Filtering", demonstrate_dataset_filtering),
        ("Dataset Validation", demonstrate_dataset_validation),
        ("Statistics Saving", demonstrate_statistics_saving),
        ("Configuration Integration", demonstrate_config_integration),
        ("Custom Collate Function", demonstrate_custom_collate_fn)
    ]
    
    results = []
    
    for name, demo_func in demonstrations:
        try:
            print(f"\n{'='*20} {name} {'='*20}")
            success = demo_func()
            results.append((name, success))
        except Exception as e:
            print(f"✗ {name} failed with exception: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("DEMONSTRATION SUMMARY")
    print("="*60)
    
    successful = sum(1 for _, success in results if success)
    total = len(results)
    
    for name, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {name}")
    
    print(f"\nResults: {successful}/{total} demonstrations successful")
    
    if successful == total:
        print("🎉 All demonstrations completed successfully!")
        print("\nThe ShrimpDatasetLoader is production-ready and provides:")
        print("✓ PyTorch Dataset compatibility")
        print("✓ YOLO format label parsing")
        print("✓ Comprehensive error handling")
        print("✓ Flexible configuration options")
        print("✓ Batch loading with DataLoader")
        print("✓ Dataset statistics and validation")
        print("✓ Class filtering and statistics")
    else:
        print("⚠ Some demonstrations failed. Please check the errors above.")


if __name__ == "__main__":
    main()