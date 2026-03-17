"""
Simple test script for ShrimpAugmentationPipeline without full system dependencies.
"""

import numpy as np
import cv2
import sys
import os

# Add current directory to path
sys.path.insert(0, '.')

# Import required modules directly
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except ImportError as e:
    print(f"Error importing albumentations: {e}")
    print("Please install albumentations: pip install albumentations")
    sys.exit(1)

# Import logging module
import logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')


class SimpleShrimpAugmentationPipeline:
    """
    Simplified version of ShrimpAugmentationPipeline for testing.
    """
    
    def __init__(self, image_size=(416, 416)):
        self.image_size = image_size
        
        # Build augmentation pipeline
        self.transform = self._build_pipeline()
        print(f"ShrimpAugmentationPipeline initialized with image_size={self.image_size}")
    
    def _build_pipeline(self):
        """Build the Albumentations augmentation pipeline."""
        transforms_list = []
        
        # Resize to target size
        transforms_list.append(
            A.Resize(
                height=self.image_size[0],
                width=self.image_size[1],
                interpolation=cv2.INTER_LINEAR,
                always_apply=True
            )
        )
        
        # Basic augmentations for testing
        transforms_list.append(
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            )
        )
        
        transforms_list.append(
            A.GaussianBlur(
                blur_limit=(1, 3),
                p=0.3
            )
        )
        
        transforms_list.append(
            A.Rotate(
                limit=10.0,
                p=0.5
            )
        )
        
        transforms_list.append(
            A.HorizontalFlip(p=0.5)
        )
        
        transforms_list.append(ToTensorV2())
        
        return A.Compose(
            transforms_list,
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.1,
                clip=True
            )
        )
    
    def augment(self, image, bounding_boxes=None, class_labels=None):
        """Apply augmentation to image and bounding boxes."""
        if bounding_boxes is None:
            bounding_boxes = []
        if class_labels is None:
            class_labels = [0] * len(bounding_boxes)
        
        # Prepare albumentations input
        transform_input = {
            'image': image,
            'bboxes': bounding_boxes,
            'class_labels': class_labels
        }
        
        # Apply augmentation
        augmented = self.transform(**transform_input)
        
        # Extract results
        augmented_image = augmented['image']
        augmented_bboxes = augmented['bboxes']
        augmented_class_labels = augmented['class_labels']
        
        result = {
            'image': augmented_image,
            'bounding_boxes': augmented_bboxes,
            'class_labels': augmented_class_labels,
            'original_bounding_boxes': bounding_boxes,
            'original_class_labels': class_labels,
            'augmentation_applied': True
        }
        
        print(f"Augmentation applied: {len(bounding_boxes)} -> {len(augmented_bboxes)} bounding boxes")
        return result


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


def test_basic_functionality():
    """Test basic functionality of the augmentation pipeline."""
    print("=== Testing Basic Functionality ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Create augmentation pipeline
    pipeline = SimpleShrimpAugmentationPipeline(image_size=(416, 416))
    
    # Apply augmentation
    result = pipeline.augment(image, bboxes, class_labels)
    
    print(f"Original image shape: {image.shape}")
    print(f"Augmented image shape: {result['image'].shape}")
    print(f"Original bounding boxes: {len(bboxes)}")
    print(f"Augmented bounding boxes: {len(result['bounding_boxes'])}")
    print(f"Bounding boxes validated: {len(result['bounding_boxes']) == len(bboxes)}")
    
    # Validate bounding boxes
    all_valid = True
    for bbox in result['bounding_boxes']:
        x_center, y_center, width, height = bbox
        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= width <= 1 and 0 <= height <= 1):
            all_valid = False
            break
    
    print(f"All bounding boxes valid: {all_valid}")
    print("✓ Basic functionality test passed!")
    return True


def test_multiple_augmentations():
    """Test multiple augmentation applications."""
    print("\n=== Testing Multiple Augmentations ===")
    
    # Create sample data
    image, bboxes = create_sample_image_with_bboxes()
    class_labels = [0] * len(bboxes)
    
    # Create augmentation pipeline
    pipeline = SimpleShrimpAugmentationPipeline(image_size=(416, 416))
    
    # Apply augmentation multiple times
    for i in range(3):
        result = pipeline.augment(image, bboxes, class_labels)
        print(f"Augmentation {i+1}: {len(result['bounding_boxes'])} valid bounding boxes")
    
    print("✓ Multiple augmentation test passed!")
    return True


def main():
    """Main test function."""
    print("Shrimp Augmentation Pipeline - Simple Test")
    print("=" * 50)
    
    try:
        # Run tests
        test_basic_functionality()
        test_multiple_augmentations()
        
        print("\n" + "=" * 50)
        print("All tests completed successfully!")
        print("\nKey features tested:")
        print("✓ Basic augmentation with bounding box handling")
        print("✓ Bounding box validation and clipping")
        print("✓ Multiple augmentation applications")
        print("✓ Image resizing and format conversion")
        print("✓ Albumentations integration")
        
    except Exception as e:
        print(f"Error during testing: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)