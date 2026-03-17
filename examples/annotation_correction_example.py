"""
Example usage of the Annotation Correction Tool for Shrimp Datasets.

This script demonstrates how to use the AnnotationCorrectionTool to correct
auto-generated annotations for shrimp images.
"""

import os
import sys
from pathlib import Path

# Add the project root to the path so we can import modules
sys.path.append(str(Path(__file__).parent.parent))

from tools.annotation_correction_tool import AnnotationCorrectionTool, correct_single_image, correct_batch_directory
from core.config import config


def create_sample_data():
    """Create sample data for demonstration purposes."""
    # Create sample directories
    sample_dir = Path("./sample_data")
    images_dir = sample_dir / "images"
    labels_dir = sample_dir / "labels"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a sample label file (YOLO format)
    sample_label = labels_dir / "sample_image.txt"
    with open(sample_label, 'w') as f:
        # Format: class_id x_center y_center width height (normalized 0-1)
        f.write("0 0.3 0.4 0.1 0.1\n")  # Shrimp 1
        f.write("0 0.7 0.6 0.12 0.08\n")  # Shrimp 2
        f.write("0 0.5 0.3 0.08 0.08\n")  # Shrimp 3
    
    print(f"Created sample data in {sample_dir}")
    print(f"Sample label file: {sample_label}")
    print("Note: You'll need to add an actual image file named 'sample_image.jpg' to test the tool.")
    
    return images_dir, labels_dir


def example_single_image_correction():
    """Example of correcting annotations for a single image."""
    print("\n=== Single Image Correction Example ===")
    
    # Create sample data
    images_dir, labels_dir = create_sample_data()
    
    # Path to your image (you would replace this with actual image path)
    image_path = images_dir / "sample_image.jpg"
    
    if not image_path.exists():
        print(f"Warning: Image not found at {image_path}")
        print("Please add an image file to test the correction tool.")
        return
    
    print(f"Correcting annotations for: {image_path}")
    print("Instructions:")
    print("- Left click and drag to draw new bounding boxes")
    print("- Right click to delete nearest bounding box")
    print("- Press 'S' to save annotations")
    print("- Press 'C' to clear all manual boxes")
    print("- Press 'Q' to quit")
    print("- Press 'H' for help")
    
    # Run the correction tool
    correct_single_image(str(image_path), str(labels_dir))


def example_batch_correction():
    """Example of batch correction for multiple images."""
    print("\n=== Batch Correction Example ===")
    
    # Create sample data
    images_dir, labels_dir = create_sample_data()
    
    print(f"Batch correcting images in: {images_dir}")
    print("This will process all images in the directory interactively.")
    print("After each image, you'll be asked if you want to continue.")
    
    # Run batch correction
    correct_batch_directory(str(images_dir), str(labels_dir))


def example_programmatic_usage():
    """Example of using the tool programmatically."""
    print("\n=== Programmatic Usage Example ===")
    
    # Create sample data
    images_dir, labels_dir = create_sample_data()
    
    # Create the annotation tool
    tool = AnnotationCorrectionTool(
        image_dir=str(images_dir),
        label_dir=str(labels_dir),
        class_names=["shrimp"],
        box_color=(0, 255, 0),  # Green for manual boxes
        auto_box_color=(255, 0, 0),  # Blue for auto boxes
        thickness=2
    )
    
    # Load an image (you would replace this with actual image path)
    image_path = images_dir / "sample_image.jpg"
    
    if not image_path.exists():
        print(f"Warning: Image not found at {image_path}")
        print("Please add an image file to test the correction tool.")
        return
    
    # Load image and labels
    if tool.load_image(str(image_path)):
        print(f"Loaded image: {image_path.name}")
        print(f"Auto-generated boxes: {len(tool.auto_labels)}")
        print(f"Manual boxes: {len(tool.manual_labels)}")
        print(f"Total boxes: {len(tool.current_labels)}")
        
        # Display current annotations
        tool.display_annotations()
        print("Annotations displayed. You can now interact with the window.")
        print("Press any key to continue...")
        input("Press Enter to close the window and continue...")
        cv2.destroyAllWindows()
    else:
        print("Failed to load image")


def example_with_config():
    """Example of creating tool from configuration."""
    print("\n=== Configuration-based Usage Example ===")
    
    # Create sample data
    images_dir, labels_dir = create_sample_data()
    
    # Example configuration
    config_dict = {
        'annotation_tool': {
            'image_dir': str(images_dir),
            'label_dir': str(labels_dir),
            'class_names': ['shrimp', 'other'],  # Multiple classes
            'box_color': [0, 255, 0],  # Green
            'auto_box_color': [255, 0, 0],  # Blue
            'thickness': 2
        }
    }
    
    # Create tool from config
    from tools.annotation_correction_tool import create_annotation_tool_from_config
    tool = create_annotation_tool_from_config(config_dict)
    
    # Load an image
    image_path = images_dir / "sample_image.jpg"
    
    if not image_path.exists():
        print(f"Warning: Image not found at {image_path}")
        return
    
    if tool.load_image(str(image_path)):
        print("Tool created from configuration successfully")
        print(f"Class names: {tool.class_names}")
        print(f"Image directory: {tool.image_dir}")
        print(f"Label directory: {tool.label_dir}")
        
        # Get statistics
        stats = tool.get_statistics()
        print(f"Annotation statistics: {stats}")
    else:
        print("Failed to load image")


def main():
    """Main function to run all examples."""
    print("Shrimp Annotation Correction Tool Examples")
    print("=" * 50)
    
    try:
        import cv2
    except ImportError:
        print("Error: OpenCV is required for the annotation tool.")
        print("Install it with: pip install opencv-python")
        return
    
    # Run examples
    example_single_image_correction()
    example_programmatic_usage()
    example_with_config()
    
    print("\n" + "=" * 50)
    print("Examples completed!")
    print("\nTo test with real data:")
    print("1. Place your images in a directory")
    print("2. Generate auto-labels using the auto_label_generator.py tool")
    print("3. Run: python annotation_correction_tool.py --image <path_to_image>")
    print("   or: python annotation_correction_tool.py --directory <path_to_directory>")


if __name__ == "__main__":
    main()