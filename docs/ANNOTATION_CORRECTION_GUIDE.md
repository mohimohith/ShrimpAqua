# Annotation Correction Tool Guide

This guide explains how to use the Annotation Correction Tool for correcting auto-generated shrimp dataset annotations.

## Overview

The Annotation Correction Tool is an interactive OpenCV-based application that allows users to quickly correct mistakes in auto-generated annotations. It provides a simple interface for viewing images with bounding boxes, adding missing boxes, and deleting incorrect ones.

## Features

- **Interactive Bounding Box Editing**: Draw and delete bounding boxes with mouse clicks
- **Visual Distinction**: Different colors for auto-generated vs manually added boxes
- **Real-time Saving**: Annotations are saved immediately when modified
- **Keyboard Shortcuts**: Efficient keyboard controls for common operations
- **Batch Processing**: Process multiple images in sequence
- **YOLO Format Support**: Native support for YOLO annotation format

## Installation Requirements

The tool requires OpenCV for the graphical interface:

```bash
pip install opencv-python
```

## Quick Start

### Single Image Correction

```python
from tools.annotation_correction_tool import correct_single_image

# Correct annotations for a single image
correct_single_image("./data/images/shrimp1.jpg", "./data/labels")
```

### Batch Directory Correction

```python
from tools.annotation_correction_tool import correct_batch_directory

# Correct annotations for all images in a directory
correct_batch_directory("./data/images", "./data/labels")
```

### Programmatic Usage

```python
from tools.annotation_correction_tool import AnnotationCorrectionTool

# Create the tool
tool = AnnotationCorrectionTool(
    image_dir="./data/images",
    label_dir="./data/labels",
    class_names=["shrimp"]
)

# Load and correct an image
tool.load_image("./data/images/shrimp1.jpg")
tool.run_interactive("./data/images/shrimp1.jpg")
```

## Command Line Usage

The tool can be run directly from the command line:

```bash
# Correct a single image
python tools/annotation_correction_tool.py --image ./data/images/shrimp1.jpg

# Correct all images in a directory
python tools/annotation_correction_tool.py --directory ./data/images

# Specify custom label directory
python tools/annotation_correction_tool.py --directory ./data/images --label-dir ./custom_labels
```

## User Interface

### Window Layout

The tool displays the image with the following visual elements:

- **Blue boxes**: Auto-generated annotations
- **Green boxes**: Manually added annotations
- **White rectangle**: Current drawing area (when drawing)
- **Instructions panel**: Usage instructions in the top-right corner

### Mouse Controls

- **Left Click + Drag**: Start drawing a new bounding box
- **Release Left Click**: Complete the bounding box and add it to the annotations
- **Right Click**: Delete the nearest bounding box to the click location

### Keyboard Shortcuts

- **S**: Save current annotations to file
- **C**: Clear all manually added boxes (keep auto-generated ones)
- **H**: Display help information
- **Q**: Quit the application

## Annotation Format

The tool uses YOLO format for annotations:

```
class_id x_center y_center width height
```

Where:
- `class_id`: Integer class identifier (0 for shrimp by default)
- `x_center`, `y_center`: Normalized coordinates (0.0 to 1.0) of bounding box center
- `width`, `height`: Normalized width and height of bounding box (0.0 to 1.0)

### Label Files

Each image should have a corresponding `.txt` file with the same name in the label directory. For example:
- Image: `shrimp1.jpg`
- Labels: `shrimp1.txt`

## Configuration

### Tool Configuration

You can configure the tool with various parameters:

```python
tool = AnnotationCorrectionTool(
    image_dir="./data/images",           # Directory containing images
    label_dir="./data/labels",           # Directory for label files
    class_names=["shrimp"],              # List of class names
    box_color=(0, 255, 0),               # Color for manual boxes (B, G, R)
    auto_box_color=(255, 0, 0),          # Color for auto boxes (B, G, R)
    thickness=2                          # Line thickness for boxes
)
```

### Configuration File

You can also create a configuration file and load it:

```python
config = {
    'annotation_tool': {
        'image_dir': './data/images',
        'label_dir': './data/labels',
        'class_names': ['shrimp'],
        'box_color': [0, 255, 0],
        'auto_box_color': [255, 0, 0],
        'thickness': 2
    }
}

from tools.annotation_correction_tool import create_annotation_tool_from_config
tool = create_annotation_tool_from_config(config)
```

## Workflow Examples

### Typical Correction Workflow

1. **Generate Auto-Labels**: Use the auto-label generator to create initial annotations
2. **Review Annotations**: Load images in the correction tool to review auto-generated boxes
3. **Add Missing Boxes**: Draw boxes around shrimp that were missed by auto-labeling
4. **Remove Incorrect Boxes**: Delete boxes that don't contain shrimp or are incorrectly placed
5. **Save Corrections**: Annotations are saved automatically, or press 'S' to save manually
6. **Repeat**: Continue with other images as needed

### Batch Processing Workflow

1. **Prepare Directory**: Place all images to be corrected in a directory
2. **Generate Labels**: Ensure corresponding label files exist for each image
3. **Run Batch Tool**: Use the batch correction function to process all images
4. **Review Progress**: The tool will prompt after each image to continue or stop
5. **Verify Results**: Check the corrected label files after processing

## Best Practices

### For Accurate Corrections

1. **Zoom When Needed**: Use image editing software to zoom in for precise box placement if needed
2. **Consistent Box Size**: Try to draw boxes that tightly fit the shrimp without including too much background
3. **Check All Frames**: In video sequences, ensure consistency across frames
4. **Review Automatically**: After corrections, review the entire dataset for consistency

### For Efficient Workflow

1. **Use Keyboard Shortcuts**: Learn and use keyboard shortcuts for faster operation
2. **Batch Process**: Process similar images together to maintain consistency
3. **Regular Saving**: Save frequently to avoid losing work
4. **Clear Manual Boxes**: Use 'C' key to clear manual boxes when starting fresh

## Troubleshooting

### Common Issues

**Image Not Loading**:
- Check that the image file exists and is in a supported format (JPG, PNG, BMP)
- Verify the file path is correct

**Labels Not Loading**:
- Ensure the label file exists with the same name as the image (different extension)
- Check that the label file is in YOLO format

**Tool Not Responding**:
- Close any other OpenCV windows that might be interfering
- Restart the tool if it becomes unresponsive

**Annotations Not Saving**:
- Check that you have write permissions to the label directory
- Verify the label file path is correct

### Performance Tips

- **Large Images**: For very large images, consider resizing them to a manageable size
- **Memory Usage**: The tool loads images into memory, so very large datasets may require sufficient RAM
- **Batch Size**: For batch processing, consider the number of images to avoid overwhelming the system

## Integration with Other Tools

### Auto-Label Generator

The correction tool works seamlessly with the auto-label generator:

```python
from tools.auto_label_generator import AutoLabelGenerator
from tools.annotation_correction_tool import correct_batch_directory

# Generate auto-labels
generator = AutoLabelGenerator(model_path="yolov8n.pt")
generator.generate_labels("./data/images", "./data/labels")

# Correct the generated labels
correct_batch_directory("./data/images", "./data/labels")
```

### Dataset Validation

After correction, validate your dataset:

```python
from dataset.dataset_validator import DatasetValidator

validator = DatasetValidator("./data/images", "./data/labels")
validator.validate_dataset()
```

## Advanced Usage

### Custom Class Names

```python
# Support for multiple classes
tool = AnnotationCorrectionTool(
    image_dir="./data/images",
    label_dir="./data/labels",
    class_names=["shrimp", "debris", "other"]
)
```

### Custom Colors

```python
# Use custom colors for better visibility
tool = AnnotationCorrectionTool(
    image_dir="./data/images",
    label_dir="./data/labels",
    box_color=(0, 255, 255),      # Yellow for manual boxes
    auto_box_color=(128, 0, 128)  # Purple for auto boxes
)
```

### Programmatic Access

```python
# Get annotation statistics
stats = tool.get_statistics()
print(f"Total boxes: {stats['total_boxes']}")
print(f"Auto boxes: {stats['auto_boxes']}")
print(f"Manual boxes: {stats['manual_boxes']}")

# Clear all annotations
tool.clear_manual_boxes()

# Delete specific box
tool.delete_box(x=100, y=150)  # Delete box nearest to coordinates (100, 150)
```

## Conclusion

The Annotation Correction Tool provides a fast and efficient way to correct auto-generated annotations for shrimp datasets. With its intuitive interface and powerful features, it significantly reduces the time and effort required for manual annotation correction while maintaining high accuracy.

For additional help or to report issues, refer to the main project documentation or contact the development team.