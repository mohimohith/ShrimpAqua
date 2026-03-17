"""
Annotation Correction Tool for Shrimp Datasets.

This module provides an interactive tool for correcting auto-generated annotations.
Users can view images with bounding boxes, add missing boxes, delete incorrect ones,
and save corrected labels in YOLO format.
"""

import cv2
import numpy as np
import logging
import os
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import json


logger = logging.getLogger(__name__)


@dataclass
class BoundingBox:
    """Data class representing a bounding box."""
    x_center: float
    y_center: float
    width: float
    height: float
    class_id: int = 0  # Default shrimp class
    confidence: float = 1.0  # For auto-labeled boxes


class AnnotationCorrectionTool:
    """
    Interactive annotation correction tool for shrimp datasets.
    
    Features:
    - Load images with existing YOLO annotations
    - Visualize bounding boxes with different colors for auto vs manual
    - Add new bounding boxes interactively
    - Delete incorrect bounding boxes
    - Save corrected annotations immediately
    - Keyboard shortcuts for efficient annotation
    """
    
    def __init__(
        self,
        image_dir: str,
        label_dir: str,
        class_names: List[str] = ["shrimp"],
        box_color: Tuple[int, int, int] = (0, 255, 0),  # Green for manual boxes
        auto_box_color: Tuple[int, int, int] = (255, 0, 0),  # Blue for auto boxes
        thickness: int = 2
    ):
        """
        Initialize the annotation correction tool.
        
        Args:
            image_dir: Directory containing images
            label_dir: Directory containing YOLO label files
            class_names: List of class names (default: ["shrimp"])
            box_color: Color for manually added boxes (B, G, R)
            auto_box_color: Color for auto-generated boxes (B, G, R)
            thickness: Line thickness for bounding boxes
        """
        self.image_dir = Path(image_dir)
        self.label_dir = Path(label_dir)
        self.class_names = class_names
        self.box_color = box_color
        self.auto_box_color = auto_box_color
        self.thickness = thickness
        
        # State variables
        self.current_image_path: Optional[Path] = None
        self.current_image: Optional[np.ndarray] = None
        self.current_labels: List[BoundingBox] = []
        self.auto_labels: List[BoundingBox] = []
        self.manual_labels: List[BoundingBox] = []
        
        # Drawing state
        self.drawing = False
        self.start_point = (0, 0)
        self.end_point = (0, 0)
        self.selected_box_index: Optional[int] = None
        
        # Create directories if they don't exist
        self.image_dir.mkdir(parents=True, exist_ok=True)
        self.label_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup OpenCV window
        self.window_name = "Shrimp Annotation Correction Tool"
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        
        logger.info(f"Annotation tool initialized: image_dir={self.image_dir}, label_dir={self.label_dir}")
    
    def load_image(self, image_path: str) -> bool:
        """
        Load an image and its corresponding labels.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            True if image loaded successfully, False otherwise
        """
        try:
            self.current_image_path = Path(image_path)
            
            if not self.current_image_path.exists():
                logger.error(f"Image not found: {image_path}")
                return False
            
            # Load image
            self.current_image = cv2.imread(str(self.current_image_path))
            if self.current_image is None:
                logger.error(f"Failed to load image: {image_path}")
                return False
            
            # Load existing labels
            self._load_labels()
            
            logger.info(f"Loaded image: {self.current_image_path.name} with {len(self.current_labels)} labels")
            return True
            
        except Exception as e:
            logger.error(f"Error loading image {image_path}: {e}")
            return False
    
    def _load_labels(self) -> None:
        """Load YOLO format labels for the current image."""
        if self.current_image_path is None:
            return
        
        # Find corresponding label file
        label_file = self.label_dir / f"{self.current_image_path.stem}.txt"
        
        self.auto_labels = []
        self.manual_labels = []
        self.current_labels = []
        
        if label_file.exists():
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            # Assume first load is auto-generated
                            bbox = BoundingBox(x_center, y_center, width, height, class_id)
                            self.auto_labels.append(bbox)
                            self.current_labels.append(bbox)
                
                logger.info(f"Loaded {len(self.auto_labels)} auto-generated labels from {label_file}")
            except Exception as e:
                logger.error(f"Error loading labels from {label_file}: {e}")
        else:
            logger.info(f"No existing labels found for {self.current_image_path.name}")
    
    def _save_labels(self) -> bool:
        """Save current labels to YOLO format file."""
        if self.current_image_path is None:
            return False
        
        try:
            label_file = self.label_dir / f"{self.current_image_path.stem}.txt"
            
            with open(label_file, 'w') as f:
                for bbox in self.current_labels:
                    line = f"{bbox.class_id} {bbox.x_center:.6f} {bbox.y_center:.6f} {bbox.width:.6f} {bbox.height:.6f}\n"
                    f.write(line)
            
            logger.info(f"Saved {len(self.current_labels)} labels to {label_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving labels: {e}")
            return False
    
    def display_annotations(self) -> None:
        """Display the current image with annotations."""
        if self.current_image is None:
            logger.warning("No image loaded to display")
            return
        
        # Create a copy for drawing
        display_image = self.current_image.copy()
        height, width = display_image.shape[:2]
        
        # Draw auto-generated boxes (blue)
        for i, bbox in enumerate(self.auto_labels):
            x1, y1, x2, y2 = self._bbox_to_coords(bbox, width, height)
            cv2.rectangle(display_image, (x1, y1), (x2, y2), self.auto_box_color, self.thickness)
            cv2.putText(display_image, f"A-{i}", (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.auto_box_color, 1)
        
        # Draw manual boxes (green)
        for i, bbox in enumerate(self.manual_labels):
            x1, y1, x2, y2 = self._bbox_to_coords(bbox, width, height)
            color = (0, 0, 255) if i == self.selected_box_index else self.box_color
            cv2.rectangle(display_image, (x1, y1), (x2, y2), color, self.thickness + 1 if i == self.selected_box_index else self.thickness)
            cv2.putText(display_image, f"M-{i}", (x1, y2+15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.box_color, 1)
        
        # Draw current drawing rectangle
        if self.drawing:
            cv2.rectangle(display_image, self.start_point, self.end_point, (255, 255, 255), 1)
            cv2.putText(display_image, "Drawing box...", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Add instructions
        self._add_instructions(display_image)
        
        cv2.imshow(self.window_name, display_image)
    
    def _bbox_to_coords(self, bbox: BoundingBox, img_width: int, img_height: int) -> Tuple[int, int, int, int]:
        """Convert YOLO format bounding box to pixel coordinates."""
        x_center_px = int(bbox.x_center * img_width)
        y_center_px = int(bbox.y_center * img_height)
        width_px = int(bbox.width * img_width)
        height_px = int(bbox.height * img_height)
        
        x1 = max(0, x_center_px - width_px // 2)
        y1 = max(0, y_center_px - height_px // 2)
        x2 = min(img_width, x_center_px + width_px // 2)
        y2 = min(img_height, y_center_px + height_px // 2)
        
        return x1, y1, x2, y2
    
    def _coords_to_bbox(self, x1: int, y1: int, x2: int, y2: int, img_width: int, img_height: int) -> BoundingBox:
        """Convert pixel coordinates to YOLO format bounding box."""
        width_px = x2 - x1
        height_px = y2 - y1
        x_center_px = x1 + width_px // 2
        y_center_px = y1 + height_px // 2
        
        x_center = x_center_px / img_width
        y_center = y_center_px / img_height
        width = width_px / img_width
        height = height_px / img_height
        
        return BoundingBox(x_center, y_center, width, height, class_id=0)
    
    def _add_instructions(self, image: np.ndarray) -> None:
        """Add usage instructions to the image."""
        instructions = [
            "Instructions:",
            "Left Click: Start drawing box",
            "Release: Add box",
            "Right Click: Delete nearest box",
            "S: Save labels",
            "C: Clear all manual boxes",
            "Q: Quit"
        ]
        
        height, width = image.shape[:2]
        y_offset = 30
        for i, instruction in enumerate(instructions):
            cv2.putText(image, instruction, (width - 200, y_offset + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def add_box(self, x1: int, y1: int, x2: int, y2: int) -> None:
        """
        Add a new bounding box manually.
        
        Args:
            x1, y1: Top-left corner coordinates
            x2, y2: Bottom-right corner coordinates
        """
        if self.current_image is None:
            return
        
        height, width = self.current_image.shape[:2]
        bbox = self._coords_to_bbox(x1, y1, x2, y2, width, height)
        self.manual_labels.append(bbox)
        self.current_labels.append(bbox)
        self._save_labels()
        logger.info(f"Added manual box: {len(self.manual_labels)} total manual boxes")
    
    def delete_box(self, x: int, y: int) -> bool:
        """
        Delete the nearest bounding box to the given coordinates.
        
        Args:
            x, y: Click coordinates
            
        Returns:
            True if a box was deleted, False otherwise
        """
        if not self.current_labels:
            return False
        
        height, width = self.current_image.shape[:2]
        min_distance = float('inf')
        delete_index = -1
        
        # Find the nearest box
        for i, bbox in enumerate(self.current_labels):
            x1, y1, x2, y2 = self._bbox_to_coords(bbox, width, height)
            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2
            
            distance = ((x - center_x) ** 2 + (y - center_y) ** 2) ** 0.5
            if distance < min_distance:
                min_distance = distance
                delete_index = i
        
        # Delete if within reasonable distance (e.g., 100 pixels)
        if min_distance < 100 and delete_index >= 0:
            deleted_box = self.current_labels.pop(delete_index)
            if deleted_box in self.manual_labels:
                self.manual_labels.remove(deleted_box)
            elif deleted_box in self.auto_labels:
                self.auto_labels.remove(deleted_box)
            
            self._save_labels()
            logger.info(f"Deleted box {delete_index}: {len(self.current_labels)} remaining")
            return True
        
        return False
    
    def clear_manual_boxes(self) -> None:
        """Clear all manually added boxes."""
        self.manual_labels.clear()
        self.current_labels = self.auto_labels.copy()
        self._save_labels()
        logger.info("Cleared all manual boxes")
    
    def _mouse_callback(self, event, x, y, flags, param) -> None:
        """Handle mouse events for drawing and selecting boxes."""
        if self.current_image is None:
            return
        
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
            self.end_point = (x, y)
            self.selected_box_index = None
        
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.end_point = (x, y)
                self.display_annotations()
        
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.drawing = False
                # Ensure proper rectangle coordinates
                x1, y1 = min(self.start_point[0], self.end_point[0]), min(self.start_point[1], self.end_point[1])
                x2, y2 = max(self.start_point[0], self.end_point[0]), max(self.start_point[1], self.end_point[1])
                
                # Only add if rectangle is large enough
                if (x2 - x1) > 10 and (y2 - y1) > 10:
                    self.add_box(x1, y1, x2, y2)
                
                self.display_annotations()
        
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Delete nearest box
            if self.delete_box(x, y):
                self.display_annotations()
    
    def run_interactive(self, image_path: str) -> None:
        """
        Run the interactive annotation correction tool.
        
        Args:
            image_path: Path to the image to annotate
        """
        if not self.load_image(image_path):
            logger.error(f"Failed to load image: {image_path}")
            return
        
        self.display_annotations()
        
        logger.info("Starting interactive annotation tool. Press 'q' to quit.")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('s'):
                if self._save_labels():
                    logger.info("Labels saved successfully")
                else:
                    logger.error("Failed to save labels")
            elif key == ord('c'):
                self.clear_manual_boxes()
                self.display_annotations()
            elif key == ord('h'):
                logger.info("Help: L-click draw, R-click delete, S-save, C-clear, Q-quit")
        
        cv2.destroyAllWindows()
        logger.info("Annotation tool closed")
    
    def batch_correct_directory(self, directory: str) -> None:
        """
        Process all images in a directory for annotation correction.
        
        Args:
            directory: Directory containing images to process
        """
        image_dir = Path(directory)
        if not image_dir.exists():
            logger.error(f"Directory not found: {directory}")
            return
        
        image_files = list(image_dir.glob("*"))
        image_files = [f for f in image_files if f.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
        
        if not image_files:
            logger.info(f"No image files found in {directory}")
            return
        
        logger.info(f"Found {len(image_files)} images to process")
        
        for i, image_file in enumerate(image_files):
            logger.info(f"Processing image {i+1}/{len(image_files)}: {image_file.name}")
            
            self.run_interactive(str(image_file))
            
            # Ask user if they want to continue
            if i < len(image_files) - 1:
                response = input("Continue to next image? (y/n): ").lower().strip()
                if response != 'y':
                    break
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current annotation session."""
        if self.current_image is None:
            return {"error": "No image loaded"}
        
        return {
            "image_name": self.current_image_path.name if self.current_image_path else None,
            "total_boxes": len(self.current_labels),
            "auto_boxes": len(self.auto_labels),
            "manual_boxes": len(self.manual_labels),
            "image_dimensions": f"{self.current_image.shape[1]}x{self.current_image.shape[0]}" if self.current_image is not None else None
        }


def create_annotation_tool_from_config(config: Dict[str, Any]) -> AnnotationCorrectionTool:
    """
    Create annotation tool from configuration.
    
    Args:
        config: Configuration dictionary with tool settings
        
    Returns:
        Configured AnnotationCorrectionTool instance
    """
    tool_config = config.get('annotation_tool', {})
    
    return AnnotationCorrectionTool(
        image_dir=tool_config.get('image_dir', './data/images'),
        label_dir=tool_config.get('label_dir', './data/labels'),
        class_names=tool_config.get('class_names', ['shrimp']),
        box_color=tuple(tool_config.get('box_color', [0, 255, 0])),
        auto_box_color=tuple(tool_config.get('auto_box_color', [255, 0, 0])),
        thickness=tool_config.get('thickness', 2)
    )


def correct_single_image(image_path: str, label_dir: str = "./data/labels") -> None:
    """
    Convenience function to correct annotations for a single image.
    
    Args:
        image_path: Path to the image file
        label_dir: Directory to save labels
    """
    tool = AnnotationCorrectionTool(
        image_dir=str(Path(image_path).parent),
        label_dir=label_dir
    )
    tool.run_interactive(image_path)


def correct_batch_directory(image_dir: str, label_dir: str = "./data/labels") -> None:
    """
    Convenience function to correct annotations for all images in a directory.
    
    Args:
        image_dir: Directory containing images
        label_dir: Directory to save labels
    """
    tool = AnnotationCorrectionTool(
        image_dir=image_dir,
        label_dir=label_dir
    )
    tool.batch_correct_directory(image_dir)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Shrimp Annotation Correction Tool")
    parser.add_argument("--image", type=str, help="Single image to correct")
    parser.add_argument("--directory", type=str, help="Directory of images to correct")
    parser.add_argument("--label-dir", type=str, default="./data/labels", help="Label directory")
    parser.add_argument("--image-dir", type=str, help="Image directory (for batch processing)")
    
    args = parser.parse_args()
    
    if args.image:
        correct_single_image(args.image, args.label_dir)
    elif args.directory:
        correct_batch_directory(args.directory, args.label_dir)
    else:
        print("Please specify either --image or --directory")
        print("Usage examples:")
        print("  python annotation_correction_tool.py --image ./data/images/shrimp1.jpg")
        print("  python annotation_correction_tool.py --directory ./data/images")