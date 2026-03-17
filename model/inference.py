"""
Shrimp Detection Inference Engine using YOLOv8.

This module provides a production-ready inference engine for detecting shrimp larvae
in images using the Ultralytics YOLOv8 library. It supports batch inference, GPU
acceleration, confidence filtering, and Non-Maximum Suppression (NMS).
"""

import time
import logging
import threading
from typing import List, Dict, Any, Optional, Union, Tuple
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
import cv2

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError(
        "Ultralytics YOLOv8 is required for shrimp detection. "
        "Install it with: pip install ultralytics"
    )

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:
    """Data class representing a single detection."""
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    class_id: int
    class_name: str = "shrimp"


@dataclass
class InferenceResult:
    """Data class representing inference results for a batch."""
    detections: List[List[DetectionResult]]
    inference_time: float
    total_detections: int
    average_confidence: float


class ShrimpDetectionModel:
    """
    Production-ready shrimp detection model using YOLOv8.
    
    Features:
    - GPU acceleration support
    - Batch inference optimization
    - Confidence threshold filtering
    - Non-Maximum Suppression (NMS)
    - Thread-safe operations
    - Comprehensive logging
    """
    
    def __init__(
        self,
        model_path: Union[str, Path],
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
        batch_size: int = 16,
        half_precision: bool = True
    ):
        """
        Initialize the shrimp detection model.
        
        Args:
            model_path: Path to YOLOv8 model weights.
            confidence_threshold: Minimum confidence for detections.
            iou_threshold: IoU threshold for NMS.
            device: Device for inference ('cpu', 'cuda', or None for auto-detect).
            batch_size: Batch size for inference.
            half_precision: Use half-precision (FP16) for faster inference.
        """
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.batch_size = batch_size
        self.half_precision = half_precision
        
        # Device selection
        if device is None:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        # Model initialization
        self.model: Optional[YOLO] = None
        self._model_loaded = False
        self._lock = threading.RLock()  # Reentrant lock for thread safety
        
        # Model metadata
        self.model_info: Dict[str, Any] = {}
        
        logger.info(
            f"ShrimpDetectionModel initialized: "
            f"model_path={self.model_path}, "
            f"device={self.device}, "
            f"confidence_threshold={self.confidence_threshold}, "
            f"iou_threshold={self.iou_threshold}"
        )
    
    def load_model(self) -> bool:
        """
        Load the YOLOv8 model with optimizations.
        
        Returns:
            True if model loaded successfully, False otherwise.
        """
        with self._lock:
            if self._model_loaded and self.model is not None:
                logger.info("Model already loaded, skipping reload")
                return True
            
            try:
                start_time = time.time()
                
                # Load model
                logger.info(f"Loading YOLOv8 model from {self.model_path}")
                self.model = YOLO(str(self.model_path))
                
                # Configure model for inference
                self.model.conf = self.confidence_threshold
                self.model.iou = self.iou_threshold
                
                # Set device
                if self.device == 'cuda' and torch.cuda.is_available():
                    self.model.to('cuda')
                    logger.info("Model moved to CUDA device")
                    
                    # Enable half precision if requested and supported
                    if self.half_precision and torch.cuda.is_available():
                        self.model.half()
                        logger.info("Enabled half-precision (FP16) inference")
                else:
                    self.model.to('cpu')
                    logger.info("Model using CPU device")
                
                # Warm up model
                self._warmup_model()
                
                # Get model information
                self._extract_model_info()
                
                load_time = time.time() - start_time
                logger.info(
                    f"Model loaded successfully in {load_time:.2f}s. "
                    f"Model info: {self.model_info}"
                )
                
                self._model_loaded = True
                return True
                
            except Exception as e:
                logger.error(f"Failed to load model: {e}")
                self._model_loaded = False
                return False
    
    def _warmup_model(self, warmup_images: int = 2) -> None:
        """
        Warm up the model with dummy inference to optimize performance.
        
        Args:
            warmup_images: Number of dummy images for warmup.
        """
        try:
            # Create dummy images for warmup
            dummy_images = [np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8) 
                          for _ in range(warmup_images)]
            
            logger.info(f"Warming up model with {warmup_images} dummy images")
            _ = self.model.predict(
                dummy_images,
                verbose=False,
                device=self.device
            )
            logger.info("Model warmup completed")
            
        except Exception as e:
            logger.warning(f"Model warmup failed: {e}")
    
    def _extract_model_info(self) -> None:
        """Extract and store model information."""
        if self.model is None:
            return
        
        try:
            # Get model information
            self.model_info = {
                'model_type': 'YOLOv8',
                'model_size': self.model_path.stat().st_size / (1024 * 1024),  # MB
                'device': self.device,
                'half_precision': self.half_precision,
                'confidence_threshold': self.confidence_threshold,
                'iou_threshold': self.iou_threshold,
                'num_classes': len(self.model.names) if hasattr(self.model, 'names') else 0,
                'class_names': self.model.names if hasattr(self.model, 'names') else {}
            }
            
            logger.debug(f"Model info: {self.model_info}")
            
        except Exception as e:
            logger.warning(f"Failed to extract model info: {e}")
    
    def predict(
        self, 
        images: Union[List[np.ndarray], np.ndarray], 
        return_format: str = 'dict'
    ) -> Union[List[List[DetectionResult]], InferenceResult]:
        """
        Perform shrimp detection on input images.
        
        Args:
            images: List of numpy arrays (H, W, C) or single numpy array.
            return_format: Output format ('dict' or 'dataclass').
            
        Returns:
            Detection results in specified format.
        """
        if not self._model_loaded or self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        if isinstance(images, np.ndarray):
            images = [images]
        
        if not images:
            logger.warning("Empty image list provided")
            return [] if return_format == 'dict' else InferenceResult([], 0.0, 0, 0.0)
        
        start_time = time.time()
        
        try:
            # Perform batch inference
            results = self.model.predict(
                images,
                verbose=False,
                device=self.device,
                half=self.half_precision if self.device == 'cuda' else False
            )
            
            # Process results
            detections = []
            total_detections = 0
            confidence_sum = 0.0
            
            for i, result in enumerate(results):
                frame_detections = []
                
                if hasattr(result, 'boxes') and result.boxes is not None:
                    boxes = result.boxes
                    
                    for box in boxes:
                        # Extract box coordinates
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        
                        # Apply confidence threshold (already applied by model, but double-check)
                        if confidence >= self.confidence_threshold:
                            class_name = self.model.names[class_id] if hasattr(self.model, 'names') else "shrimp"
                            
                            detection = DetectionResult(
                                x1=x1, y1=y1, x2=x2, y2=y2,
                                confidence=confidence,
                                class_id=class_id,
                                class_name=class_name
                            )
                            
                            frame_detections.append(detection)
                            total_detections += 1
                            confidence_sum += confidence
                
                detections.append(frame_detections)
                
                # Log per-frame statistics
                logger.debug(
                    f"Frame {i+1}: {len(frame_detections)} detections, "
                    f"avg confidence: {np.mean([d.confidence for d in frame_detections]) if frame_detections else 0:.3f}"
                )
            
            inference_time = time.time() - start_time
            avg_confidence = confidence_sum / total_detections if total_detections > 0 else 0.0
            
            # Log batch statistics
            logger.info(
                f"Inference completed: {len(images)} images in {inference_time:.3f}s "
                f"({inference_time/len(images)*1000:.1f}ms per image), "
                f"total detections: {total_detections}, "
                f"avg confidence: {avg_confidence:.3f}"
            )
            
            if return_format == 'dict':
                return self._format_detections_dict(detections)
            else:
                return InferenceResult(
                    detections=detections,
                    inference_time=inference_time,
                    total_detections=total_detections,
                    average_confidence=avg_confidence
                )
                
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            raise RuntimeError(f"Inference error: {e}")
    
    def _format_detections_dict(
        self, 
        detections: List[List[DetectionResult]]
    ) -> List[List[Dict[str, Any]]]:
        """
        Format detections as dictionaries for API compatibility.
        
        Args:
            detections: List of detection results.
            
        Returns:
            Formatted detections as dictionaries.
        """
        formatted_detections = []
        
        for frame_detections in detections:
            frame_dict_list = []
            for detection in frame_detections:
                detection_dict = {
                    'bounding_box': {
                        'x1': detection.x1,
                        'y1': detection.y1,
                        'x2': detection.x2,
                        'y2': detection.y2
                    },
                    'confidence_score': detection.confidence,
                    'class_id': detection.class_id,
                    'class_name': detection.class_name
                }
                frame_dict_list.append(detection_dict)
            formatted_detections.append(frame_dict_list)
        
        return formatted_detections
    
    def predict_single(
        self, 
        image: np.ndarray, 
        return_format: str = 'dict'
    ) -> Union[List[DetectionResult], Dict[str, Any]]:
        """
        Perform detection on a single image.
        
        Args:
            image: Single numpy array (H, W, C).
            return_format: Output format.
            
        Returns:
            Detection results for single image.
        """
        results = self.predict([image], return_format=return_format)
        return results[0] if results else []
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information and configuration."""
        return self.model_info.copy()
    
    def set_confidence_threshold(self, threshold: float) -> None:
        """
        Update confidence threshold.
        
        Args:
            threshold: New confidence threshold.
        """
        if 0.0 <= threshold <= 1.0:
            self.confidence_threshold = threshold
            if self.model is not None:
                self.model.conf = threshold
            logger.info(f"Confidence threshold updated to {threshold}")
        else:
            raise ValueError("Confidence threshold must be between 0.0 and 1.0")
    
    def set_iou_threshold(self, threshold: float) -> None:
        """
        Update IoU threshold for NMS.
        
        Args:
            threshold: New IoU threshold.
        """
        if 0.0 <= threshold <= 1.0:
            self.iou_threshold = threshold
            if self.model is not None:
                self.model.iou = threshold
            logger.info(f"IoU threshold updated to {threshold}")
        else:
            raise ValueError("IoU threshold must be between 0.0 and 1.0")
    
    def unload_model(self) -> None:
        """Unload the model and free memory."""
        with self._lock:
            if self.model is not None:
                del self.model
                self.model = None
                self._model_loaded = False
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                logger.info("Model unloaded and memory freed")
    
    def __enter__(self):
        """Context manager entry."""
        self.load_model()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.unload_model()


def create_shrimp_detector_from_config(config: Dict[str, Any]) -> ShrimpDetectionModel:
    """
    Create shrimp detection model from configuration.
    
    Args:
        config: Configuration dictionary with model settings.
        
    Returns:
        Configured ShrimpDetectionModel instance.
    """
    model_config = config.get('model', {})
    
    return ShrimpDetectionModel(
        model_path=model_config.get('weights_path', 'yolov8n.pt'),
        confidence_threshold=model_config.get('confidence_threshold', 0.5),
        iou_threshold=model_config.get('nms_threshold', 0.45),
        device=config.get('system', {}).get('device', 'auto'),
        batch_size=config.get('system', {}).get('batch_size', 16),
        half_precision=config.get('system', {}).get('half_precision', True)
    )


def detect_shrimp_batch(
    images: List[np.ndarray],
    model_path: Union[str, Path],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    device: Optional[str] = None
) -> List[List[DetectionResult]]:
    """
    Convenience function for batch shrimp detection.
    
    Args:
        images: List of input images.
        model_path: Path to YOLOv8 model.
        confidence_threshold: Confidence threshold.
        iou_threshold: IoU threshold for NMS.
        device: Device for inference.
        
    Returns:
        List of detection results for each image.
    """
    detector = ShrimpDetectionModel(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device
    )
    
    with detector:
        return detector.predict(images, return_format='dataclass').detections


def detect_shrimp_single(
    image: np.ndarray,
    model_path: Union[str, Path],
    confidence_threshold: float = 0.5,
    iou_threshold: float = 0.45,
    device: Optional[str] = None
) -> List[DetectionResult]:
    """
    Convenience function for single image shrimp detection.
    
    Args:
        image: Input image.
        model_path: Path to YOLOv8 model.
        confidence_threshold: Confidence threshold.
        iou_threshold: IoU threshold for NMS.
        device: Device for inference.
        
    Returns:
        Detection results for the image.
    """
    detector = ShrimpDetectionModel(
        model_path=model_path,
        confidence_threshold=confidence_threshold,
        iou_threshold=iou_threshold,
        device=device
    )
    
    with detector:
        return detector.predict_single(image, return_format='dataclass')