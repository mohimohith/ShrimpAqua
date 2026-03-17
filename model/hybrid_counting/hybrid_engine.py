#!/usr/bin/env python3
"""
Hybrid Shrimp Counting Engine.

This module implements a hybrid counting system that combines object detection (YOLOv8)
 with density estimation for improved accuracy in high-density scenarios.
"""

import logging
import time
import numpy as np
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, asdict
from pathlib import Path

from core.logging import get_logger
from core.config import config
from model.inference import ShrimpDetectionModel
from model.density_estimation import DensityCountingModel

logger = get_logger(__name__)


@dataclass
class HybridCountingResult:
    """Result from hybrid counting operation."""
    method_used: str  # 'detection' or 'density'
    count: float
    confidence: float = 1.0
    processing_time: float = 0.0
    detection_count: Optional[float] = None
    density_count: Optional[float] = None
    frame_analysis: Dict[str, Any] = None
    error: Optional[str] = None


class HybridCountingEngine:
    """
    Hybrid counting engine that combines object detection and density estimation.
    
    Features:
    - Automatic model selection based on scene density
    - Confidence-based decision making
    - Fallback mechanisms for robust counting
    - Performance optimization for different scenarios
    """
    
    def __init__(self, detection_model_path: str = "yolov8_shrimp.pt", 
                 density_model_path: Optional[str] = None,
                 device: str = 'auto',
                 density_threshold: float = 20.0,
                 overlap_threshold: float = 0.3,
                 confidence_threshold: float = 0.5):
        """
        Initialize the hybrid counting engine.
        
        Args:
            detection_model_path: Path to YOLOv8 detection model
            density_model_path: Path to density estimation model
            device: Device for inference ('auto', 'cpu', 'cuda')
            density_threshold: Threshold for switching to density estimation
            overlap_threshold: Threshold for detecting high overlap
            confidence_threshold: Minimum confidence for detection results
        """
        self.detection_model_path = detection_model_path
        self.density_model_path = density_model_path
        self.device = device
        self.density_threshold = density_threshold
        self.overlap_threshold = overlap_threshold
        self.confidence_threshold = confidence_threshold
        
        # Initialize models
        self.detection_model: Optional[ShrimpDetectionModel] = None
        self.density_model: Optional[DensityCountingModel] = None
        
        # Statistics
        self.stats = {
            'total_frames': 0,
            'detection_used': 0,
            'density_used': 0,
            'fallback_used': 0,
            'avg_processing_time': 0.0
        }
        
        logger.info(
            f"Initializing HybridCountingEngine with thresholds: "
            f"density={density_threshold}, overlap={overlap_threshold}, "
            f"confidence={confidence_threshold}"
        )
    
    def load_models(self) -> bool:
        """
        Load both detection and density models.
        
        Returns:
            True if both models loaded successfully, False otherwise
        """
        try:
            logger.info("Loading hybrid counting models...")
            
            # Load detection model
            logger.info("Loading YOLOv8 detection model...")
            self.detection_model = ShrimpDetectionModel(
                model_path=self.detection_model_path,
                confidence_threshold=self.confidence_threshold,
                iou_threshold=0.5,
                device=self.device
            )
            detection_success = self.detection_model.load_model()
            
            # Load density model
            logger.info("Loading density estimation model...")
            self.density_model = DensityCountingModel(
                model_path=self.density_model_path,
                device=self.device
            )
            density_success = self.density_model.load_model()
            
            if detection_success and density_success:
                logger.info("Both models loaded successfully")
                return True
            else:
                logger.error("Failed to load one or both models")
                if not detection_success:
                    logger.error("Detection model failed to load")
                if not density_success:
                    logger.error("Density model failed to load")
                return False
                
        except Exception as e:
            logger.error(f"Error loading models: {e}")
            return False
    
    def analyze_frame_density(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Analyze frame to determine shrimp density and overlap.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            Dictionary with density analysis results
        """
        analysis = {
            'estimated_density': 0.0,
            'overlap_score': 0.0,
            'detection_count': 0,
            'high_density': False,
            'high_overlap': False
        }
        
        try:
            # Quick detection to estimate density
            if self.detection_model and self.detection_model.is_loaded:
                detections = self.detection_model.predict_single(
                    frame, 
                    return_format='list',
                    confidence_threshold=0.3  # Lower threshold for analysis
                )
                analysis['detection_count'] = len(detections)
                analysis['estimated_density'] = len(detections)
                
                # Calculate overlap score based on bounding box intersections
                if len(detections) > 1:
                    overlap_score = self._calculate_overlap_score(detections)
                    analysis['overlap_score'] = overlap_score
                    analysis['high_overlap'] = overlap_score > self.overlap_threshold
            
            # Determine if high density
            analysis['high_density'] = analysis['estimated_density'] > self.density_threshold
            
            logger.debug(f"Frame analysis: density={analysis['estimated_density']}, "
                        f"overlap={analysis['overlap_score']:.2f}, "
                        f"high_density={analysis['high_density']}, "
                        f"high_overlap={analysis['high_overlap']}")
            
        except Exception as e:
            logger.error(f"Error in frame density analysis: {e}")
            analysis['error'] = str(e)
        
        return analysis
    
    def _calculate_overlap_score(self, detections: List[Dict]) -> float:
        """
        Calculate overlap score based on bounding box intersections.
        
        Args:
            detections: List of detection dictionaries with bounding boxes
            
        Returns:
            Overlap score between 0 and 1
        """
        if len(detections) < 2:
            return 0.0
        
        total_overlap = 0.0
        pairs = 0
        
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                bbox1 = detections[i]['bbox']
                bbox2 = detections[j]['bbox']
                overlap = self._calculate_iou(bbox1, bbox2)
                total_overlap += overlap
                pairs += 1
        
        return total_overlap / pairs if pairs > 0 else 0.0
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        Calculate Intersection over Union between two bounding boxes.
        
        Args:
            bbox1: [x1, y1, x2, y2] coordinates
            bbox2: [x1, y1, x2, y2] coordinates
            
        Returns:
            IoU score between 0 and 1
        """
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def decide_model(self, frame: np.ndarray) -> str:
        """
        Decide which model to use for the given frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            'detection' or 'density'
        """
        analysis = self.analyze_frame_density(frame)
        
        # Decision logic
        if analysis.get('high_density', False) or analysis.get('high_overlap', False):
            return 'density'
        else:
            return 'detection'
    
    def run_hybrid_counting(self, frame: np.ndarray) -> HybridCountingResult:
        """
        Run hybrid counting on a single frame.
        
        Args:
            frame: Input frame as numpy array
            
        Returns:
            HybridCountingResult with counting information
        """
        start_time = time.time()
        self.stats['total_frames'] += 1
        
        try:
            # Decide which model to use
            method = self.decide_model(frame)
            frame_analysis = self.analyze_frame_density(frame)
            
            count = 0.0
            confidence = 1.0
            detection_count = None
            density_count = None
            
            if method == 'detection':
                self.stats['detection_used'] += 1
                if self.detection_model and self.detection_model.is_loaded:
                    detections = self.detection_model.predict_single(
                        frame, 
                        return_format='list'
                    )
                    detection_count = len(detections)
                    count = detection_count
                    confidence = self._calculate_detection_confidence(detections)
                else:
                    # Fallback to density if detection model not available
                    method = 'density'
                    logger.warning("Detection model not available, falling back to density estimation")
            
            if method == 'density':
                self.stats['density_used'] += 1
                if self.density_model and self.density_model.is_loaded:
                    density_map = self.density_model.predict_density_map(frame)
                    density_count = self.density_model.estimate_count_from_density(density_map)
                    count = density_count
                    confidence = 0.8  # Density estimation typically has lower confidence
                else:
                    # Fallback - use simple detection if density model not available
                    if self.detection_model and self.detection_model.is_loaded:
                        detections = self.detection_model.predict_single(
                            frame, 
                            return_format='list'
                        )
                        detection_count = len(detections)
                        count = detection_count
                        method = 'detection_fallback'
                        self.stats['fallback_used'] += 1
                        logger.warning("Density model not available, using detection as fallback")
                    else:
                        count = 0.0
                        method = 'no_model'
                        logger.error("No models available for counting")
            
            processing_time = time.time() - start_time
            
            result = HybridCountingResult(
                method_used=method,
                count=count,
                confidence=confidence,
                processing_time=processing_time,
                detection_count=detection_count,
                density_count=density_count,
                frame_analysis=frame_analysis
            )
            
            logger.debug(f"Hybrid counting result: method={method}, count={count:.2f}, "
                        f"time={processing_time:.3f}s, confidence={confidence:.2f}")
            
            return result
            
        except Exception as e:
            logger.error(f"Error in hybrid counting: {e}")
            processing_time = time.time() - start_time
            
            return HybridCountingResult(
                method_used='error',
                count=0.0,
                confidence=0.0,
                processing_time=processing_time,
                error=str(e)
            )
    
    def run_batch_counting(self, frames: List[np.ndarray]) -> List[HybridCountingResult]:
        """
        Run hybrid counting on a batch of frames.
        
        Args:
            frames: List of input frames
            
        Returns:
            List of HybridCountingResult objects
        """
        results = []
        total_time = 0.0
        
        for i, frame in enumerate(frames):
            result = self.run_hybrid_counting(frame)
            results.append(result)
            total_time += result.processing_time
            
            if i % 10 == 0:  # Log progress every 10 frames
                logger.info(f"Processed {i+1}/{len(frames)} frames")
        
        # Update average processing time
        if len(results) > 0:
            self.stats['avg_processing_time'] = total_time / len(results)
        
        logger.info(f"Batch processing completed: {len(frames)} frames in {total_time:.2f}s "
                   f"(avg: {self.stats['avg_processing_time']:.3f}s per frame)")
        
        return results
    
    def _calculate_detection_confidence(self, detections: List[Dict]) -> float:
        """
        Calculate confidence score for detection results.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            Confidence score between 0 and 1
        """
        if not detections:
            return 0.0
        
        # Average confidence of all detections
        total_confidence = sum(detection.get('confidence', 0.0) for detection in detections)
        avg_confidence = total_confidence / len(detections)
        
        # Adjust confidence based on detection count (more detections = higher confidence to a point)
        count_factor = min(len(detections) / 50.0, 1.0)  # Scale factor based on count
        
        return min(avg_confidence * (1.0 + count_factor * 0.2), 1.0)
    
    def get_engine_stats(self) -> Dict[str, Any]:
        """Get statistics about engine usage."""
        total_counted = self.stats['detection_used'] + self.stats['density_used']
        stats = self.stats.copy()
        
        if total_counted > 0:
            stats['detection_percentage'] = (self.stats['detection_used'] / total_counted) * 100
            stats['density_percentage'] = (self.stats['density_used'] / total_counted) * 100
        else:
            stats['detection_percentage'] = 0.0
            stats['density_percentage'] = 0.0
        
        return stats
    
    def cleanup(self):
        """Clean up engine resources."""
        logger.info("Cleaning up hybrid counting engine...")
        
        if self.detection_model:
            self.detection_model.cleanup()
            self.detection_model = None
        
        if self.density_model:
            self.density_model.cleanup()
            self.density_model = None
        
        logger.info("Hybrid counting engine cleaned up")


def create_hybrid_engine(detection_model_path: str = "yolov8_shrimp.pt",
                        density_model_path: Optional[str] = None,
                        device: str = 'auto',
                        density_threshold: float = 20.0,
                        overlap_threshold: float = 0.3) -> HybridCountingEngine:
    """
    Create and configure a hybrid counting engine.
    
    Args:
        detection_model_path: Path to YOLOv8 detection model
        density_model_path: Path to density estimation model
        device: Device for inference
        density_threshold: Threshold for switching to density estimation
        overlap_threshold: Threshold for detecting high overlap
        
    Returns:
        Configured HybridCountingEngine instance
    """
    engine = HybridCountingEngine(
        detection_model_path=detection_model_path,
        density_model_path=density_model_path,
        device=device,
        density_threshold=density_threshold,
        overlap_threshold=overlap_threshold
    )
    
    success = engine.load_models()
    if not success:
        logger.warning("Failed to load models, returning engine with unloaded models")
    
    return engine


if __name__ == "__main__":
    # Example usage
    import cv2
    
    # Create hybrid engine
    engine = create_hybrid_engine()
    
    if engine.detection_model and engine.density_model:
        # Load test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Run hybrid counting
        result = engine.run_hybrid_counting(test_image)
        
        print(f"Method used: {result.method_used}")
        print(f"Count: {result.count:.2f}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Processing time: {result.processing_time:.3f}s")
        
        # Get engine statistics
        stats = engine.get_engine_stats()
        print(f"\nEngine stats: {stats}")
    else:
        print("Failed to load models")