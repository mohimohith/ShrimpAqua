"""
Shrimp Counting Pipeline Module.

This module provides the main pipeline that orchestrates all shrimp counting modules:
frame extraction, image preprocessing, detection, tracking, duplicate removal, and temporal averaging.
It provides a unified interface for processing videos and obtaining accurate shrimp counts.
"""

import logging
import time
import statistics
from pathlib import Path
from typing import Dict, Any, List, Optional, Union
from dataclasses import dataclass, field
from contextlib import contextmanager

import cv2
import numpy as np

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus

from preprocessing.frame_extractor import FrameExtractor
from preprocessing.image_preprocessor import ImagePreprocessor
from model.inference import ShrimpDetectionModel
from tracking.bytetrack_wrapper import ShrimpTracker
from counting.duplicate_removal import DuplicateRemover, DuplicateRemovalConfig
from counting.temporal_averaging import TemporalAverager, TemporalAveragingConfig
from monitoring import (
    metrics,
    track_video_processing,
    track_inference,
    track_job_completion,
    update_system_resource_metrics,
    update_gpu_resource_metrics
)

logger = get_logger(__name__)


@dataclass
class PipelineConfig:
    """Configuration for the shrimp counting pipeline."""
    # Frame extraction settings
    target_frames: int = 10
    frame_sampling_strategy: str = 'uniform'
    
    # Image preprocessing settings
    target_size: tuple = (640, 640)
    normalize: bool = True
    augment: bool = False
    
    # Detection settings
    model_path: str = "yolov8_shrimp.pt"
    confidence_threshold: float = 0.5
    iou_threshold: float = 0.5
    
    # Tracking settings
    track_buffer: int = 30
    match_threshold: float = 0.8
    
    # Duplicate removal settings
    minimum_track_length: int = 3
    minimum_average_confidence: float = 0.5
    max_frame_gap: int = 5
    
    # Temporal averaging settings
    averaging_window_size: int = 10
    averaging_method: str = 'median'
    minimum_frames_for_averaging: int = 3
    
    # Performance settings
    enable_performance_monitoring: bool = True
    max_processing_time_seconds: float = 2.0
    
    # Output settings
    enable_detailed_output: bool = True
    enable_frame_by_frame_logging: bool = False


class ShrimpCountingPipeline:
    """
    Complete shrimp counting pipeline.
    
    Orchestrates all modules:
    1. Frame extraction
    2. Image preprocessing
    3. YOLO shrimp detection
    4. ByteTrack shrimp tracking
    5. Duplicate shrimp removal
    6. Temporal averaging
    
    Features:
    - Unified interface for shrimp counting
    - Performance monitoring and optimization
    - Comprehensive error handling
    - Configurable processing pipeline
    - Detailed logging and statistics
    """
    
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        Initialize the shrimp counting pipeline.
        
        Args:
            config: Pipeline configuration
        """
        self.config = config or PipelineConfig()
        
        # Pipeline components
        self.frame_extractor: Optional[FrameExtractor] = None
        self.image_preprocessor: Optional[ImagePreprocessor] = None
        self.detection_model: Optional[ShrimpDetectionModel] = None
        self.tracker: Optional[ShrimpTracker] = None
        self.duplicate_remover: Optional[DuplicateRemover] = None
        self.temporal_averager: Optional[TemporalAverager] = None
        
        # Statistics
        self.pipeline_stats = {
            'total_processing_time': 0.0,
            'frame_extraction_time': 0.0,
            'preprocessing_time': 0.0,
            'detection_time': 0.0,
            'tracking_time': 0.0,
            'duplicate_removal_time': 0.0,
            'temporal_averaging_time': 0.0,
            'frames_processed': 0,
            'total_detections': 0,
            'unique_shrimp_count': 0,
            'component_initialization_time': 0.0
        }
        
        # Validation
        self._validate_config()
        
        logger.info(
            f"ShrimpCountingPipeline initialized with config: "
            f"target_frames={self.config.target_frames}, "
            f"model_path={self.config.model_path}, "
            f"confidence_threshold={self.config.confidence_threshold}, "
            f"max_processing_time={self.config.max_processing_time_seconds}s"
        )
    
    def _validate_config(self) -> None:
        """Validate pipeline configuration."""
        errors = []
        
        if self.config.target_frames < 1:
            errors.append("target_frames must be >= 1")
        
        if not (0.0 <= self.config.confidence_threshold <= 1.0):
            errors.append("confidence_threshold must be between 0.0 and 1.0")
        
        if not (0.0 <= self.config.iou_threshold <= 1.0):
            errors.append("iou_threshold must be between 0.0 and 1.0")
        
        if self.config.max_processing_time_seconds <= 0:
            errors.append("max_processing_time_seconds must be > 0")
        
        if self.config.averaging_method not in ['average', 'median']:
            errors.append("averaging_method must be 'average' or 'median'")
        
        if errors:
            raise ValueError(f"Invalid pipeline configuration: {'; '.join(errors)}")
    
    def initialize_components(self) -> bool:
        """
        Initialize all pipeline components.
        
        Returns:
            True if initialization successful, False otherwise
        """
        start_time = time.time()
        
        try:
            logger.info("Initializing pipeline components...")
            
            # 1. Initialize frame extractor
            self.frame_extractor = FrameExtractor(
                target_frames=self.config.target_frames,
                frame_sampling_strategy=self.config.frame_sampling_strategy
            )
            
            # 2. Initialize image preprocessor
            self.image_preprocessor = ImagePreprocessor(
                target_size=self.config.target_size,
                normalize=self.config.normalize,
                augment=self.config.augment
            )
            
            # 3. Initialize detection model
            self.detection_model = ShrimpDetectionModel(
                model_path=self.config.model_path,
                confidence_threshold=self.config.confidence_threshold,
                iou_threshold=self.config.iou_threshold
            )
            self.detection_model.load_model()
            
            # 4. Initialize tracker
            self.tracker = ShrimpTracker(
                track_buffer=self.config.track_buffer,
                match_threshold=self.config.match_threshold
            )
            self.tracker.initialize_tracker()
            
            # 5. Initialize duplicate remover
            duplicate_config = DuplicateRemovalConfig(
                minimum_track_length=self.config.minimum_track_length,
                minimum_average_confidence=self.config.minimum_average_confidence,
                max_frame_gap=self.config.max_frame_gap
            )
            self.duplicate_remover = DuplicateRemover(duplicate_config)
            
            # 6. Initialize temporal averager
            temporal_config = TemporalAveragingConfig(
                averaging_window_size=self.config.averaging_window_size,
                averaging_method=self.config.averaging_method,
                minimum_frames_for_averaging=self.config.minimum_frames_for_averaging
            )
            self.temporal_averager = TemporalAverager(temporal_config)
            
            initialization_time = time.time() - start_time
            self.pipeline_stats['component_initialization_time'] = initialization_time
            
            logger.info(f"Pipeline components initialized successfully in {initialization_time:.3f}s")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline components: {e}")
            self.cleanup()
            return False
    
    def count_shrimp(self, video_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Count shrimp in a video using the complete pipeline.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            Dictionary containing shrimp count and processing statistics
        """
        video_path = Path(video_path)
        video_resolution = "unknown"
        
        # Validate input
        if not video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        if not self._check_components_initialized():
            if not self.initialize_components():
                return self._create_error_result("Failed to initialize pipeline components")
        
        # Start pipeline processing with metrics tracking
        with track_job_completion("video_counting") as job_context:
            pipeline_start_time = time.time()
            logger.info(f"Starting shrimp counting pipeline for video: {video_path}")
            
            try:
                # 1. Extract frames with metrics tracking
                with track_video_processing("unknown", "frame_extraction", str(video_path)):
                    frame_extraction_start = time.time()
                    frames = self.frame_extractor.extract_frames(str(video_path))
                    self.pipeline_stats['frame_extraction_time'] = time.time() - frame_extraction_start
                    
                    if frames and len(frames) > 0:
                        video_resolution = f"{frames[0].shape[1]}x{frames[0].shape[0]}"
                
                if not frames:
                    return self._create_error_result("No frames extracted from video")
                
                logger.info(f"Extracted {len(frames)} frames in {self.pipeline_stats['frame_extraction_time']:.3f}s")
                
                # 2. Process frames through pipeline with metrics tracking
                frame_processing_start = time.time()
                frame_results = self._process_frames(frames, video_resolution)
                frame_processing_time = time.time() - frame_processing_start
                
                self.pipeline_stats['frames_processed'] = len(frames)
                self.pipeline_stats['total_detections'] = frame_results['total_detections']
                self.pipeline_stats['unique_shrimp_count'] = frame_results['unique_count']
                
                logger.info(f"Processed {len(frames)} frames in {frame_processing_time:.3f}s")
                logger.info(f"Total detections: {self.pipeline_stats['total_detections']}")
                logger.info(f"Unique shrimp count: {self.pipeline_stats['unique_shrimp_count']}")
                
                # 3. Calculate final results
                pipeline_total_time = time.time() - pipeline_start_time
                self.pipeline_stats['total_processing_time'] = pipeline_total_time
                
                # Update system metrics
                update_system_resource_metrics()
                update_gpu_resource_metrics()
                
                # Create result
                result = {
                    'shrimp_count': self.pipeline_stats['unique_shrimp_count'],
                    'frames_processed': self.pipeline_stats['frames_processed'],
                    'processing_time_seconds': pipeline_total_time,
                    'success': True,
                    'video_path': str(video_path)
                }
                
                # Add detailed output if enabled
                if self.config.enable_detailed_output:
                    result.update({
                        'statistics': self._get_pipeline_statistics(),
                        'performance': self._get_performance_metrics(),
                        'component_times': {
                            'frame_extraction': self.pipeline_stats['frame_extraction_time'],
                            'preprocessing': self.pipeline_stats['preprocessing_time'],
                            'detection': self.pipeline_stats['detection_time'],
                            'tracking': self.pipeline_stats['tracking_time'],
                            'duplicate_removal': self.pipeline_stats['duplicate_removal_time'],
                            'temporal_averaging': self.pipeline_stats['temporal_averaging_time'],
                            'component_initialization': self.pipeline_stats['component_initialization_time']
                        }
                    })
                
                # Log completion
                logger.info(
                    f"Pipeline completed successfully in {pipeline_total_time:.3f}s. "
                    f"Shrimp count: {result['shrimp_count']}, "
                    f"Frames: {result['frames_processed']}"
                )
                
                # Check performance requirements
                if pipeline_total_time > self.config.max_processing_time_seconds:
                    logger.warning(
                        f"Processing time {pipeline_total_time:.3f}s exceeds "
                        f"maximum allowed {self.config.max_processing_time_seconds}s"
                    )
                
                return result
                
            except Exception as e:
                logger.error(f"Pipeline processing failed: {e}")
                return self._create_error_result(str(e))
    
    def _process_frames(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Process frames through the complete pipeline.
        
        Args:
            frames: List of extracted frames
            
        Returns:
            Dictionary containing processing results
        """
        frame_results = {
            'total_detections': 0,
            'unique_count': 0,
            'frame_statistics': []
        }
        
        # Process each frame
        for frame_id, frame in enumerate(frames):
            frame_start_time = time.time()
            
            try:
                # 1. Preprocess frame
                preprocessing_start = time.time()
                preprocessed_frame = self.image_preprocessor.preprocess_frame(frame)
                self.pipeline_stats['preprocessing_time'] += time.time() - preprocessing_start
                
                # 2. Detect shrimp
                detection_start = time.time()
                detections = self.detection_model.predict_single(
                    preprocessed_frame, 
                    return_format='dict'
                )
                self.pipeline_stats['detection_time'] += time.time() - detection_start
                
                frame_detections = len(detections)
                frame_results['total_detections'] += frame_detections
                
                # 3. Track shrimp
                tracking_start = time.time()
                tracks = self.tracker.update_tracks(detections, frame_id)
                self.pipeline_stats['tracking_time'] += time.time() - tracking_start
                
                # 4. Remove duplicates
                duplicate_removal_start = time.time()
                self.duplicate_remover.update_tracks(tracks, frame_id)
                self.pipeline_stats['duplicate_removal_time'] += time.time() - duplicate_removal_start
                
                # 5. Get unique count for this frame
                unique_count = self.duplicate_remover.get_unique_count()
                
                # 6. Add to temporal averaging
                temporal_start = time.time()
                self.temporal_averager.add_frame_count(unique_count)
                self.pipeline_stats['temporal_averaging_time'] += time.time() - temporal_start
                
                # Log frame processing if enabled
                if self.config.enable_frame_by_frame_logging:
                    logger.debug(
                        f"Frame {frame_id}: detections={frame_detections}, "
                        f"unique={unique_count}, processing_time={time.time()-frame_start_time:.3f}s"
                    )
                
                # Store frame statistics
                frame_results['frame_statistics'].append({
                    'frame_id': frame_id,
                    'detections': frame_detections,
                    'unique_count': unique_count,
                    'processing_time': time.time() - frame_start_time
                })
                
            except Exception as e:
                logger.error(f"Error processing frame {frame_id}: {e}")
                continue
        
        # Get final stabilized count
        final_count = self.temporal_averager.get_stabilized_count()
        frame_results['unique_count'] = int(final_count) if final_count is not None else 0
        
        return frame_results
    
    def _check_components_initialized(self) -> bool:
        """Check if all pipeline components are initialized."""
        required_components = [
            self.frame_extractor,
            self.image_preprocessor,
            self.detection_model,
            self.tracker,
            self.duplicate_remover,
            self.temporal_averager
        ]
        return all(component is not None for component in required_components)
    
    def _create_error_result(self, error_message: str) -> Dict[str, Any]:
        """Create error result dictionary."""
        return {
            'shrimp_count': 0,
            'frames_processed': 0,
            'processing_time_seconds': 0.0,
            'success': False,
            'error': error_message,
            'statistics': self._get_pipeline_statistics()
        }
    
    def _get_pipeline_statistics(self) -> Dict[str, Any]:
        """Get comprehensive pipeline statistics."""
        stats = self.pipeline_stats.copy()
        
        # Add component-specific statistics
        if self.detection_model:
            detection_stats = self.detection_model.get_statistics()
            stats['detection'] = detection_stats
        
        if self.tracker:
            tracking_stats = self.tracker.get_statistics()
            stats['tracking'] = tracking_stats
        
        if self.duplicate_remover:
            duplicate_stats = self.duplicate_remover.get_statistics()
            stats['duplicate_removal'] = duplicate_stats
        
        if self.temporal_averager:
            temporal_stats = self.temporal_averager.get_statistics()
            stats['temporal_averaging'] = temporal_stats
        
        return stats
    
    def _get_performance_metrics(self) -> Dict[str, Any]:
        """Get performance metrics for the pipeline."""
        total_time = self.pipeline_stats['total_processing_time']
        frames_processed = self.pipeline_stats['frames_processed']
        
        metrics = {
            'total_processing_time_seconds': total_time,
            'frames_per_second': frames_processed / total_time if total_time > 0 else 0,
            'time_per_frame': total_time / frames_processed if frames_processed > 0 else 0,
            'performance_requirement_met': total_time <= self.config.max_processing_time_seconds,
            'component_efficiency': {}
        }
        
        # Calculate component efficiency
        total_component_time = (
            self.pipeline_stats['frame_extraction_time'] +
            self.pipeline_stats['preprocessing_time'] +
            self.pipeline_stats['detection_time'] +
            self.pipeline_stats['tracking_time'] +
            self.pipeline_stats['duplicate_removal_time'] +
            self.pipeline_stats['temporal_averaging_time']
        )
        
        if total_component_time > 0:
            metrics['component_efficiency'] = {
                'frame_extraction': self.pipeline_stats['frame_extraction_time'] / total_component_time,
                'preprocessing': self.pipeline_stats['preprocessing_time'] / total_component_time,
                'detection': self.pipeline_stats['detection_time'] / total_component_time,
                'tracking': self.pipeline_stats['tracking_time'] / total_component_time,
                'duplicate_removal': self.pipeline_stats['duplicate_removal_time'] / total_component_time,
                'temporal_averaging': self.pipeline_stats['temporal_averaging_time'] / total_component_time
            }
        
        return metrics
    
    def cleanup(self) -> None:
        """Clean up pipeline resources."""
        logger.info("Cleaning up pipeline resources...")
        
        try:
            # Clean up components
            if self.detection_model:
                self.detection_model.cleanup()
            
            if self.tracker:
                self.tracker.cleanup()
            
            if self.duplicate_remover:
                self.duplicate_remover.cleanup()
            
            if self.temporal_averager:
                self.temporal_averager.cleanup()
            
            # Reset statistics
            for key in self.pipeline_stats:
                self.pipeline_stats[key] = 0.0
            
            logger.info("Pipeline cleanup completed successfully")
            
        except Exception as e:
            logger.error(f"Error during pipeline cleanup: {e}")
    
    def reset(self) -> None:
        """Reset pipeline to initial state."""
        self.cleanup()
        
        # Reset components
        self.frame_extractor = None
        self.image_preprocessor = None
        self.detection_model = None
        self.tracker = None
        self.duplicate_remover = None
        self.temporal_averager = None
        
        logger.info("Pipeline reset to initial state")
    
    @contextmanager
    def processing_context(self):
        """Context manager for pipeline processing."""
        try:
            yield self
        finally:
            self.cleanup()
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """Get current pipeline status."""
        return {
            'components_initialized': self._check_components_initialized(),
            'frames_processed': self.pipeline_stats['frames_processed'],
            'total_detections': self.pipeline_stats['total_detections'],
            'unique_shrimp_count': self.pipeline_stats['unique_shrimp_count'],
            'total_processing_time': self.pipeline_stats['total_processing_time'],
            'config': {
                'target_frames': self.config.target_frames,
                'model_path': self.config.model_path,
                'confidence_threshold': self.config.confidence_threshold,
                'max_processing_time_seconds': self.config.max_processing_time_seconds
            }
        }


def create_pipeline_from_config(config_dict: Dict[str, Any]) -> ShrimpCountingPipeline:
    """
    Create shrimp counting pipeline from configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        
    Returns:
        Configured ShrimpCountingPipeline instance
    """
    pipeline_config = config_dict.get('pipeline', {})
    
    config = PipelineConfig(
        target_frames=pipeline_config.get('target_frames', 10),
        frame_sampling_strategy=pipeline_config.get('frame_sampling_strategy', 'uniform'),
        target_size=tuple(pipeline_config.get('target_size', [640, 640])),
        normalize=pipeline_config.get('normalize', True),
        augment=pipeline_config.get('augment', False),
        model_path=pipeline_config.get('model_path', 'yolov8_shrimp.pt'),
        confidence_threshold=pipeline_config.get('confidence_threshold', 0.5),
        iou_threshold=pipeline_config.get('iou_threshold', 0.5),
        track_buffer=pipeline_config.get('track_buffer', 30),
        match_threshold=pipeline_config.get('match_threshold', 0.8),
        minimum_track_length=pipeline_config.get('minimum_track_length', 3),
        minimum_average_confidence=pipeline_config.get('minimum_average_confidence', 0.5),
        max_frame_gap=pipeline_config.get('max_frame_gap', 5),
        averaging_window_size=pipeline_config.get('averaging_window_size', 10),
        averaging_method=pipeline_config.get('averaging_method', 'median'),
        minimum_frames_for_averaging=pipeline_config.get('minimum_frames_for_averaging', 3),
        enable_performance_monitoring=pipeline_config.get('enable_performance_monitoring', True),
        max_processing_time_seconds=pipeline_config.get('max_processing_time_seconds', 2.0),
        enable_detailed_output=pipeline_config.get('enable_detailed_output', True),
        enable_frame_by_frame_logging=pipeline_config.get('enable_frame_by_frame_logging', False)
    )
    
    return ShrimpCountingPipeline(config)


def count_shrimp_quick(video_path: Union[str, Path], model_path: str = "yolov8_shrimp.pt") -> Dict[str, Any]:
    """
    Quick shrimp counting function with default configuration.
    
    Args:
        video_path: Path to the video file
        model_path: Path to the detection model
        
    Returns:
        Dictionary containing shrimp count and basic statistics
    """
    config = PipelineConfig(
        target_frames=10,
        model_path=model_path,
        confidence_threshold=0.5,
        max_processing_time_seconds=2.0,
        enable_detailed_output=False
    )
    
    pipeline = ShrimpCountingPipeline(config)
    
    try:
        result = pipeline.count_shrimp(video_path)
        return result
    finally:
        pipeline.cleanup()