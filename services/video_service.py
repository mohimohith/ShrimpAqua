"""
Video Counting Service Module.

This module provides the VideoCountingService class, which serves as a high-level orchestrator
for the shrimp counting system. It provides a clean interface that accepts video files and returns
structured shrimp count results by internally calling the ShrimpCountingPipeline.
"""

import logging
import time
import os
import mimetypes
from pathlib import Path
from typing import Dict, Any, Optional, Union
from dataclasses import dataclass, field
from contextlib import contextmanager

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus

from counting.counting_pipeline import ShrimpCountingPipeline, PipelineConfig

logger = get_logger(__name__)


@dataclass
class VideoProcessingResult:
    """Result of video processing operation."""
    video_name: str
    shrimp_count: int
    frames_processed: int
    processing_time: float
    model_version: str
    success: bool
    error_message: Optional[str] = None
    video_path: Optional[str] = None
    pipeline_stats: Optional[Dict[str, Any]] = None
    performance_metrics: Optional[Dict[str, Any]] = None


@dataclass
class VideoCountingConfig:
    """Configuration for video counting service."""
    # Pipeline configuration
    target_frames: int = 10
    model_path: str = "yolov8_shrimp.pt"
    confidence_threshold: float = 0.5
    max_processing_time_seconds: float = 2.0
    
    # Video validation
    allowed_video_formats: tuple = ('.mp4', '.avi', '.mov', '.mkv', '.wmv')
    max_video_size_mb: int = 500
    
    # Service behavior
    enable_detailed_output: bool = True
    enable_performance_monitoring: bool = True
    cleanup_temp_files: bool = True
    
    # Model information
    model_version: str = "shrimp_yolov8_v1"


class VideoCountingService:
    """
    High-level video counting service for shrimp counting.
    
    Provides a clean interface that accepts video files and returns structured
    shrimp count results by internally calling the ShrimpCountingPipeline.
    
    Features:
    - Video input validation
    - Pipeline initialization and management
    - Comprehensive error handling
    - Performance monitoring and metrics
    - Structured result formatting
    """
    
    def __init__(self, config: Optional[VideoCountingConfig] = None):
        """
        Initialize the video counting service.
        
        Args:
            config: Video counting configuration
        """
        self.config = config or VideoCountingConfig()
        
        # Service state
        self._pipeline: Optional[ShrimpCountingPipeline] = None
        self._is_initialized: bool = False
        
        # Statistics
        self.service_stats = {
            'total_videos_processed': 0,
            'successful_processes': 0,
            'failed_processes': 0,
            'total_processing_time': 0.0,
            'average_processing_time': 0.0,
            'last_processing_time': 0.0
        }
        
        logger.info(
            f"VideoCountingService initialized with config: "
            f"target_frames={self.config.target_frames}, "
            f"model_path={self.config.model_path}, "
            f"confidence_threshold={self.config.confidence_threshold}, "
            f"max_processing_time={self.config.max_processing_time_seconds}s"
        )
    
    def process_video(self, video_path: Union[str, Path]) -> VideoProcessingResult:
        """
        Process a video file and return shrimp count results.
        
        Args:
            video_path: Path to the video file
            
        Returns:
            VideoProcessingResult containing shrimp count and processing information
        """
        video_path = Path(video_path)
        
        # Start timing
        start_time = time.time()
        
        # Log video processing start
        logger.info(f"Starting video processing for: {video_path}")
        
        try:
            # 1. Validate video input
            validation_result = self._validate_video_input(video_path)
            if not validation_result['valid']:
                return self._create_error_result(
                    video_path,
                    validation_result['error'],
                    start_time
                )
            
            # 2. Initialize counting pipeline
            if not self._initialize_pipeline():
                return self._create_error_result(
                    video_path,
                    "Failed to initialize counting pipeline",
                    start_time
                )
            
            # 3. Run shrimp counting
            pipeline_result = self._run_shrimp_counting(video_path)
            
            # 4. Capture processing metrics
            processing_time = time.time() - start_time
            
            # 5. Return structured result
            result = self._create_success_result(
                video_path,
                pipeline_result,
                processing_time
            )
            
            # Update service statistics
            self._update_service_stats(result, processing_time)
            
            # Log video processing completion
            logger.info(
                f"Video processing completed for {video_path.name}: "
                f"count={result.shrimp_count}, "
                f"time={result.processing_time:.3f}s, "
                f"success={result.success}"
            )
            
            return result
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(f"Unexpected error processing video {video_path}: {e}")
            
            return self._create_error_result(
                video_path,
                f"Unexpected error: {str(e)}",
                start_time
            )
    
    def _validate_video_input(self, video_path: Path) -> Dict[str, Any]:
        """Validate video input file."""
        try:
            # Check if file exists
            if not video_path.exists():
                return {'valid': False, 'error': f"Video file does not exist: {video_path}"}
            
            # Check if it's a file (not directory)
            if not video_path.is_file():
                return {'valid': False, 'error': f"Path is not a file: {video_path}"}
            
            # Check file extension
            if video_path.suffix.lower() not in self.config.allowed_video_formats:
                return {
                    'valid': False, 
                    'error': f"Unsupported video format: {video_path.suffix}. "
                           f"Supported formats: {self.config.allowed_video_formats}"
                }
            
            # Check file size
            file_size_mb = video_path.stat().st_size / (1024 * 1024)
            if file_size_mb > self.config.max_video_size_mb:
                return {
                    'valid': False,
                    'error': f"Video file too large: {file_size_mb:.1f}MB "
                           f"(max: {self.config.max_video_size_mb}MB)"
                }
            
            # Check if file is readable
            try:
                with open(video_path, 'rb') as f:
                    f.read(1)  # Try to read first byte
            except Exception as e:
                return {'valid': False, 'error': f"Cannot read video file: {e}"}
            
            # Additional validation: check if it's actually a video file
            mime_type, _ = mimetypes.guess_type(str(video_path))
            if mime_type is None or not mime_type.startswith('video/'):
                return {'valid': False, 'error': f"File does not appear to be a video: {mime_type}"}
            
            return {'valid': True, 'error': None}
            
        except Exception as e:
            return {'valid': False, 'error': f"Validation error: {str(e)}"}
    
    def _initialize_pipeline(self) -> bool:
        """Initialize the counting pipeline."""
        try:
            if self._is_initialized and self._pipeline is not None:
                return True
            
            # Create pipeline configuration
            pipeline_config = PipelineConfig(
                target_frames=self.config.target_frames,
                model_path=self.config.model_path,
                confidence_threshold=self.config.confidence_threshold,
                max_processing_time_seconds=self.config.max_processing_time_seconds,
                enable_detailed_output=self.config.enable_detailed_output,
                enable_performance_monitoring=self.config.enable_performance_monitoring
            )
            
            # Initialize pipeline
            self._pipeline = ShrimpCountingPipeline(pipeline_config)
            
            # Initialize components
            if not self._pipeline.initialize_components():
                logger.error("Failed to initialize pipeline components")
                return False
            
            self._is_initialized = True
            logger.info("Counting pipeline initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            return False
    
    def _run_shrimp_counting(self, video_path: Path) -> Dict[str, Any]:
        """Run shrimp counting using the pipeline."""
        try:
            if self._pipeline is None:
                raise Exception("Pipeline not initialized")
            
            # Run counting
            result = self._pipeline.count_shrimp(video_path)
            
            if not result.get('success', False):
                error_msg = result.get('error', 'Unknown error')
                raise Exception(f"Pipeline processing failed: {error_msg}")
            
            return result
            
        except Exception as e:
            logger.error(f"Shrimp counting failed: {e}")
            raise
    
    def _create_success_result(
        self, 
        video_path: Path, 
        pipeline_result: Dict[str, Any], 
        processing_time: float
    ) -> VideoProcessingResult:
        """Create successful processing result."""
        return VideoProcessingResult(
            video_name=video_path.name,
            shrimp_count=pipeline_result['shrimp_count'],
            frames_processed=pipeline_result['frames_processed'],
            processing_time=processing_time,
            model_version=self.config.model_version,
            success=True,
            video_path=str(video_path),
            pipeline_stats=pipeline_result.get('statistics'),
            performance_metrics=pipeline_result.get('performance')
        )
    
    def _create_error_result(
        self, 
        video_path: Path, 
        error_message: str, 
        start_time: float
    ) -> VideoProcessingResult:
        """Create error processing result."""
        processing_time = time.time() - start_time
        
        return VideoProcessingResult(
            video_name=video_path.name if video_path.exists() else "unknown",
            shrimp_count=0,
            frames_processed=0,
            processing_time=processing_time,
            model_version=self.config.model_version,
            success=False,
            error_message=error_message,
            video_path=str(video_path)
        )
    
    def _update_service_stats(self, result: VideoProcessingResult, processing_time: float) -> None:
        """Update service statistics."""
        self.service_stats['total_videos_processed'] += 1
        self.service_stats['total_processing_time'] += processing_time
        self.service_stats['last_processing_time'] = processing_time
        
        if result.success:
            self.service_stats['successful_processes'] += 1
        else:
            self.service_stats['failed_processes'] += 1
        
        # Calculate average processing time
        if self.service_stats['successful_processes'] > 0:
            self.service_stats['average_processing_time'] = (
                self.service_stats['total_processing_time'] / 
                self.service_stats['successful_processes']
            )
    
    def get_service_status(self) -> Dict[str, Any]:
        """Get current service status and statistics."""
        return {
            'initialized': self._is_initialized,
            'pipeline_active': self._pipeline is not None,
            'service_stats': self.service_stats.copy(),
            'configuration': {
                'target_frames': self.config.target_frames,
                'model_path': self.config.model_path,
                'confidence_threshold': self.config.confidence_threshold,
                'max_processing_time_seconds': self.config.max_processing_time_seconds,
                'model_version': self.config.model_version,
                'allowed_formats': self.config.allowed_video_formats,
                'max_video_size_mb': self.config.max_video_size_mb
            }
        }
    
    def cleanup(self) -> None:
        """Clean up service resources."""
        try:
            if self._pipeline:
                self._pipeline.cleanup()
                self._pipeline = None
            
            self._is_initialized = False
            logger.info("VideoCountingService cleanup completed")
            
        except Exception as e:
            logger.error(f"Error during service cleanup: {e}")
    
    def reset(self) -> None:
        """Reset service to initial state."""
        self.cleanup()
        
        # Reset statistics
        for key in self.service_stats:
            self.service_stats[key] = 0.0
        
        logger.info("VideoCountingService reset to initial state")
    
    @contextmanager
    def processing_context(self):
        """Context manager for video processing."""
        try:
            yield self
        finally:
            self.cleanup()
    
    def batch_process_videos(self, video_paths: list) -> list:
        """Process multiple videos in batch."""
        results = []
        
        for video_path in video_paths:
            try:
                result = self.process_video(video_path)
                results.append(result)
                
                logger.info(f"Processed {video_path}: {result.shrimp_count} shrimp")
                
            except Exception as e:
                logger.error(f"Failed to process {video_path}: {e}")
                results.append(self._create_error_result(
                    Path(video_path),
                    f"Batch processing error: {str(e)}",
                    time.time()
                ))
        
        return results
    
    def validate_model_availability(self) -> bool:
        """Check if the detection model is available."""
        try:
            model_path = Path(self.config.model_path)
            if not model_path.exists():
                logger.error(f"Model file not found: {self.config.model_path}")
                return False
            
            # Additional validation could be added here
            # (e.g., checking model format, size, etc.)
            
            return True
            
        except Exception as e:
            logger.error(f"Model validation failed: {e}")
            return False


def create_video_counting_service_from_config(config_dict: Dict[str, Any]) -> VideoCountingService:
    """
    Create video counting service from configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        
    Returns:
        Configured VideoCountingService instance
    """
    service_config = config_dict.get('video_service', {})
    
    config = VideoCountingConfig(
        target_frames=service_config.get('target_frames', 10),
        model_path=service_config.get('model_path', 'yolov8_shrimp.pt'),
        confidence_threshold=service_config.get('confidence_threshold', 0.5),
        max_processing_time_seconds=service_config.get('max_processing_time_seconds', 2.0),
        allowed_video_formats=tuple(service_config.get('allowed_video_formats', ['.mp4', '.avi', '.mov'])),
        max_video_size_mb=service_config.get('max_video_size_mb', 500),
        enable_detailed_output=service_config.get('enable_detailed_output', True),
        enable_performance_monitoring=service_config.get('enable_performance_monitoring', True),
        cleanup_temp_files=service_config.get('cleanup_temp_files', True),
        model_version=service_config.get('model_version', 'shrimp_yolov8_v1')
    )
    
    return VideoCountingService(config)


def count_shrimp_from_video(video_path: Union[str, Path], model_path: str = "yolov8_shrimp.pt") -> Dict[str, Any]:
    """
    High-level function for quick shrimp counting from video.
    
    Args:
        video_path: Path to the video file
        model_path: Path to the detection model
        
    Returns:
        Dictionary containing shrimp count and processing information
    """
    config = VideoCountingConfig(
        model_path=model_path,
        confidence_threshold=0.5,
        max_processing_time_seconds=2.0,
        enable_detailed_output=False
    )
    
    service = VideoCountingService(config)
    
    try:
        result = service.process_video(video_path)
        
        return {
            'video_name': result.video_name,
            'shrimp_count': result.shrimp_count,
            'frames_processed': result.frames_processed,
            'processing_time': result.processing_time,
            'model_version': result.model_version,
            'success': result.success,
            'error_message': result.error_message
        }
        
    finally:
        service.cleanup()