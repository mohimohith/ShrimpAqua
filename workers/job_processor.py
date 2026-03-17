"""
Job processor for the shrimp counting system.

This module provides functionality to process shrimp counting jobs
including video processing, detection, tracking, and counting.
"""

import os
import uuid
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union, Tuple
from pathlib import Path
import threading
import time
import traceback

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus
from services.job_service import JobService
from services.video_service import VideoService
from services.result_service import ResultService
from preprocessing.video_reader import VideoReader, VideoInfo
from preprocessing.frame_extractor import FrameExtractor, FrameExtractionConfig
from preprocessing.image_preprocessor import ImagePreprocessor
from model.inference import ModelInference
from tracking.bytetrack_wrapper import ByteTrackWrapper
from tracking.track_manager import TrackManager
from counting.counting_pipeline import CountingPipeline
from counting.duplicate_removal import DuplicateRemoval
from counting.temporal_averaging import TemporalAveraging

logger = get_logger(__name__)


class JobProcessor:
    """Processor for shrimp counting jobs."""
    
    def __init__(self):
        self.job_service = JobService()
        self.video_service = VideoService()
        self.result_service = ResultService()
        
        # Processing components
        self.model_inference = None
        self.track_manager = None
        self.counting_pipeline = None
        
        # Processing state
        self._processing_jobs = set()
        self._job_threads = {}
        
        logger.info("Initialized job processor")
    
    def process_job(self, job_id: str) -> bool:
        """
        Process a shrimp counting job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if processing started successfully, False otherwise
        """
        try:
            # Get job information
            job = self.job_service.get_job(job_id)
            if not job:
                logger.error(f"Job {job_id} not found")
                return False
            
            # Check if job is already being processed
            if job_id in self._processing_jobs:
                logger.warning(f"Job {job_id} is already being processed")
                return False
            
            # Update job status to processing
            if not self.job_service.update_job_status(job_id, JobStatus.PROCESSING):
                logger.error(f"Failed to update job {job_id} status to processing")
                return False
            
            # Add to processing set
            self._processing_jobs.add(job_id)
            
            # Start processing in background thread
            job_thread = threading.Thread(
                target=self._process_job_background,
                args=(job_id,),
                name=f"JobProcessor-{job_id}"
            )
            job_thread.daemon = True
            job_thread.start()
            self._job_threads[job_id] = job_thread
            
            logger.info(f"Started processing job {job_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start processing job {job_id}: {e}")
            self._processing_jobs.discard(job_id)
            return False
    
    def _process_job_background(self, job_id: str) -> None:
        """Process job in background thread."""
        try:
            # Load processing components
            self._load_processing_components(job_id)
            
            # Process the job
            success = self._execute_job_pipeline(job_id)
            
            if success:
                # Update job status to completed
                self.job_service.update_job_status(job_id, JobStatus.COMPLETED)
                logger.info(f"Job {job_id} completed successfully")
            else:
                # Update job status to failed
                self.job_service.update_job_status(job_id, JobStatus.FAILED, "Processing failed")
                logger.error(f"Job {job_id} failed")
                
        except Exception as e:
            # Update job status to failed with error
            error_msg = f"Processing error: {str(e)}"
            self.job_service.update_job_status(job_id, JobStatus.FAILED, error_msg)
            logger.error(f"Job {job_id} failed with error: {e}")
            logger.error(traceback.format_exc())
        
        finally:
            # Clean up
            self._processing_jobs.discard(job_id)
            if job_id in self._job_threads:
                del self._job_threads[job_id]
    
    def _load_processing_components(self, job_id: str) -> None:
        """Load processing components for job."""
        try:
            # Load model inference
            self.model_inference = ModelInference()
            
            # Load tracking components
            self.track_manager = TrackManager()
            
            # Load counting pipeline
            self.counting_pipeline = CountingPipeline()
            
            logger.info(f"Loaded processing components for job {job_id}")
            
        except Exception as e:
            logger.error(f"Failed to load processing components for job {job_id}: {e}")
            raise
    
    def _execute_job_pipeline(self, job_id: str) -> bool:
        """Execute the complete job processing pipeline."""
        try:
            # Get job information
            job = self.job_service.get_job(job_id)
            if not job:
                return False
            
            # Get video information
            video_path = Path(job.video_path)
            if not video_path.exists():
                self.job_service.update_job_status(job_id, JobStatus.FAILED, "Video file not found")
                return False
            
            # Parse configuration
            config_data = job.config or {}
            
            # Initialize processing
            start_time = datetime.utcnow()
            frame_results = []
            tracking_results = []
            metrics = {}
            
            # Update progress
            self.job_service.update_job_progress(
                job_id, "initializing", 0.0, 0.0, "Initializing processing pipeline"
            )
            
            try:
                # Step 1: Video processing and frame extraction
                frame_extraction_config = self._create_frame_extraction_config(config_data)
                frame_results = self._process_video_frames(
                    job_id, video_path, frame_extraction_config
                )
                
                if not frame_results:
                    self.job_service.update_job_status(job_id, JobStatus.FAILED, "Frame extraction failed")
                    return False
                
                # Update progress
                self.job_service.update_job_progress(
                    job_id, "processing_frames", 0.5, 0.3, f"Extracted {len(frame_results)} frames"
                )
                
                # Step 2: Object detection
                detection_results = self._process_detection(job_id, frame_results)
                
                if not detection_results:
                    self.job_service.update_job_status(job_id, JobStatus.FAILED, "Object detection failed")
                    return False
                
                # Update progress
                self.job_service.update_job_progress(
                    job_id, "detection", 0.8, 0.6, f"Detected objects in {len(detection_results)} frames"
                )
                
                # Step 3: Object tracking
                tracking_results = self._process_tracking(job_id, detection_results)
                
                # Update progress
                self.job_service.update_job_progress(
                    job_id, "tracking", 0.9, 0.8, f"Tracked {len(tracking_results)} objects"
                )
                
                # Step 4: Shrimp counting
                shrimp_count, counting_metrics = self._process_counting(job_id, tracking_results)
                
                # Update progress
                self.job_service.update_job_progress(
                    job_id, "counting", 1.0, 1.0, f"Counted {shrimp_count} shrimp"
                )
                
                # Step 5: Save results
                processing_time = (datetime.utcnow() - start_time).total_seconds()
                success = self.result_service.save_job_results(
                    job_id, shrimp_count, processing_time, frame_results,
                    tracking_results, counting_metrics
                )
                
                if success:
                    # Update job with final results
                    self.job_service.update_job_result(job_id, shrimp_count, processing_time)
                
                return success
                
            except Exception as e:
                logger.error(f"Pipeline execution failed for job {job_id}: {e}")
                raise
                
        except Exception as e:
            logger.error(f"Job pipeline execution failed for job {job_id}: {e}")
            return False
    
    def _create_frame_extraction_config(self, config_data: Dict[str, Any]) -> FrameExtractionConfig:
        """Create frame extraction configuration."""
        video_config = config_data.get('video', {})
        
        return FrameExtractionConfig(
            frame_skip=video_config.get('frame_skip', 1),
            target_fps=video_config.get('target_fps'),
            max_frames=video_config.get('max_frames'),
            resize_width=video_config.get('resize_width'),
            resize_height=video_config.get('resize_height'),
            strategy=video_config.get('strategy', 'uniform'),
            interval_seconds=video_config.get('interval_seconds', 1.0)
        )
    
    def _process_video_frames(
        self,
        job_id: str,
        video_path: Path,
        config: FrameExtractionConfig
    ) -> List[Dict[str, Any]]:
        """Process video frames."""
        frame_results = []
        
        try:
            # Create frame extractor
            frame_extractor = FrameExtractor(config)
            
            # Extract frames
            frame_generator = frame_extractor.extract_frames(video_path, job_id)
            
            # Process each frame
            for frame_number, frame in frame_generator:
                frame_result = {
                    'frame_id': frame_number,
                    'timestamp': frame_number / config.target_fps if config.target_fps else 0,
                    'detections': [],
                    'processing_time': 0.0,
                    'frame_shape': list(frame.shape)
                }
                
                frame_results.append(frame_result)
                
                # Update progress
                if len(frame_results) % 100 == 0:
                    self.job_service.update_job_progress(
                        job_id, "processing_frames", 
                        len(frame_results) / max(1, config.max_frames or 1000),
                        0.2, f"Processing frame {frame_number}"
                    )
            
            logger.info(f"Processed {len(frame_results)} frames for job {job_id}")
            return frame_results
            
        except Exception as e:
            logger.error(f"Frame processing failed for job {job_id}: {e}")
            return []
    
    def _process_detection(
        self,
        job_id: str,
        frame_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process object detection."""
        detection_results = []
        
        try:
            # Get detection configuration
            detection_config = self._get_detection_config()
            
            # Process each frame
            for i, frame_result in enumerate(frame_results):
                try:
                    # Get frame data (this would come from frame extractor)
                    # For now, we'll simulate detection results
                    detections = self._simulate_detections(frame_result)
                    
                    detection_result = {
                        'frame_id': frame_result['frame_id'],
                        'timestamp': frame_result['timestamp'],
                        'detections': detections,
                        'processing_time': 0.05,  # Simulated processing time
                        'frame_shape': frame_result['frame_shape']
                    }
                    
                    detection_results.append(detection_result)
                    
                    # Update progress
                    if i % 50 == 0:
                        progress = i / len(frame_results)
                        self.job_service.update_job_progress(
                            job_id, "detection", progress, 0.5, 
                            f"Detecting objects in frame {frame_result['frame_id']}"
                        )
                
                except Exception as e:
                    logger.warning(f"Detection failed for frame {frame_result['frame_id']}: {e}")
                    continue
            
            logger.info(f"Completed detection for {len(detection_results)} frames in job {job_id}")
            return detection_results
            
        except Exception as e:
            logger.error(f"Detection processing failed for job {job_id}: {e}")
            return []
    
    def _process_tracking(
        self,
        job_id: str,
        detection_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Process object tracking."""
        tracking_results = []
        
        try:
            # Initialize tracking
            track_manager = TrackManager()
            
            # Process each frame
            for i, detection_result in enumerate(detection_results):
                try:
                    # Update tracks with current detections
                    tracks = track_manager.update_tracks(
                        detection_result['detections'],
                        detection_result['frame_id']
                    )
                    
                    tracking_result = {
                        'frame_id': detection_result['frame_id'],
                        'timestamp': detection_result['timestamp'],
                        'tracks': tracks,
                        'processing_time': 0.02,  # Simulated processing time
                        'track_count': len(tracks)
                    }
                    
                    tracking_results.append(tracking_result)
                    
                    # Update progress
                    if i % 50 == 0:
                        progress = i / len(detection_results)
                        self.job_service.update_job_progress(
                            job_id, "tracking", progress, 0.7,
                            f"Tracking objects in frame {detection_result['frame_id']}"
                        )
                
                except Exception as e:
                    logger.warning(f"Tracking failed for frame {detection_result['frame_id']}: {e}")
                    continue
            
            # Get final track statistics
            final_tracks = track_manager.get_all_tracks()
            
            logger.info(f"Completed tracking with {len(final_tracks)} tracks for job {job_id}")
            return tracking_results
            
        except Exception as e:
            logger.error(f"Tracking processing failed for job {job_id}: {e}")
            return []
    
    def _process_counting(
        self,
        job_id: str,
        tracking_results: List[Dict[str, Any]]
    ) -> Tuple[int, Dict[str, Any]]:
        """Process shrimp counting."""
        try:
            # Get counting configuration
            counting_config = self._get_counting_config()
            
            # Process counting
            counting_pipeline = CountingPipeline()
            
            # Extract track data
            all_tracks = []
            for tracking_result in tracking_results:
                all_tracks.extend(tracking_result.get('tracks', []))
            
            # Perform counting
            shrimp_count = counting_pipeline.count_objects(all_tracks)
            
            # Calculate metrics
            metrics = {
                'total_tracks': len(all_tracks),
                'shrimp_count': shrimp_count,
                'avg_track_lifetime': self._calculate_avg_track_lifetime(all_tracks),
                'processing_time': 0.1  # Simulated processing time
            }
            
            logger.info(f"Counted {shrimp_count} shrimp for job {job_id}")
            return shrimp_count, metrics
            
        except Exception as e:
            logger.error(f"Counting processing failed for job {job_id}: {e}")
            return 0, {}
    
    def _simulate_detections(self, frame_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Simulate object detections for testing."""
        # This is a placeholder - in real implementation, this would use the model
        import random
        
        # Simulate 5-15 detections per frame
        num_detections = random.randint(5, 15)
        detections = []
        
        for i in range(num_detections):
            detection = {
                'x': random.uniform(0, frame_result['frame_shape'][1]),
                'y': random.uniform(0, frame_result['frame_shape'][0]),
                'width': random.uniform(20, 100),
                'height': random.uniform(20, 100),
                'confidence': random.uniform(0.5, 0.95),
                'class_id': 0,  # Shrimp class
                'class_name': 'shrimp',
                'track_id': None,
                'status': 'detected'
            }
            detections.append(detection)
        
        return detections
    
    def _get_detection_config(self) -> Dict[str, Any]:
        """Get detection configuration."""
        return {
            'confidence_threshold': 0.5,
            'iou_threshold': 0.5,
            'model_name': 'yolov8n'
        }
    
    def _get_counting_config(self) -> Dict[str, Any]:
        """Get counting configuration."""
        return {
            'temporal_window_size': 10,
            'smoothing_factor': 0.8,
            'enable_duplicate_removal': True,
            'enable_temporal_averaging': True
        }
    
    def _calculate_avg_track_lifetime(self, tracks: List[Dict[str, Any]]) -> float:
        """Calculate average track lifetime."""
        if not tracks:
            return 0.0
        
        total_lifetime = sum(track.get('lifetime', 0) for track in tracks)
        return total_lifetime / len(tracks)
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a running job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if cancellation successful, False otherwise
        """
        try:
            # Check if job is being processed
            if job_id not in self._processing_jobs:
                logger.warning(f"Job {job_id} is not currently being processed")
                return False
            
            # Update job status to cancelled
            success = self.job_service.update_job_status(job_id, JobStatus.CANCELLED)
            
            if success:
                logger.info(f"Cancelled job {job_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to cancel job {job_id}: {e}")
            return False
    
    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get status of a running job.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job status information or None if not found
        """
        try:
            job = self.job_service.get_job(job_id)
            if not job:
                return None
            
            progress = self.job_service.get_job_progress(job_id)
            
            status_info = {
                'job_id': job_id,
                'status': job.status.value,
                'created_at': job.created_at.isoformat(),
                'updated_at': job.updated_at.isoformat(),
                'original_filename': job.original_filename,
                'shrimp_count': job.shrimp_count,
                'processing_time': job.processing_time,
                'error_message': job.error_message,
                'progress': progress
            }
            
            return status_info
            
        except Exception as e:
            logger.error(f"Failed to get job status for {job_id}: {e}")
            return None
    
    def cleanup(self) -> None:
        """Cleanup processor resources."""
        try:
            # Wait for all jobs to complete
            for job_id, thread in self._job_threads.items():
                if thread.is_alive():
                    logger.warning(f"Job {job_id} is still running during cleanup")
            
            # Cleanup services
            self.job_service.cleanup()
            self.video_service.cleanup()
            self.result_service.cleanup()
            
            logger.info("Job processor cleanup completed")
            
        except Exception as e:
            logger.error(f"Job processor cleanup failed: {e}")


class JobProcessorManager:
    """High-level job processor manager."""
    
    def __init__(self):
        self.job_processor = JobProcessor()
        
        logger.info("Initialized job processor manager")
    
    def submit_job(self, job_id: str) -> bool:
        """
        Submit a job for processing.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if submission successful, False otherwise
        """
        return self.job_processor.process_job(job_id)
    
    def get_job_status(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get status of a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job status information or None if not found
        """
        return self.job_processor.get_job_status(job_id)
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a running job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if cancellation successful, False otherwise
        """
        return self.job_processor.cancel_job(job_id)
    
    def cleanup(self) -> None:
        """Cleanup manager resources."""
        self.job_processor.cleanup()
        logger.info("Job processor manager cleanup completed")


def create_job_processor() -> JobProcessor:
    """Factory function to create a job processor."""
    return JobProcessor()


def create_job_processor_manager() -> JobProcessorManager:
    """Factory function to create a job processor manager."""
    return JobProcessorManager()