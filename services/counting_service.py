"""
Counting Service for the Shrimp Larvae Counting API.

This service handles shrimp counting operations including job management,
video processing, and result handling.
"""

import logging
from typing import Dict, Any, Optional, Tuple
from datetime import datetime

from core.logging import get_logger
from core.config import config
from services.video_storage_service import video_storage_service
from workers.async_tasks import enqueue_shrimp_counting_job
from database.job_repository import job_repository

logger = get_logger(__name__)


class CountingService:
    """
    Service for managing shrimp counting operations.
    
    Features:
    - Job validation and management
    - Video path resolution
    - Celery task enqueueing
    - Job status tracking
    - Comprehensive logging
    """
    
    def __init__(self):
        """Initialize the counting service."""
        logger.info("CountingService initialized")
    
    def validate_job_id(self, job_id: str) -> Tuple[bool, Optional[str]]:
        """
        Validate a job ID.
        
        Args:
            job_id: Job identifier to validate
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        if not job_id or not job_id.strip():
            error_msg = "Job ID cannot be empty"
            logger.warning(f"Job validation failed: {error_msg}")
            return False, error_msg
        
        if not job_id.startswith("job_"):
            error_msg = "Job ID must start with 'job_'"
            logger.warning(f"Job validation failed: {error_msg}")
            return False, error_msg
        
        # Check if job exists in database
        job_info = job_repository.get_job(job_id)
        if not job_info:
            error_msg = f"Job {job_id} not found"
            logger.warning(f"Job validation failed: {error_msg}")
            return False, error_msg
        
        # Check job status
        current_status = job_info.get("status", "unknown")
        if current_status in ["processing", "completed"]:
            error_msg = f"Job {job_id} is already {current_status}"
            logger.warning(f"Job validation failed: {error_msg}")
            return False, error_msg
        
        logger.debug(f"Job {job_id} validation passed")
        return True, None
    
    def get_video_path(self, job_id: str) -> Optional[str]:
        """
        Get the path to the uploaded video for a job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Path to video file or None if not found
        """
        try:
            video_path = video_storage_service.get_video_path(job_id)
            if video_path is None:
                logger.error(f"Video not found for job {job_id}")
                return None
            
            video_path_str = str(video_path)
            logger.debug(f"Video path for job {job_id}: {video_path_str}")
            return video_path_str
            
        except Exception as e:
            logger.error(f"Error getting video path for job {job_id}: {e}")
            return None
    
    def enqueue_counting_job(
        self, 
        job_id: str, 
        confidence_threshold: float = 0.5,
        enable_tracking: bool = True,
        enable_temporal_averaging: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Enqueue a shrimp counting job.
        
        Args:
            job_id: Job identifier
            confidence_threshold: Detection confidence threshold
            enable_tracking: Enable object tracking
            enable_temporal_averaging: Enable temporal averaging
            **kwargs: Additional processing parameters
            
        Returns:
            Dictionary with job status information
        """
        try:
            logger.info(f"Enqueuing counting job: {job_id}")
            
            # Validate job ID
            is_valid, error_message = self.validate_job_id(job_id)
            if not is_valid:
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "error": error_message,
                    "timestamp": datetime.utcnow().isoformat()
                }
            
            # Get video path
            video_path = self.get_video_path(job_id)
            if video_path is None:
                error_msg = f"Video file not found for job {job_id}"
                logger.error(f"Job enqueue failed: {error_msg}")
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "error": error_msg,
                    "timestamp": datetime.utcnow().isoformat()
                }
            
            # Update job status to queued
            job_repository.update_job_status(job_id, "queued", {
                "queued_time": datetime.utcnow().isoformat(),
                "video_path": video_path,
                "processing_params": {
                    "confidence_threshold": confidence_threshold,
                    "enable_tracking": enable_tracking,
                    "enable_temporal_averaging": enable_temporal_averaging,
                    **kwargs
                }
            })
            
            # Enqueue Celery task
            celery_task_id = enqueue_shrimp_counting_job(
                job_id=job_id,
                video_path=video_path,
                confidence_threshold=confidence_threshold,
                enable_tracking=enable_tracking,
                enable_temporal_averaging=enable_temporal_averaging,
                **kwargs
            )
            
            # Update job with task ID
            job_repository.update_job_status(job_id, "queued", {
                "celery_task_id": celery_task_id
            })
            
            logger.info(f"Job {job_id} enqueued successfully: {celery_task_id}")
            
            return {
                "job_id": job_id,
                "status": "queued",
                "celery_task_id": celery_task_id,
                "video_path": video_path,
                "queued_time": datetime.utcnow().isoformat(),
                "processing_params": {
                    "confidence_threshold": confidence_threshold,
                    "enable_tracking": enable_tracking,
                    "enable_temporal_averaging": enable_temporal_averaging,
                    **kwargs
                }
            }
            
        except Exception as e:
            logger.error(f"Error enqueuing counting job {job_id}: {e}")
            
            # Update job status to failed
            job_repository.update_job_status(job_id, "failed", {
                "error_message": str(e),
                "error_time": datetime.utcnow().isoformat()
            })
            
            return {
                "job_id": job_id,
                "status": "failed",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """
        Get the current status of a counting job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Dictionary with job status information
        """
        try:
            # Get job info from database
            job_info = job_repository.get_job(job_id)
            if not job_info:
                return {
                    "job_id": job_id,
                    "status": "not_found",
                    "error": f"Job {job_id} not found",
                    "timestamp": datetime.utcnow().isoformat()
                }
            
            # Get video path if available
            video_path = self.get_video_path(job_id)
            
            # Get Celery task status if available
            celery_task_id = job_info.get("celery_task_id")
            task_status = None
            if celery_task_id:
                from workers.async_tasks import get_task_status
                task_status = get_task_status(celery_task_id)
            
            status_info = {
                "job_id": job_id,
                "status": job_info.get("status", "unknown"),
                "created_at": job_info.get("created_at"),
                "updated_at": job_info.get("updated_at"),
                "video_path": video_path,
                "celery_task_id": celery_task_id,
                "task_status": task_status,
                "metadata": job_info.get("metadata", {}),
                "timestamp": datetime.utcnow().isoformat()
            }
            
            logger.debug(f"Job status for {job_id}: {status_info['status']}")
            return status_info
            
        except Exception as e:
            logger.error(f"Error getting job status for {job_id}: {e}")
            return {
                "job_id": job_id,
                "status": "error",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """
        Cancel a running or queued counting job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Dictionary with cancellation result
        """
        try:
            logger.info(f"Cancelling job: {job_id}")
            
            # Get current job status
            job_info = job_repository.get_job(job_id)
            if not job_info:
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "error": f"Job {job_id} not found",
                    "timestamp": datetime.utcnow().isoformat()
                }
            
            current_status = job_info.get("status", "unknown")
            
            # Only cancel if job is queued or processing
            if current_status not in ["queued", "processing"]:
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "error": f"Cannot cancel job in {current_status} state",
                    "timestamp": datetime.utcnow().isoformat()
                }
            
            # Update job status to cancelled
            job_repository.update_job_status(job_id, "cancelled", {
                "cancelled_time": datetime.utcnow().isoformat(),
                "cancelled_by": "user"
            })
            
            logger.info(f"Job {job_id} cancelled successfully")
            
            return {
                "job_id": job_id,
                "status": "cancelled",
                "cancelled_time": datetime.utcnow().isoformat(),
                "previous_status": current_status
            }
            
        except Exception as e:
            logger.error(f"Error cancelling job {job_id}: {e}")
            return {
                "job_id": job_id,
                "status": "failed",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """
        List counting jobs with optional filtering.
        
        Args:
            status: Filter by job status
            
        Returns:
            Dictionary with job listing information
        """
        try:
            jobs = job_repository.list_jobs(status)
            
            # Add video path information
            for job in jobs:
                job_id = job.get("job_id")
                video_path = self.get_video_path(job_id)
                job["video_path"] = video_path
            
            logger.info(f"Listed {len(jobs)} jobs")
            
            return {
                "jobs": jobs,
                "total_count": len(jobs),
                "filtered_by_status": status,
                "timestamp": datetime.utcnow().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error listing jobs: {e}")
            return {
                "jobs": [],
                "total_count": 0,
                "filtered_by_status": status,
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }


# Global counting service instance
counting_service = CountingService()