"""
Job service for the shrimp counting system.

This module provides functionality to manage job lifecycle including
creation, status tracking, progress monitoring, and cancellation.
"""

import uuid
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass
from enum import Enum
import threading
import time

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus
from database.job_repository import JobRepository, JobModel
from storage.file_storage import FileStorage
from workers.job_processor import JobProcessor

logger = get_logger(__name__)


@dataclass
class JobInfo:
    """Job information data class."""
    job_id: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    original_filename: str
    video_path: str
    shrimp_count: Optional[int] = None
    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    config: Optional[Dict[str, Any]] = None
    progress: Optional[Dict[str, Any]] = None


class JobService:
    """Service for managing shrimp counting jobs."""
    
    def __init__(self):
        self.job_repository = JobRepository()
        self.file_storage = FileStorage()
        self.job_processor = JobProcessor()
        self._job_locks = {}
        
        logger.info("Initialized job service")
    
    def create_job(
        self,
        job_id: Optional[str] = None,
        video_path: str = "",
        original_filename: str = "",
        config: Optional[Dict[str, Any]] = None
    ) -> JobInfo:
        """
        Create a new job.
        
        Args:
            job_id: Optional job ID (auto-generated if not provided)
            video_path: Path to uploaded video file
            original_filename: Original filename from upload
            config: Processing configuration
            
        Returns:
            Created job information
        """
        try:
            # Generate job ID if not provided
            if not job_id:
                job_id = str(uuid.uuid4())
            
            # Validate inputs
            if not video_path:
                raise ValueError("Video path is required")
            
            if not original_filename:
                raise ValueError("Original filename is required")
            
            # Create job in database
            job_model = JobModel(
                job_id=job_id,
                status=JobStatus.PENDING,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
                original_filename=original_filename,
                video_path=video_path,
                config=config or {}
            )
            
            self.job_repository.create_job(job_model)
            
            # Create job info object
            job_info = JobInfo(
                job_id=job_id,
                status=JobStatus.PENDING,
                created_at=job_model.created_at,
                updated_at=job_model.updated_at,
                original_filename=original_filename,
                video_path=video_path,
                config=config
            )
            
            logger.info(f"Created job {job_id} for video {original_filename}")
            return job_info
            
        except Exception as e:
            logger.error(f"Failed to create job: {e}")
            raise
    
    def get_job(self, job_id: str) -> Optional[JobInfo]:
        """
        Get job information by ID.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job information or None if not found
        """
        try:
            job_model = self.job_repository.get_job(job_id)
            if not job_model:
                return None
            
            return JobInfo(
                job_id=job_model.job_id,
                status=job_model.status,
                created_at=job_model.created_at,
                updated_at=job_model.updated_at,
                original_filename=job_model.original_filename,
                video_path=job_model.video_path,
                shrimp_count=job_model.shrimp_count,
                processing_time=job_model.processing_time,
                error_message=job_model.error_message,
                config=job_model.config
            )
            
        except Exception as e:
            logger.error(f"Failed to get job {job_id}: {e}")
            raise
    
    def get_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 20,
        offset: int = 0
    ) -> List[JobInfo]:
        """
        Get list of jobs with optional filtering.
        
        Args:
            status: Filter by job status
            limit: Maximum number of jobs to return
            offset: Number of jobs to skip
            
        Returns:
            List of job information
        """
        try:
            job_models = self.job_repository.get_jobs(status=status, limit=limit, offset=offset)
            
            jobs = []
            for job_model in job_models:
                jobs.append(JobInfo(
                    job_id=job_model.job_id,
                    status=job_model.status,
                    created_at=job_model.created_at,
                    updated_at=job_model.updated_at,
                    original_filename=job_model.original_filename,
                    video_path=job_model.video_path,
                    shrimp_count=job_model.shrimp_count,
                    processing_time=job_model.processing_time,
                    error_message=job_model.error_message,
                    config=job_model.config
                ))
            
            return jobs
            
        except Exception as e:
            logger.error(f"Failed to get jobs: {e}")
            raise
    
    def get_job_count(self, status: Optional[JobStatus] = None) -> int:
        """
        Get total count of jobs with optional filtering.
        
        Args:
            status: Filter by job status
            
        Returns:
            Total job count
        """
        try:
            return self.job_repository.get_job_count(status=status)
            
        except Exception as e:
            logger.error(f"Failed to get job count: {e}")
            raise
    
    def update_job_status(
        self,
        job_id: str,
        status: JobStatus,
        error_message: Optional[str] = None
    ) -> bool:
        """
        Update job status.
        
        Args:
            job_id: Job ID
            status: New status
            error_message: Optional error message
            
        Returns:
            True if update successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for status update")
                return False
            
            # Update job in database
            success = self.job_repository.update_job_status(
                job_id=job_id,
                status=status,
                error_message=error_message
            )
            
            if success:
                logger.info(f"Updated job {job_id} status to {status}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to update job {job_id} status: {e}")
            raise
    
    def update_job_progress(
        self,
        job_id: str,
        current_step: str,
        step_progress: float,
        total_progress: float,
        message: str
    ) -> bool:
        """
        Update job processing progress.
        
        Args:
            job_id: Job ID
            current_step: Current processing step
            step_progress: Progress of current step (0.0 to 1.0)
            total_progress: Overall progress (0.0 to 1.0)
            message: Progress message
            
        Returns:
            True if update successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for progress update")
                return False
            
            # Update job progress in database
            success = self.job_repository.update_job_progress(
                job_id=job_id,
                current_step=current_step,
                step_progress=step_progress,
                total_progress=total_progress,
                message=message
            )
            
            if success:
                logger.debug(f"Updated job {job_id} progress: {current_step} ({total_progress:.2%})")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to update job {job_id} progress: {e}")
            raise
    
    def update_job_result(
        self,
        job_id: str,
        shrimp_count: int,
        processing_time: float,
        result_data: Optional[Dict[str, Any]] = None
    ) -> bool:
        """
        Update job with final results.
        
        Args:
            job_id: Job ID
            shrimp_count: Final shrimp count
            processing_time: Total processing time in seconds
            result_data: Optional detailed result data
            
        Returns:
            True if update successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for result update")
                return False
            
            # Update job result in database
            success = self.job_repository.update_job_result(
                job_id=job_id,
                shrimp_count=shrimp_count,
                processing_time=processing_time,
                result_data=result_data
            )
            
            if success:
                logger.info(f"Updated job {job_id} result: {shrimp_count} shrimp in {processing_time:.2f}s")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to update job {job_id} result: {e}")
            raise
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a pending or processing job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if cancellation successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for cancellation")
                return False
            
            # Check if job can be cancelled
            if job.status not in [JobStatus.PENDING, JobStatus.PROCESSING]:
                logger.warning(f"Job {job_id} cannot be cancelled, current status: {job.status}")
                return False
            
            # Update job status to cancelled
            success = self.update_job_status(job_id, JobStatus.CANCELLED)
            
            if success:
                logger.info(f"Cancelled job {job_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to cancel job {job_id}: {e}")
            raise
    
    def retry_job(self, job_id: str) -> bool:
        """
        Retry a failed job by resetting its status.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if retry successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for retry")
                return False
            
            # Check if job can be retried
            if job.status != JobStatus.FAILED:
                logger.warning(f"Job {job_id} cannot be retried, current status: {job.status}")
                return False
            
            # Reset job status to pending
            success = self.update_job_status(job_id, JobStatus.PENDING, error_message=None)
            
            if success:
                logger.info(f"Reset job {job_id} for retry")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to retry job {job_id}: {e}")
            raise
    
    def delete_job(self, job_id: str) -> bool:
        """
        Delete a job and its associated files.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if deletion successful, False otherwise
        """
        try:
            # Get existing job
            job = self.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found for deletion")
                return False
            
            # Delete associated files
            try:
                # Delete video file
                if job.video_path and self.file_storage.file_exists(job.video_path):
                    self.file_storage.delete_file(job.video_path)
                    logger.info(f"Deleted video file for job {job_id}")
                
                # Delete result files if they exist
                result_files = self.file_storage.list_files(f"results/{job_id}")
                for result_file in result_files:
                    self.file_storage.delete_file(result_file)
                    logger.info(f"Deleted result file {result_file} for job {job_id}")
                
            except Exception as e:
                logger.warning(f"Failed to delete files for job {job_id}: {e}")
            
            # Delete job from database
            success = self.job_repository.delete_job(job_id)
            
            if success:
                logger.info(f"Deleted job {job_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Failed to delete job {job_id}: {e}")
            raise
    
    def get_job_progress(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get job processing progress.
        
        Args:
            job_id: Job ID
            
        Returns:
            Progress information or None if not found
        """
        try:
            job = self.get_job(job_id)
            if not job:
                return None
            
            # Get progress from database
            progress = self.job_repository.get_job_progress(job_id)
            
            if progress:
                return {
                    'current_step': progress.current_step,
                    'step_progress': progress.step_progress,
                    'total_progress': progress.total_progress,
                    'message': progress.message,
                    'updated_at': progress.updated_at.isoformat()
                }
            
            return None
            
        except Exception as e:
            logger.error(f"Failed to get job {job_id} progress: {e}")
            raise
    
    def cleanup_old_jobs(self, max_age_days: int = 7) -> int:
        """
        Clean up old completed and failed jobs.
        
        Args:
            max_age_days: Maximum age in days for jobs to keep
            
        Returns:
            Number of jobs cleaned up
        """
        try:
            cutoff_date = datetime.utcnow() - timedelta(days=max_age_days)
            
            # Get old jobs to clean up
            old_jobs = self.job_repository.get_old_jobs(cutoff_date)
            
            cleaned_count = 0
            
            for job_model in old_jobs:
                try:
                    # Delete job and files
                    self.delete_job(job_model.job_id)
                    cleaned_count += 1
                    
                except Exception as e:
                    logger.error(f"Failed to clean up job {job_model.job_id}: {e}")
            
            logger.info(f"Cleaned up {cleaned_count} old jobs")
            return cleaned_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup old jobs: {e}")
            raise
    
    def get_system_stats(self) -> Dict[str, Any]:
        """
        Get system statistics for jobs.
        
        Returns:
            System statistics
        """
        try:
            total_jobs = self.get_job_count()
            pending_jobs = self.get_job_count(JobStatus.PENDING)
            processing_jobs = self.get_job_count(JobStatus.PROCESSING)
            completed_jobs = self.get_job_count(JobStatus.COMPLETED)
            failed_jobs = self.get_job_count(JobStatus.FAILED)
            cancelled_jobs = self.get_job_count(JobStatus.CANCELLED)
            
            # Calculate success rate
            if total_jobs > 0:
                success_rate = (completed_jobs / total_jobs) * 100
            else:
                success_rate = 0
            
            # Get average processing time
            avg_processing_time = self.job_repository.get_average_processing_time()
            
            stats = {
                'total_jobs': total_jobs,
                'pending_jobs': pending_jobs,
                'processing_jobs': processing_jobs,
                'completed_jobs': completed_jobs,
                'failed_jobs': failed_jobs,
                'cancelled_jobs': cancelled_jobs,
                'success_rate_percent': round(success_rate, 2),
                'average_processing_time': avg_processing_time,
                'active_jobs': pending_jobs + processing_jobs
            }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get system stats: {e}")
            raise
    
    def get_job_lock(self, job_id: str) -> threading.Lock:
        """Get or create a lock for a specific job."""
        if job_id not in self._job_locks:
            self._job_locks[job_id] = threading.Lock()
        return self._job_locks[job_id]
    
    def cleanup(self) -> None:
        """Cleanup service resources."""
        self.job_repository.close()
        logger.info("Job service cleanup completed")


class JobManager:
    """High-level job manager with additional features."""
    
    def __init__(self):
        self.job_service = JobService()
        
        logger.info("Initialized job manager")
    
    def submit_job(
        self,
        video_path: str,
        original_filename: str,
        config: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Submit a new job for processing.
        
        Args:
            video_path: Path to uploaded video file
            original_filename: Original filename from upload
            config: Processing configuration
            
        Returns:
            Job ID
        """
        try:
            # Create job
            job_info = self.job_service.create_job(
                video_path=video_path,
                original_filename=original_filename,
                config=config
            )
            
            # Start processing
            self.job_service.job_processor.process_job(job_info.job_id)
            
            return job_info.job_id
            
        except Exception as e:
            logger.error(f"Failed to submit job: {e}")
            raise
    
    def wait_for_completion(
        self,
        job_id: str,
        timeout: Optional[int] = None,
        poll_interval: float = 1.0
    ) -> Optional[JobInfo]:
        """
        Wait for job completion.
        
        Args:
            job_id: Job ID
            timeout: Optional timeout in seconds
            poll_interval: Polling interval in seconds
            
        Returns:
            Job information when completed, or None if timeout
        """
        start_time = time.time()
        
        while True:
            # Check job status
            job = self.job_service.get_job(job_id)
            if not job:
                logger.warning(f"Job {job_id} not found")
                return None
            
            # Check if completed
            if job.status in [JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED]:
                return job
            
            # Check timeout
            if timeout and (time.time() - start_time) > timeout:
                logger.warning(f"Timeout waiting for job {job_id}")
                return None
            
            # Wait before next check
            time.sleep(poll_interval)
    
    def batch_submit(
        self,
        video_paths: List[str],
        original_filenames: List[str],
        config: Optional[Dict[str, Any]] = None
    ) -> List[str]:
        """
        Submit multiple jobs for batch processing.
        
        Args:
            video_paths: List of video file paths
            original_filenames: List of original filenames
            config: Processing configuration (shared across jobs)
            
        Returns:
            List of job IDs
        """
        if len(video_paths) != len(original_filenames):
            raise ValueError("video_paths and original_filenames must have same length")
        
        job_ids = []
        
        for video_path, filename in zip(video_paths, original_filenames):
            try:
                job_id = self.submit_job(video_path, filename, config)
                job_ids.append(job_id)
                
            except Exception as e:
                logger.error(f"Failed to submit job for {filename}: {e}")
                # Continue with remaining files
        
        return job_ids
    
    def cleanup(self) -> None:
        """Cleanup manager resources."""
        self.job_service.cleanup()
        logger.info("Job manager cleanup completed")


def create_job_service() -> JobService:
    """Factory function to create a job service."""
    return JobService()


def create_job_manager() -> JobManager:
    """Factory function to create a job manager."""
    return JobManager()