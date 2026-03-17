"""
Asynchronous tasks for shrimp counting operations using Celery.

This module provides Celery tasks for processing shrimp counting jobs in the background.
"""

import logging
import traceback
from datetime import datetime
from typing import Dict, Any, Optional

from celery import Celery
from celery.exceptions import Retry

from core.logging import get_logger
from core.config import config
from services.video_storage_service import video_storage_service
from counting.counting_pipeline import ShrimpCountingPipeline
from services.result_service import result_service
from database.job_repository import job_repository
from monitoring import (
    metrics,
    track_job_completion,
    track_video_processing,
    update_system_resource_metrics,
    update_gpu_resource_metrics
)

logger = get_logger(__name__)

# Initialize Celery app
celery_app = Celery(
    'shrimp_counting',
    broker=config.celery.broker_url,
    backend=config.celery.result_backend
)

# Configure Celery settings
celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='UTC',
    enable_utc=True,
    task_routes={
        'workers.async_tasks.process_shrimp_counting': {
            'queue': 'counting',
            'routing_key': 'counting.shrimp'
        },
        'workers.async_tasks.process_batch_counting': {
            'queue': 'batch',
            'routing_key': 'counting.batch'
        }
    },
    task_default_queue='default',
    task_default_routing_key='default',
    task_default_exchange='shrimp_counting',
    task_default_exchange_type='direct',
    worker_prefetch_multiplier=1,
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_retry_backoff=True,
    task_retry_backoff_max=600,  # 10 minutes max backoff
    task_max_retries=3
)


@celery_app.task(bind=True, max_retries=3)
def process_shrimp_counting(self, job_id: str, video_path: str, **kwargs) -> Dict[str, Any]:
    """
    Process shrimp counting for a single video file.
    
    Args:
        job_id: Unique job identifier
        video_path: Path to the video file
        **kwargs: Additional processing parameters
        
    Returns:
        Dictionary containing counting results
        
    Raises:
        Retry: If task should be retried
    """
    try:
        logger.info(f"Starting shrimp counting job: {job_id}")
        
        # Update job status to processing
        job_repository.update_job_status(job_id, "processing", {
            "start_time": datetime.utcnow().isoformat(),
            "video_path": video_path
        })
        
        # Load video and run counting pipeline with metrics tracking
        logger.info(f"Loading video for job {job_id}: {video_path}")
        
        # Initialize counting pipeline
        pipeline = ShrimpCountingPipeline()
        
        # Process video with metrics tracking
        logger.info(f"Running counting pipeline for job {job_id}")
        with track_job_completion("celery_shrimp_counting") as job_context:
            results = pipeline.process_video(video_path, **kwargs)
            
            # Update system metrics
            update_system_resource_metrics()
            update_gpu_resource_metrics()
        
        # Store results
        logger.info(f"Storing results for job {job_id}")
        result_service.store_counting_result(job_id, results)
        
        # Update job status to completed
        job_repository.update_job_status(job_id, "completed", {
            "end_time": datetime.utcnow().isoformat(),
            "result_id": results.get("result_id"),
            "count": results.get("total_count", 0)
        })
        
        logger.info(f"Shrimp counting job completed successfully: {job_id}")
        
        return {
            "job_id": job_id,
            "status": "completed",
            "result_id": results.get("result_id"),
            "total_count": results.get("total_count", 0),
            "processing_time": results.get("processing_time", 0),
            "video_path": video_path
        }
        
    except Exception as e:
        logger.error(f"Error processing shrimp counting job {job_id}: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Update job status to failed
        job_repository.update_job_status(job_id, "failed", {
            "error_message": str(e),
            "error_time": datetime.utcnow().isoformat()
        })
        
        # Retry logic
        retry_count = self.request.retries
        if retry_count < self.max_retries:
            logger.warning(f"Retrying shrimp counting job {job_id} (attempt {retry_count + 1})")
            raise self.retry(exc=e, countdown=60 * (retry_count + 1))  # Exponential backoff
        
        logger.error(f"Shrimp counting job {job_id} failed after {self.max_retries} retries")
        return {
            "job_id": job_id,
            "status": "failed",
            "error_message": str(e),
            "retry_count": retry_count
        }


@celery_app.task(bind=True, max_retries=3)
def process_batch_counting(self, job_id: str, image_paths: list, **kwargs) -> Dict[str, Any]:
    """
    Process shrimp counting for a batch of images.
    
    Args:
        job_id: Unique job identifier
        image_paths: List of image file paths
        **kwargs: Additional processing parameters
        
    Returns:
        Dictionary containing batch counting results
        
    Raises:
        Retry: If task should be retried
    """
    try:
        logger.info(f"Starting batch counting job: {job_id}")
        
        # Update job status to processing
        job_repository.update_job_status(job_id, "processing", {
            "start_time": datetime.utcnow().isoformat(),
            "image_count": len(image_paths)
        })
        
        # Initialize counting pipeline
        pipeline = ShrimpCountingPipeline()
        
        # Process each image
        results = []
        total_count = 0
        
        for i, image_path in enumerate(image_paths):
            logger.info(f"Processing image {i+1}/{len(image_paths)} for job {job_id}: {image_path}")
            
            try:
                # Process single image
                image_result = pipeline.process_image(image_path, **kwargs)
                results.append(image_result)
                total_count += image_result.get("count", 0)
                
                # Update progress
                progress = {
                    "processed_images": i + 1,
                    "total_images": len(image_paths),
                    "current_image": image_path,
                    "current_count": image_result.get("count", 0),
                    "total_count": total_count
                }
                job_repository.update_job_status(job_id, "processing", progress)
                
            except Exception as e:
                logger.error(f"Error processing image {image_path} for job {job_id}: {e}")
                # Continue processing other images
                results.append({
                    "image_path": image_path,
                    "status": "failed",
                    "error": str(e)
                })
        
        # Store batch results
        batch_results = {
            "job_id": job_id,
            "image_count": len(image_paths),
            "total_count": total_count,
            "individual_results": results,
            "processing_time": 0  # Calculate actual time
        }
        
        logger.info(f"Storing batch results for job {job_id}")
        result_service.store_batch_result(job_id, batch_results)
        
        # Update job status to completed
        job_repository.update_job_status(job_id, "completed", {
            "end_time": datetime.utcnow().isoformat(),
            "result_id": batch_results.get("result_id"),
            "total_count": total_count,
            "processed_images": len(image_paths)
        })
        
        logger.info(f"Batch counting job completed successfully: {job_id}")
        
        return {
            "job_id": job_id,
            "status": "completed",
            "result_id": batch_results.get("result_id"),
            "total_count": total_count,
            "processed_images": len(image_paths),
            "image_paths": image_paths
        }
        
    except Exception as e:
        logger.error(f"Error processing batch counting job {job_id}: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        
        # Update job status to failed
        job_repository.update_job_status(job_id, "failed", {
            "error_message": str(e),
            "error_time": datetime.utcnow().isoformat()
        })
        
        # Retry logic
        retry_count = self.request.retries
        if retry_count < self.max_retries:
            logger.warning(f"Retrying batch counting job {job_id} (attempt {retry_count + 1})")
            raise self.retry(exc=e, countdown=60 * (retry_count + 1))  # Exponential backoff
        
        logger.error(f"Batch counting job {job_id} failed after {self.max_retries} retries")
        return {
            "job_id": job_id,
            "status": "failed",
            "error_message": str(e),
            "retry_count": retry_count
        }


@celery_app.task(bind=True)
def cleanup_old_jobs(self, max_age_days: int = 7) -> Dict[str, Any]:
    """
    Clean up old completed and failed jobs.
    
    Args:
        max_age_days: Maximum age in days before cleanup
        
    Returns:
        Dictionary with cleanup statistics
    """
    try:
        logger.info(f"Starting job cleanup for jobs older than {max_age_days} days")
        
        # Get old jobs
        old_jobs = job_repository.get_old_jobs(max_age_days)
        
        cleaned_count = 0
        cleaned_size = 0
        errors = []
        
        for job in old_jobs:
            try:
                job_id = job.get("job_id")
                
                # Delete video files
                video_deleted = video_storage_service.delete_video(job_id)
                
                # Delete job from database
                job_repository.delete_job(job_id)
                
                if video_deleted:
                    cleaned_count += 1
                    logger.info(f"Cleaned up job: {job_id}")
                
            except Exception as e:
                error_msg = f"Failed to cleanup job {job.get('job_id')}: {e}"
                errors.append(error_msg)
                logger.error(error_msg)
        
        logger.info(f"Job cleanup completed: {cleaned_count} jobs cleaned")
        
        return {
            "cleaned_count": cleaned_count,
            "errors": errors,
            "cleanup_age_days": max_age_days,
            "completed_at": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error during job cleanup: {e}")
        return {
            "cleaned_count": 0,
            "errors": [str(e)],
            "cleanup_age_days": max_age_days,
            "completed_at": datetime.utcnow().isoformat()
        }


@celery_app.task(bind=True)
def health_check(self) -> Dict[str, Any]:
    """
    Health check task for Celery workers.
    
    Returns:
        Dictionary with health status
    """
    try:
        logger.debug("Running health check task")
        
        # Check if we can access the database
        db_status = job_repository.health_check()
        
        # Check if we can access storage
        storage_status = video_storage_service.list_videos()
        
        return {
            "status": "healthy",
            "timestamp": datetime.utcnow().isoformat(),
            "database": db_status,
            "storage": {
                "total_videos": storage_status.get("total_count", 0),
                "total_size_mb": storage_status.get("total_size_mb", 0)
            }
        }
        
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.utcnow().isoformat()
        }


# Task registration for monitoring
TASKS = {
    'process_shrimp_counting': process_shrimp_counting,
    'process_batch_counting': process_batch_counting,
    'cleanup_old_jobs': cleanup_old_jobs,
    'health_check': health_check
}


def get_task_status(task_id: str) -> Dict[str, Any]:
    """
    Get the status of a Celery task.
    
    Args:
        task_id: Celery task ID
        
    Returns:
        Dictionary with task status information
    """
    try:
        result = celery_app.AsyncResult(task_id)
        
        return {
            "task_id": task_id,
            "status": result.status,
            "ready": result.ready(),
            "successful": result.successful() if result.ready() else None,
            "result": result.result if result.ready() else None,
            "traceback": result.traceback if result.failed() else None
        }
        
    except Exception as e:
        logger.error(f"Error getting task status for {task_id}: {e}")
        return {
            "task_id": task_id,
            "status": "unknown",
            "error": str(e)
        }


def enqueue_shrimp_counting_job(job_id: str, video_path: str, **kwargs) -> str:
    """
    Enqueue a shrimp counting job.
    
    Args:
        job_id: Unique job identifier
        video_path: Path to the video file
        **kwargs: Additional processing parameters
        
    Returns:
        Celery task ID
    """
    try:
        logger.info(f"Enqueuing shrimp counting job: {job_id}")
        
        # Update job status to queued
        job_repository.update_job_status(job_id, "queued", {
            "queued_time": datetime.utcnow().isoformat(),
            "video_path": video_path
        })
        
        # Enqueue task
        task = process_shrimp_counting.apply_async(
            args=[job_id, video_path],
            kwargs=kwargs,
            queue='counting'
        )
        
        logger.info(f"Shrimp counting job enqueued: {job_id} -> {task.id}")
        
        # Update job with task ID
        job_repository.update_job_status(job_id, "queued", {
            "celery_task_id": task.id
        })
        
        return task.id
        
    except Exception as e:
        logger.error(f"Error enqueuing shrimp counting job {job_id}: {e}")
        
        # Update job status to failed
        job_repository.update_job_status(job_id, "failed", {
            "error_message": f"Failed to enqueue job: {e}",
            "error_time": datetime.utcnow().isoformat()
        })
        
        raise


def enqueue_batch_counting_job(job_id: str, image_paths: list, **kwargs) -> str:
    """
    Enqueue a batch counting job.
    
    Args:
        job_id: Unique job identifier
        image_paths: List of image file paths
        **kwargs: Additional processing parameters
        
    Returns:
        Celery task ID
    """
    try:
        logger.info(f"Enqueuing batch counting job: {job_id}")
        
        # Update job status to queued
        job_repository.update_job_status(job_id, "queued", {
            "queued_time": datetime.utcnow().isoformat(),
            "image_count": len(image_paths)
        })
        
        # Enqueue task
        task = process_batch_counting.apply_async(
            args=[job_id, image_paths],
            kwargs=kwargs,
            queue='batch'
        )
        
        logger.info(f"Batch counting job enqueued: {job_id} -> {task.id}")
        
        # Update job with task ID
        job_repository.update_job_status(job_id, "queued", {
            "celery_task_id": task.id
        })
        
        return task.id
        
    except Exception as e:
        logger.error(f"Error enqueuing batch counting job {job_id}: {e}")
        
        # Update job status to failed
        job_repository.update_job_status(job_id, "failed", {
            "error_message": f"Failed to enqueue job: {e}",
            "error_time": datetime.utcnow().isoformat()
        })
        
        raise