"""
Counting endpoints for the Shrimp Larvae Counting API.

This module provides endpoints for shrimp counting operations including
single image processing, video processing, and batch processing.
"""

from typing import Dict, Any
from fastapi import APIRouter, HTTPException, BackgroundTasks, UploadFile, File
from datetime import datetime
import uuid
import time

from api.schemas.request_models import (
    ShrimpCountingRequest,
    BatchCountingRequest,
    VideoProcessingRequest
)
from api.schemas.response_models import (
    ShrimpCountingResponse,
    JobInfo,
    JobListResponse,
    ErrorResponse
)
from services.video_storage_service import video_storage_service
from services.counting_service import counting_service
from workers.async_tasks import enqueue_shrimp_counting_job
from monitoring import (
    metrics,
    track_api_request,
    track_job_completion,
    update_queue_metrics,
    update_system_resource_metrics,
    record_health_check
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/count", response_model=Dict[str, Any])
async def count_shrimp(
    request: ShrimpCountingRequest,
    background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    """
    Count shrimp in an image or video.
    
    Args:
        request: Shrimp counting request
        background_tasks: Background task manager
        
    Returns:
        Job creation response
    """
    try:
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Create job info
        job_info = {
            "job_id": job_id,
            "status": "pending",
            "input_type": request.input_type.value,
            "input_data": request.input_data,
            "counting_mode": request.counting_mode.value,
            "confidence_threshold": request.confidence_threshold,
            "metadata": request.metadata or {},
            "created_at": datetime.utcnow(),
            "user_id": request.user_id
        }
        
        # Add background task for processing
        background_tasks.add_task(
            process_counting_job,
            job_id,
            request
        )
        
        logger.info(f"Created counting job: {job_id}")
        
        return {
            "job_id": job_id,
            "status": "pending",
            "message": "Shrimp counting job created successfully",
            "estimated_processing_time": 10.0,
            "created_at": datetime.utcnow()
        }
        
    except Exception as e:
        logger.error(f"Error creating counting job: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to create counting job",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/job/{job_id}", response_model=JobInfo)
async def get_job_status(job_id: str) -> JobInfo:
    """
    Get the status of a counting job.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Job information
    """
    try:
        # Mock job info for now - in a real implementation, this would query a database
        job_info = JobInfo(
            job_id=job_id,
            status="completed",
            input_type="single_image",
            input_data="sample_image.jpg",
            counting_mode="detection",
            confidence_threshold=0.5,
            metadata={},
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
            user_id="test_user"
        )
        
        return job_info
        
    except Exception as e:
        logger.error(f"Error getting job status for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to get job status",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/jobs", response_model=JobListResponse)
async def list_jobs(
    status: str = None,
    limit: int = 100,
    offset: int = 0
) -> JobListResponse:
    """
    List counting jobs with optional filtering.
    
    Args:
        status: Filter by job status
        limit: Maximum number of jobs to return
        offset: Number of jobs to skip
        
    Returns:
        List of jobs with pagination info
    """
    try:
        # Mock job list for now - in a real implementation, this would query a database
        mock_jobs = [
            JobInfo(
                job_id=f"job_{i}",
                status="completed",
                input_type="single_image",
                input_data=f"image_{i}.jpg",
                counting_mode="detection",
                confidence_threshold=0.5,
                metadata={},
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
                user_id="test_user"
            )
            for i in range(5)
        ]
        
        return JobListResponse(
            jobs=mock_jobs,
            total=len(mock_jobs),
            limit=limit,
            offset=offset,
            has_more=False
        )
        
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to list jobs",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.delete("/job/{job_id}")
async def cancel_job(job_id: str) -> Dict[str, str]:
    """
    Cancel a running or pending counting job.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Cancellation confirmation message
    """
    try:
        # Mock cancellation for now - in a real implementation, this would update job status
        logger.info(f"Cancelled job: {job_id}")
        
        return {
            "message": f"Job {job_id} has been cancelled",
            "job_id": job_id,
            "status": "cancelled"
        }
        
    except Exception as e:
        logger.error(f"Error cancelling job {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to cancel job",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.post("/batch", response_model=Dict[str, Any])
async def batch_count_shrimp(
    request: BatchCountingRequest,
    background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    """
    Count shrimp in a batch of images.
    
    Args:
        request: Batch counting request
        background_tasks: Background task manager
        
    Returns:
        Job creation response
    """
    try:
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Create job info
        job_info = {
            "job_id": job_id,
            "status": "pending",
            "input_type": "batch",
            "input_files": request.input_files,
            "batch_size": request.batch_size,
            "counting_mode": request.counting_mode.value,
            "confidence_threshold": request.confidence_threshold,
            "enable_parallel_processing": request.enable_parallel_processing,
            "metadata": request.metadata or {},
            "created_at": datetime.utcnow(),
            "user_id": request.user_id
        }
        
        # Add background task for processing
        background_tasks.add_task(
            process_batch_job,
            job_id,
            request
        )
        
        logger.info(f"Created batch counting job: {job_id}")
        
        return {
            "job_id": job_id,
            "status": "pending",
            "message": "Batch counting job created successfully",
            "estimated_processing_time": len(request.input_files) * 2.0,
            "created_at": datetime.utcnow()
        }
        
    except Exception as e:
        logger.error(f"Error creating batch counting job: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to create batch counting job",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.post("/video", response_model=Dict[str, Any])
async def video_count_shrimp(
    request: VideoProcessingRequest,
    background_tasks: BackgroundTasks
) -> Dict[str, Any]:
    """
    Count shrimp in a video.
    
    Args:
        request: Video processing request
        background_tasks: Background task manager
        
    Returns:
        Job creation response
    """
    try:
        # Generate job ID
        job_id = str(uuid.uuid4())
        
        # Create job info
        job_info = {
            "job_id": job_id,
            "status": "pending",
            "input_type": "video",
            "video_url": request.video_url,
            "video_format": request.video_format,
            "frame_rate": request.frame_rate,
            "start_time": request.start_time,
            "end_time": request.end_time,
            "skip_frames": request.skip_frames,
            "counting_mode": request.counting_mode.value,
            "confidence_threshold": request.confidence_threshold,
            "enable_tracking": request.enable_tracking,
            "tracking_algorithm": request.tracking_algorithm,
            "enable_temporal_averaging": request.enable_temporal_averaging,
            "temporal_window_size": request.temporal_window_size,
            "metadata": request.metadata or {},
            "created_at": datetime.utcnow(),
            "user_id": request.user_id
        }
        
        # Add background task for processing
        background_tasks.add_task(
            process_video_job,
            job_id,
            request
        )
        
        logger.info(f"Created video counting job: {job_id}")
        
        return {
            "job_id": job_id,
            "status": "pending",
            "message": "Video counting job created successfully",
            "estimated_processing_time": 30.0,
            "created_at": datetime.utcnow()
        }
        
    except Exception as e:
        logger.error(f"Error creating video counting job: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to create video counting job",
                "details": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.post("/start-counting", response_model=Dict[str, Any])
async def start_shrimp_counting(
    request: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Start shrimp counting job for an uploaded video.
    
    Args:
        request: Request containing job_id
        
    Returns:
        Job status response
    """
    try:
        job_id = request.get("job_id")
        
        if not job_id:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Missing job_id",
                    "message": "job_id is required in request body",
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
        # Enqueue counting job using CountingService
        result = counting_service.enqueue_counting_job(
            job_id=job_id,
            confidence_threshold=0.5,
            enable_tracking=True,
            enable_temporal_averaging=True
        )
        
        # Check if job was successfully enqueued
        if result.get("status") == "queued":
            logger.info(f"Shrimp counting job started: {job_id}")
            
            return {
                "job_id": job_id,
                "status": "processing",
                "message": "Shrimp counting job started successfully",
                "celery_task_id": result.get("celery_task_id"),
                "queued_time": result.get("queued_time"),
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            # Job failed to enqueue
            error_msg = result.get("error", "Unknown error")
            logger.error(f"Failed to start shrimp counting job {job_id}: {error_msg}")
            
            raise HTTPException(
                status_code=500,
                detail={
                    "error": "Failed to start counting job",
                    "message": error_msg,
                    "job_id": job_id,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting shrimp counting job: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to start counting job",
                "message": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/result/{job_id}", response_model=Dict[str, Any])
async def get_shrimp_counting_result(job_id: str) -> Dict[str, Any]:
    """
    Retrieve shrimp counting results for a job.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Job result with shrimp count and processing information
    """
    try:
        # Get result from ResultService
        result = result_service.get_job_result(job_id)
        
        if not result:
            logger.warning(f"Job result not found: {job_id}")
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "Job not found",
                    "message": f"Job {job_id} not found or result not available",
                    "job_id": job_id,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
        logger.info(f"Job result retrieved: {job_id}")
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving job result for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to retrieve job result",
                "message": str(e),
                "job_id": job_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.get("/results", response_model=Dict[str, Any])
async def list_shrimp_counting_results(
    status: str = None,
    limit: int = 20,
    offset: int = 0
) -> Dict[str, Any]:
    """
    List shrimp counting results with optional filtering.
    
    Args:
        status: Filter by job status
        limit: Maximum number of results to return
        offset: Number of results to skip
        
    Returns:
        List of job results with pagination info
    """
    try:
        # Get results from ResultService
        results = result_service.list_job_results(
            status=status,
            limit=limit,
            offset=offset
        )
        
        # Get total count for pagination
        total_count = job_repository.get_job_count()
        
        logger.info(f"Listed {len(results)} job results")
        
        return {
            "results": results,
            "total": total_count,
            "limit": limit,
            "offset": offset,
            "has_more": offset + limit < total_count,
            "timestamp": datetime.utcnow().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error listing job results: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to list job results",
                "message": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.delete("/result/{job_id}")
async def delete_shrimp_counting_result(job_id: str) -> Dict[str, Any]:
    """
    Delete a shrimp counting result.
    
    Args:
        job_id: Job identifier
        
    Returns:
        Deletion confirmation message
    """
    try:
        # Delete result using ResultService
        success = result_service.delete_job_result(job_id)
        
        if success:
            logger.info(f"Job result deleted: {job_id}")
            return {
                "message": f"Job result {job_id} has been deleted",
                "job_id": job_id,
                "status": "deleted",
                "timestamp": datetime.utcnow().isoformat()
            }
        else:
            logger.warning(f"Job result not found for deletion: {job_id}")
            raise HTTPException(
                status_code=404,
                detail={
                    "error": "Job not found",
                    "message": f"Job {job_id} not found for deletion",
                    "job_id": job_id,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting job result for {job_id}: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to delete job result",
                "message": str(e),
                "job_id": job_id,
                "timestamp": datetime.utcnow().isoformat()
            }
        )


@router.post("/upload-video", response_model=Dict[str, Any])
async def upload_video(
    file: UploadFile = File(...),
    background_tasks: BackgroundTasks = BackgroundTasks()
) -> Dict[str, Any]:
    """
    Upload a shrimp counting video file.
    
    Args:
        file: Uploaded video file (multipart/form-data)
        background_tasks: Background task manager
        
    Returns:
        Upload confirmation with job ID
    """
    try:
        # Validate file type
        allowed_video_types = ["mp4", "mov", "avi"]
        file_extension = file.filename.split(".")[-1].lower()
        
        if file_extension not in allowed_video_types:
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Unsupported video format",
                    "message": f"Only {allowed_video_types} formats are supported",
                    "filename": file.filename,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
        # Read file content
        file_content = await file.read()
        
        # Validate file size
        max_size_bytes = config.storage.max_file_size_mb * 1024 * 1024
        if len(file_content) > max_size_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "File too large",
                    "message": f"File size {len(file_content)} bytes exceeds maximum {max_size_bytes} bytes",
                    "filename": file.filename,
                    "timestamp": datetime.utcnow().isoformat()
                }
            )
        
        # Save video using VideoStorageService
        storage_result = video_storage_service.save_video(
            file_content=file_content,
            filename=file.filename
        )
        
        # Generate job ID for processing
        job_id = storage_result["job_id"]
        
        # Enqueue Celery task for video processing
        try:
            celery_task_id = enqueue_shrimp_counting_job(
                job_id=job_id,
                video_path=storage_result["stored_path"],
                confidence_threshold=0.5,
                enable_tracking=True,
                enable_temporal_averaging=True
            )
            
            logger.info(f"Video processing enqueued: {job_id} -> {celery_task_id}")
            
        except Exception as e:
            logger.error(f"Failed to enqueue video processing for {job_id}: {e}")
            # Fallback to background task if Celery fails
            background_tasks.add_task(
                process_uploaded_video,
                job_id,
                storage_result["stored_path"]
            )
        
        logger.info(
            f"Video uploaded successfully: "
            f"job_id={job_id}, "
            f"filename={file.filename}, "
            f"size={storage_result['file_size_mb']}MB"
        )
        
        return {
            "job_id": job_id,
            "video_name": file.filename,
            "status": "uploaded",
            "file_size_mb": storage_result["file_size_mb"],
            "stored_path": storage_result["stored_path"],
            "upload_time": datetime.utcnow().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading video: {e}")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Failed to upload video",
                "message": str(e),
                "filename": file.filename if 'file' in locals() else "unknown",
                "timestamp": datetime.utcnow().isoformat()
            }
        )


# Background task functions
async def process_counting_job(job_id: str, request: ShrimpCountingRequest):
    """Process a single counting job."""
    try:
        logger.info(f"Processing counting job: {job_id}")
        
        # Simulate processing time
        import asyncio
        await asyncio.sleep(2.0)
        
        logger.info(f"Completed counting job: {job_id}")
        
    except Exception as e:
        logger.error(f"Error processing counting job {job_id}: {e}")


async def process_batch_job(job_id: str, request: BatchCountingRequest):
    """Process a batch counting job."""
    try:
        logger.info(f"Processing batch counting job: {job_id}")
        
        # Simulate processing time
        import asyncio
        await asyncio.sleep(len(request.input_files) * 1.0)
        
        logger.info(f"Completed batch counting job: {job_id}")
        
    except Exception as e:
        logger.error(f"Error processing batch job {job_id}: {e}")


async def process_video_job(job_id: str, request: VideoProcessingRequest):
    """Process a video counting job."""
    try:
        logger.info(f"Processing video counting job: {job_id}")
        
        # Simulate processing time
        import asyncio
        await asyncio.sleep(5.0)
        
        logger.info(f"Completed video counting job: {job_id}")
        
    except Exception as e:
        logger.error(f"Error processing video job {job_id}: {e}")


async def process_uploaded_video(job_id: str, video_path: str):
    """Process an uploaded video file."""
    try:
        logger.info(f"Processing uploaded video: {job_id} at {video_path}")
        
        # Simulate video processing time
        import asyncio
        await asyncio.sleep(10.0)
        
        logger.info(f"Completed processing uploaded video: {job_id}")
        
    except Exception as e:
        logger.error(f"Error processing uploaded video {job_id}: {e}")


# Import logging after function definitions to avoid circular import
import logging