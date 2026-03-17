"""
Result service for the shrimp counting system.

This module provides functionality for retrieving and managing shrimp counting results.
"""

import logging
from typing import Dict, Any, Optional, List
from datetime import datetime

from core.logging import get_logger
from core.config import config
from database.job_repository import JobRepositoryManager

# Create job repository instance
job_repository_manager = JobRepositoryManager()
job_repository = job_repository_manager.repository
from core.constants import JobStatus

logger = get_logger(__name__)


class ResultService:
    """
    Service for managing shrimp counting results.
    
    Provides functionality to retrieve job results and handle result-related operations.
    """
    
    def __init__(self):
        """Initialize the result service."""
        logger.info("ResultService initialized")
    
    def get_job_result(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get shrimp counting result for a job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job result data or None if not found
        """
        try:
            # Get job from repository
            job = job_repository.get_job(job_id)
            
            if not job:
                logger.warning(f"Job not found for result retrieval: {job_id}")
                return None
            
            # Check job status
            if job.status == JobStatus.UPLOADED:
                return {
                    "job_id": job_id,
                    "status": "uploaded",
                    "message": "Video uploaded, waiting for processing to start"
                }
            
            elif job.status == JobStatus.PROCESSING:
                return {
                    "job_id": job_id,
                    "status": "processing",
                    "message": "Shrimp counting is in progress"
                }
            
            elif job.status == JobStatus.COMPLETED:
                # Return completed result
                result = {
                    "job_id": job_id,
                    "status": "completed",
                    "shrimp_count": job.shrimp_count,
                    "frames_processed": job.progress.get("total_frames", 0) if job.progress else 0,
                    "processing_time": job.processing_time,
                    "created_at": job.created_at.isoformat(),
                    "completed_at": job.updated_at.isoformat()
                }
                
                # Add additional result details if available
                if job.progress:
                    result.update({
                        "total_frames": job.progress.get("total_frames", 0),
                        "detection_accuracy": job.progress.get("detection_accuracy"),
                        "tracking_accuracy": job.progress.get("tracking_accuracy"),
                        "confidence_scores": job.progress.get("confidence_scores")
                    })
                
                logger.info(f"Job result retrieved: {job_id} -> {job.shrimp_count} shrimp")
                return result
            
            elif job.status == JobStatus.FAILED:
                return {
                    "job_id": job_id,
                    "status": "failed",
                    "error_message": job.error_message,
                    "message": "Shrimp counting failed"
                }
            
            else:
                logger.warning(f"Unknown job status for {job_id}: {job.status}")
                return {
                    "job_id": job_id,
                    "status": job.status.value,
                    "message": f"Job in unknown state: {job.status.value}"
                }
                
        except Exception as e:
            logger.error(f"Error retrieving job result for {job_id}: {e}")
            return {
                "job_id": job_id,
                "status": "error",
                "error_message": str(e),
                "message": "Failed to retrieve job result"
            }
    
    def list_job_results(
        self,
        status: Optional[str] = None,
        limit: int = 20,
        offset: int = 0
    ) -> List[Dict[str, Any]]:
        """
        List job results with optional filtering.
        
        Args:
            status: Filter by job status
            limit: Maximum number of results to return
            offset: Number of results to skip
            
        Returns:
            List of job results
        """
        try:
            # Convert string status to JobStatus enum if provided
            job_status = None
            if status:
                try:
                    job_status = JobStatus(status)
                except ValueError:
                    logger.warning(f"Invalid status filter: {status}")
                    return []
            
            # Get jobs from repository
            jobs = job_repository.get_jobs(status=job_status, limit=limit, offset=offset)
            
            # Convert to result format
            results = []
            for job in jobs:
                result = self._job_to_result(job)
                results.append(result)
            
            logger.info(f"Listed {len(results)} job results")
            return results
            
        except Exception as e:
            logger.error(f"Error listing job results: {e}")
            return []
    
    def get_job_statistics(self) -> Dict[str, Any]:
        """
        Get job statistics.
        
        Returns:
            Job statistics
        """
        try:
            # Get job counts by status
            total_jobs = job_repository.get_job_count()
            
            status_counts = {}
            for status in JobStatus:
                count = job_repository.get_job_count(status=status)
                status_counts[status.value] = count
            
            # Get average processing time
            avg_processing_time = job_repository.get_average_processing_time()
            
            stats = {
                "total_jobs": total_jobs,
                "status_breakdown": status_counts,
                "average_processing_time": avg_processing_time,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            logger.info("Job statistics retrieved")
            return stats
            
        except Exception as e:
            logger.error(f"Error getting job statistics: {e}")
            return {
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
    
    def delete_job_result(self, job_id: str) -> bool:
        """
        Delete a job result.
        
        Args:
            job_id: Job identifier
            
        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            # Delete job from repository
            success = job_repository.delete_job(job_id)
            
            if success:
                logger.info(f"Job result deleted: {job_id}")
            else:
                logger.warning(f"Job result not found for deletion: {job_id}")
            
            return success
            
        except Exception as e:
            logger.error(f"Error deleting job result for {job_id}: {e}")
            return False
    
    def cleanup_old_results(self, max_age_days: int = 7) -> int:
        """
        Cleanup old job results.
        
        Args:
            max_age_days: Maximum age in days
            
        Returns:
            Number of results cleaned up
        """
        try:
            cutoff_time = datetime.utcnow()
            cutoff_time = cutoff_time.replace(day=cutoff_time.day - max_age_days)
            
            # Get old jobs
            old_jobs = job_repository.get_old_jobs(cutoff_time)
            
            deleted_count = 0
            for job in old_jobs:
                if job_repository.delete_job(job.job_id):
                    deleted_count += 1
            
            logger.info(f"Cleaned up {deleted_count} old job results")
            return deleted_count
            
        except Exception as e:
            logger.error(f"Error cleaning up old results: {e}")
            return 0
    
    def _job_to_result(self, job) -> Dict[str, Any]:
        """
        Convert job model to result format.
        
        Args:
            job: Job model
            
        Returns:
            Result dictionary
        """
        result = {
            "job_id": job.job_id,
            "status": job.status.value,
            "created_at": job.created_at.isoformat(),
            "updated_at": job.updated_at.isoformat()
        }
        
        # Add status-specific fields
        if job.status == JobStatus.COMPLETED:
            result.update({
                "shrimp_count": job.shrimp_count,
                "processing_time": job.processing_time,
                "frames_processed": job.progress.get("total_frames", 0) if job.progress else 0
            })
        elif job.status == JobStatus.FAILED:
            result["error_message"] = job.error_message
        
        return result


# Global result service instance
result_service = ResultService()