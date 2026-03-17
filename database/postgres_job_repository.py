"""
PostgreSQL job repository for the shrimp counting system.

This module provides database operations for managing job information,
status tracking, and result storage using PostgreSQL and SQLAlchemy ORM.
"""

import logging
from typing import List, Optional, Dict, Any
from datetime import datetime
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy import create_engine, and_, or_, text
from sqlalchemy.exc import SQLAlchemyError

from core.logging import get_logger
from core.config import config
from database.models import CountingJob, JobResult, JobLog
from database.db_session import db_manager
from core.constants import JobStatus

logger = get_logger(__name__)


class PostgresJobRepository:
    """
    PostgreSQL repository for job database operations using SQLAlchemy ORM.
    
    Provides CRUD operations for shrimp counting jobs with PostgreSQL backend.
    """
    
    def __init__(self):
        """Initialize the PostgreSQL job repository."""
        logger.info("PostgresJobRepository initialized")
    
    def _get_session(self) -> Session:
        """Get a database session from the global manager."""
        return db_manager.get_session()
    
    def create_job(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Create a new job.
        
        Args:
            job_data: Job data dictionary
            
        Returns:
            Created job data
        """
        session = self._get_session()
        try:
            # Create job instance
            job = CountingJob(**job_data)
            
            # Add to database
            session.add(job)
            session.commit()
            session.refresh(job)
            
            logger.info(f"Job created: {job.job_id}")
            return job.to_dict()
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error creating job: {e}")
            raise
        except Exception as e:
            session.rollback()
            logger.error(f"Error creating job: {e}")
            raise
        finally:
            session.close()
    
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get a job by ID.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job data or None if not found
        """
        session = self._get_session()
        try:
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if job:
                logger.debug(f"Job retrieved: {job_id}")
                return job.to_dict()
            else:
                logger.warning(f"Job not found: {job_id}")
                return None
                
        except SQLAlchemyError as e:
            logger.error(f"Database error retrieving job {job_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error retrieving job {job_id}: {e}")
            return None
        finally:
            session.close()
    
    def update_job(self, job_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """
        Update a job.
        
        Args:
            job_id: Job identifier
            updates: Updates to apply
            
        Returns:
            Updated job data or None if not found
        """
        session = self._get_session()
        try:
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if not job:
                logger.warning(f"Cannot update job: {job_id} not found")
                return None
            
            # Update fields
            for key, value in updates.items():
                if hasattr(job, key):
                    setattr(job, key, value)
            
            job.updated_at = datetime.utcnow()
            session.commit()
            session.refresh(job)
            
            logger.info(f"Job updated: {job_id}")
            return job.to_dict()
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error updating job {job_id}: {e}")
            return None
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating job {job_id}: {e}")
            return None
        finally:
            session.close()
    
    def delete_job(self, job_id: str) -> bool:
        """
        Delete a job.
        
        Args:
            job_id: Job identifier
            
        Returns:
            True if deleted, False if not found
        """
        session = self._get_session()
        try:
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if job:
                session.delete(job)
                session.commit()
                logger.info(f"Job deleted: {job_id}")
                return True
            else:
                logger.warning(f"Cannot delete job: {job_id} not found")
                return False
                
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error deleting job {job_id}: {e}")
            return False
        except Exception as e:
            session.rollback()
            logger.error(f"Error deleting job {job_id}: {e}")
            return False
        finally:
            session.close()
    
    def list_jobs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        List jobs with optional status filter.
        
        Args:
            status: Filter by status (optional)
            
        Returns:
            List of jobs
        """
        session = self._get_session()
        try:
            query = session.query(CountingJob)
            
            if status:
                query = query.filter(CountingJob.status == status)
            
            jobs = query.all()
            job_list = [job.to_dict() for job in jobs]
            
            logger.info(f"Listed {len(job_list)} jobs")
            return job_list
            
        except SQLAlchemyError as e:
            logger.error(f"Database error listing jobs: {e}")
            return []
        except Exception as e:
            logger.error(f"Error listing jobs: {e}")
            return []
        finally:
            session.close()
    
    def update_job_status(self, job_id: str, status: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
        """
        Update job status.
        
        Args:
            job_id: Job identifier
            status: New status
            metadata: Additional metadata
            
        Returns:
            True if updated, False if job not found
        """
        session = self._get_session()
        try:
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if not job:
                logger.warning(f"Cannot update status: job {job_id} not found")
                return False
            
            # Update status and timestamps
            job.status = status
            job.updated_at = datetime.utcnow()
            
            # Update timestamps based on status
            if status == "queued":
                job.queued_time = datetime.utcnow()
            elif status == "processing":
                job.processing_start_time = datetime.utcnow()
            elif status == "completed":
                job.completed_time = datetime.utcnow()
            elif status == "failed":
                job.completed_time = datetime.utcnow()
            
            # Update metadata
            if metadata:
                if job.metadata_json is None:
                    job.metadata_json = {}
                job.metadata_json.update(metadata)
            
            session.commit()
            
            logger.info(f"Job status updated: {job_id} -> {status}")
            return True
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error updating job status for {job_id}: {e}")
            return False
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating job status for {job_id}: {e}")
            return False
        finally:
            session.close()
    
    def get_job_results(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get job results.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job results or None if not found
        """
        session = self._get_session()
        try:
            # Get job
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if not job:
                logger.warning(f"Job not found for results: {job_id}")
                return None
            
            # Get detailed results if available
            result = session.query(JobResult).filter(JobResult.job_id == job_id).first()
            
            # Combine job and result data
            job_data = job.to_dict()
            if result:
                job_data.update(result.to_dict())
            
            logger.debug(f"Job results retrieved: {job_id}")
            return job_data
            
        except SQLAlchemyError as e:
            logger.error(f"Database error retrieving job results for {job_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Error retrieving job results for {job_id}: {e}")
            return None
        finally:
            session.close()
    
    def store_job_results(self, job_id: str, results: Dict[str, Any]) -> bool:
        """
        Store job results.
        
        Args:
            job_id: Job identifier
            results: Results data
            
        Returns:
            True if stored successfully, False otherwise
        """
        session = self._get_session()
        try:
            # Update job with basic results
            job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
            
            if not job:
                logger.warning(f"Cannot store results: job {job_id} not found")
                return False
            
            # Update job with results
            job.shrimp_count = results.get("shrimp_count")
            job.frames_processed = results.get("frames_processed")
            job.processing_time = results.get("processing_time")
            job.status = "completed"
            job.completed_time = datetime.utcnow()
            job.updated_at = datetime.utcnow()
            
            # Store detailed results
            result = JobResult(
                result_id=f"result_{job_id}",
                job_id=job_id,
                total_shrimp_count=results.get("shrimp_count", 0),
                frame_analysis=results.get("frame_analysis"),
                tracking_data=results.get("tracking_data"),
                confidence_scores=results.get("confidence_scores"),
                total_frames=results.get("total_frames", 0),
                processed_frames=results.get("processed_frames", 0),
                skipped_frames=results.get("skipped_frames", 0),
                processing_duration=results.get("processing_time", 0),
                detection_accuracy=results.get("detection_accuracy"),
                tracking_accuracy=results.get("tracking_accuracy"),
                temporal_consistency=results.get("temporal_consistency")
            )
            
            session.add(result)
            session.commit()
            
            logger.info(f"Job results stored: {job_id}")
            return True
            
        except SQLAlchemyError as e:
            session.rollback()
            logger.error(f"Database error storing job results for {job_id}: {e}")
            return False
        except Exception as e:
            session.rollback()
            logger.error(f"Error storing job results for {job_id}: {e}")
            return False
        finally:
            session.close()
    
    def get_old_jobs(self, max_age_days: int = 7) -> List[Dict[str, Any]]:
        """
        Get old jobs for cleanup.
        
        Args:
            max_age_days: Maximum age in days
            
        Returns:
            List of old jobs
        """
        session = self._get_session()
        try:
            cutoff_time = datetime.utcnow()
            cutoff_time = cutoff_time.replace(day=cutoff_time.day - max_age_days)
            
            jobs = session.query(CountingJob).filter(
                and_(
                    CountingJob.status.in_(["completed", "failed"]),
                    CountingJob.completed_time < cutoff_time
                )
            ).all()
            
            job_list = [job.to_dict() for job in jobs]
            
            logger.info(f"Found {len(job_list)} old jobs for cleanup")
            return job_list
            
        except SQLAlchemyError as e:
            logger.error(f"Database error getting old jobs: {e}")
            return []
        except Exception as e:
            logger.error(f"Error getting old jobs: {e}")
            return []
        finally:
            session.close()
    
    def get_job_count(self, status: Optional[str] = None) -> int:
        """
        Get total count of jobs with optional filtering.
        
        Args:
            status: Filter by status (optional)
            
        Returns:
            Total job count
        """
        session = self._get_session()
        try:
            query = session.query(CountingJob)
            
            if status:
                query = query.filter(CountingJob.status == status)
            
            count = query.count()
            logger.debug(f"Job count: {count} (status: {status})")
            return count
            
        except SQLAlchemyError as e:
            logger.error(f"Database error getting job count: {e}")
            return 0
        except Exception as e:
            logger.error(f"Error getting job count: {e}")
            return 0
        finally:
            session.close()
    
    def get_average_processing_time(self) -> Optional[float]:
        """
        Get average processing time for completed jobs.
        
        Returns:
            Average processing time in seconds or None if no completed jobs
        """
        session = self._get_session()
        try:
            result = session.execute(
                text("SELECT AVG(processing_time) FROM counting_jobs WHERE status = :status AND processing_time IS NOT NULL"),
                {"status": "completed"}
            ).scalar()
            
            if result:
                avg_time = float(result)
                logger.debug(f"Average processing time: {avg_time:.2f} seconds")
                return avg_time
            
            return None
            
        except SQLAlchemyError as e:
            logger.error(f"Database error getting average processing time: {e}")
            return None
        except Exception as e:
            logger.error(f"Error getting average processing time: {e}")
            return None
        finally:
            session.close()
    
    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on the repository.
        
        Returns:
            Health check results
        """
        session = self._get_session()
        try:
            # Count jobs by status
            total_jobs = session.query(CountingJob).count()
            
            status_counts = {}
            for status in ["uploaded", "queued", "processing", "completed", "failed"]:
                count = session.query(CountingJob).filter(CountingJob.status == status).count()
                status_counts[status] = count
            
            # Check database connectivity
            session.execute(text("SELECT 1")).scalar()
            
            health_info = {
                "status": "healthy",
                "database": "PostgreSQL",
                "total_jobs": total_jobs,
                "status_breakdown": status_counts,
                "timestamp": datetime.utcnow().isoformat()
            }
            
            logger.debug("Health check completed")
            return health_info
            
        except SQLAlchemyError as e:
            logger.error(f"Database health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": f"Database error: {e}",
                "timestamp": datetime.utcnow().isoformat()
            }
        except Exception as e:
            logger.error(f"Health check failed: {e}")
            return {
                "status": "unhealthy",
                "error": str(e),
                "timestamp": datetime.utcnow().isoformat()
            }
        finally:
            session.close()


class PostgresJobRepositoryManager:
    """High-level PostgreSQL job repository manager."""
    
    def __init__(self):
        self.repository = PostgresJobRepository()
        
        logger.info("Initialized PostgreSQL job repository manager")
    
    def cleanup(self) -> None:
        """Cleanup repository resources."""
        logger.info("PostgreSQL job repository manager cleanup completed")


def create_postgres_job_repository() -> PostgresJobRepository:
    """Factory function to create a PostgreSQL job repository."""
    return PostgresJobRepository()


def create_postgres_job_repository_manager() -> PostgresJobRepositoryManager:
    """Factory function to create a PostgreSQL job repository manager."""
    return PostgresJobRepositoryManager()