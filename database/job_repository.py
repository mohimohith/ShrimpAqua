"""
Job repository for the shrimp counting system.

This module provides database operations for managing job information,
status tracking, and result storage using SQLite.
"""

import sqlite3
import json
import logging
from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from dataclasses import dataclass, asdict
from pathlib import Path

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus

logger = get_logger(__name__)


@dataclass
class JobModel:
    """Job data model for database operations."""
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


@dataclass
class JobProgressModel:
    """Job progress data model."""
    job_id: str
    current_step: str
    step_progress: float
    total_progress: float
    message: str
    updated_at: datetime


class JobRepository:
    """Repository for job database operations."""
    
    def __init__(self):
        self.db_path = Path(config.database.path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize database
        self._init_database()
        
        logger.info(f"Initialized job repository with database: {self.db_path}")
    
    def _init_database(self) -> None:
        """Initialize database schema."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Create jobs table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS jobs (
                        job_id TEXT PRIMARY KEY,
                        status TEXT NOT NULL,
                        created_at TIMESTAMP NOT NULL,
                        updated_at TIMESTAMP NOT NULL,
                        original_filename TEXT NOT NULL,
                        video_path TEXT NOT NULL,
                        shrimp_count INTEGER,
                        processing_time REAL,
                        error_message TEXT,
                        config TEXT,
                        progress TEXT
                    )
                ''')
                
                # Create indexes
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_jobs_status ON jobs(status)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_jobs_updated_at ON jobs(updated_at)')
                
                # Create job_progress table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS job_progress (
                        job_id TEXT PRIMARY KEY,
                        current_step TEXT NOT NULL,
                        step_progress REAL NOT NULL,
                        total_progress REAL NOT NULL,
                        message TEXT NOT NULL,
                        updated_at TIMESTAMP NOT NULL,
                        FOREIGN KEY (job_id) REFERENCES jobs (job_id)
                    )
                ''')
                
                conn.commit()
                logger.info("Database schema initialized successfully")
                
        except Exception as e:
            logger.error(f"Failed to initialize database: {e}")
            raise
    
    def create_job(self, job: JobModel) -> bool:
        """
        Create a new job.
        
        Args:
            job: Job model
            
        Returns:
            True if creation successful, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    INSERT INTO jobs (
                        job_id, status, created_at, updated_at,
                        original_filename, video_path, shrimp_count,
                        processing_time, error_message, config, progress
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    job.job_id,
                    job.status.value,
                    job.created_at,
                    job.updated_at,
                    job.original_filename,
                    job.video_path,
                    job.shrimp_count,
                    job.processing_time,
                    job.error_message,
                    json.dumps(job.config) if job.config else None,
                    json.dumps(job.progress) if job.progress else None
                ))
                
                conn.commit()
                logger.info(f"Created job {job.job_id}")
                return True
                
        except Exception as e:
            logger.error(f"Failed to create job {job.job_id}: {e}")
            return False
    
    def get_job(self, job_id: str) -> Optional[JobModel]:
        """
        Get job by ID.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job model or None if not found
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT job_id, status, created_at, updated_at,
                           original_filename, video_path, shrimp_count,
                           processing_time, error_message, config, progress
                    FROM jobs WHERE job_id = ?
                ''', (job_id,))
                
                row = cursor.fetchone()
                if row:
                    return self._row_to_job_model(row)
                
                return None
                
        except Exception as e:
            logger.error(f"Failed to get job {job_id}: {e}")
            return None
    
    def get_jobs(
        self,
        status: Optional[JobStatus] = None,
        limit: int = 20,
        offset: int = 0
    ) -> List[JobModel]:
        """
        Get list of jobs with optional filtering.
        
        Args:
            status: Filter by job status
            limit: Maximum number of jobs to return
            offset: Number of jobs to skip
            
        Returns:
            List of job models
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                query = '''
                    SELECT job_id, status, created_at, updated_at,
                           original_filename, video_path, shrimp_count,
                           processing_time, error_message, config, progress
                    FROM jobs
                '''
                params = []
                
                if status:
                    query += ' WHERE status = ?'
                    params.append(status.value)
                
                query += ' ORDER BY created_at DESC LIMIT ? OFFSET ?'
                params.extend([limit, offset])
                
                cursor.execute(query, params)
                
                jobs = []
                for row in cursor.fetchall():
                    jobs.append(self._row_to_job_model(row))
                
                return jobs
                
        except Exception as e:
            logger.error(f"Failed to get jobs: {e}")
            return []
    
    def get_job_count(self, status: Optional[JobStatus] = None) -> int:
        """
        Get total count of jobs with optional filtering.
        
        Args:
            status: Filter by job status
            
        Returns:
            Total job count
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                query = 'SELECT COUNT(*) FROM jobs'
                params = []
                
                if status:
                    query += ' WHERE status = ?'
                    params.append(status.value)
                
                cursor.execute(query, params)
                count = cursor.fetchone()[0]
                
                return count
                
        except Exception as e:
            logger.error(f"Failed to get job count: {e}")
            return 0
    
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
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    UPDATE jobs
                    SET status = ?, updated_at = ?, error_message = ?
                    WHERE job_id = ?
                ''', (status.value, datetime.utcnow(), error_message, job_id))
                
                conn.commit()
                
                if cursor.rowcount > 0:
                    logger.info(f"Updated job {job_id} status to {status.value}")
                    return True
                else:
                    logger.warning(f"Job {job_id} not found for status update")
                    return False
                
        except Exception as e:
            logger.error(f"Failed to update job {job_id} status: {e}")
            return False
    
    def update_job_progress(
        self,
        job_id: str,
        current_step: str,
        step_progress: float,
        total_progress: float,
        message: str
    ) -> bool:
        """
        Update job progress.
        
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
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Update or insert progress
                cursor.execute('''
                    INSERT OR REPLACE INTO job_progress (
                        job_id, current_step, step_progress, total_progress, message, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                ''', (job_id, current_step, step_progress, total_progress, message, datetime.utcnow()))
                
                conn.commit()
                
                logger.debug(f"Updated job {job_id} progress: {current_step} ({total_progress:.2%})")
                return True
                
        except Exception as e:
            logger.error(f"Failed to update job {job_id} progress: {e}")
            return False
    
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
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    UPDATE jobs
                    SET shrimp_count = ?, processing_time = ?, updated_at = ?
                    WHERE job_id = ?
                ''', (shrimp_count, processing_time, datetime.utcnow(), job_id))
                
                conn.commit()
                
                if cursor.rowcount > 0:
                    logger.info(f"Updated job {job_id} result: {shrimp_count} shrimp in {processing_time:.2f}s")
                    return True
                else:
                    logger.warning(f"Job {job_id} not found for result update")
                    return False
                
        except Exception as e:
            logger.error(f"Failed to update job {job_id} result: {e}")
            return False
    
    def update_job_video_path(self, job_id: str, video_path: str) -> bool:
        """
        Update job video path.
        
        Args:
            job_id: Job ID
            video_path: New video path
            
        Returns:
            True if update successful, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    UPDATE jobs
                    SET video_path = ?, updated_at = ?
                    WHERE job_id = ?
                ''', (video_path, datetime.utcnow(), job_id))
                
                conn.commit()
                
                if cursor.rowcount > 0:
                    logger.info(f"Updated job {job_id} video path")
                    return True
                else:
                    logger.warning(f"Job {job_id} not found for video path update")
                    return False
                
        except Exception as e:
            logger.error(f"Failed to update job {job_id} video path: {e}")
            return False
    
    def cancel_job(self, job_id: str) -> bool:
        """
        Cancel a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if cancellation successful, False otherwise
        """
        return self.update_job_status(job_id, JobStatus.CANCELLED)
    
    def retry_job(self, job_id: str) -> bool:
        """
        Retry a failed job by resetting its status.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if retry successful, False otherwise
        """
        return self.update_job_status(job_id, JobStatus.PENDING, error_message=None)
    
    def delete_job(self, job_id: str) -> bool:
        """
        Delete a job and its progress.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if deletion successful, False otherwise
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Delete progress first (foreign key constraint)
                cursor.execute('DELETE FROM job_progress WHERE job_id = ?', (job_id,))
                
                # Delete job
                cursor.execute('DELETE FROM jobs WHERE job_id = ?', (job_id,))
                
                conn.commit()
                
                if cursor.rowcount > 0:
                    logger.info(f"Deleted job {job_id}")
                    return True
                else:
                    logger.warning(f"Job {job_id} not found for deletion")
                    return False
                
        except Exception as e:
            logger.error(f"Failed to delete job {job_id}: {e}")
            return False
    
    def get_job_progress(self, job_id: str) -> Optional[JobProgressModel]:
        """
        Get job progress.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job progress model or None if not found
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT job_id, current_step, step_progress, total_progress, message, updated_at
                    FROM job_progress WHERE job_id = ?
                ''', (job_id,))
                
                row = cursor.fetchone()
                if row:
                    return JobProgressModel(
                        job_id=row[0],
                        current_step=row[1],
                        step_progress=row[2],
                        total_progress=row[3],
                        message=row[4],
                        updated_at=datetime.fromisoformat(row[5])
                    )
                
                return None
                
        except Exception as e:
            logger.error(f"Failed to get job {job_id} progress: {e}")
            return None
    
    def get_old_jobs(self, cutoff_date: datetime) -> List[JobModel]:
        """
        Get jobs older than cutoff date.
        
        Args:
            cutoff_date: Cutoff date
            
        Returns:
            List of old job models
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT job_id, status, created_at, updated_at,
                           original_filename, video_path, shrimp_count,
                           processing_time, error_message, config, progress
                    FROM jobs
                    WHERE updated_at < ? AND status IN (?, ?, ?)
                    ORDER BY updated_at
                ''', (cutoff_date, JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value))
                
                jobs = []
                for row in cursor.fetchall():
                    jobs.append(self._row_to_job_model(row))
                
                return jobs
                
        except Exception as e:
            logger.error(f"Failed to get old jobs: {e}")
            return []
    
    def get_average_processing_time(self) -> Optional[float]:
        """
        Get average processing time for completed jobs.
        
        Returns:
            Average processing time in seconds or None if no completed jobs
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute('''
                    SELECT AVG(processing_time)
                    FROM jobs
                    WHERE status = ? AND processing_time IS NOT NULL
                ''', (JobStatus.COMPLETED.value,))
                
                result = cursor.fetchone()
                if result and result[0]:
                    return float(result[0])
                
                return None
                
        except Exception as e:
            logger.error(f"Failed to get average processing time: {e}")
            return None
    
    def _row_to_job_model(self, row) -> JobModel:
        """Convert database row to JobModel."""
        return JobModel(
            job_id=row[0],
            status=JobStatus(row[1]),
            created_at=datetime.fromisoformat(row[2]),
            updated_at=datetime.fromisoformat(row[3]),
            original_filename=row[4],
            video_path=row[5],
            shrimp_count=row[6],
            processing_time=row[7],
            error_message=row[8],
            config=json.loads(row[9]) if row[9] else None,
            progress=json.loads(row[10]) if row[10] else None
        )
    
    def close(self) -> None:
        """Close database connection."""
        logger.info("Job repository closed")


class JobRepositoryManager:
    """High-level job repository manager."""
    
    def __init__(self):
        self.repository = JobRepository()
        
        logger.info("Initialized job repository manager")
    
    def cleanup(self) -> None:
        """Cleanup repository resources."""
        self.repository.close()
        logger.info("Job repository manager cleanup completed")


def create_job_repository() -> JobRepository:
    """Factory function to create a job repository."""
    return JobRepository()


def create_job_repository_manager() -> JobRepositoryManager:
    """Factory function to create a job repository manager."""
    return JobRepositoryManager()