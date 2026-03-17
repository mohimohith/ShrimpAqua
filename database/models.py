"""
SQLAlchemy models for the shrimp counting system.

This module defines the database models for storing shrimp counting jobs,
results, and related data using SQLAlchemy ORM.
"""

from datetime import datetime
from typing import Optional, Dict, Any
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, Boolean, JSON
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import validates
from sqlalchemy.sql import func

from core.logging import get_logger

logger = get_logger(__name__)

# Base class for all models
Base = declarative_base()


class CountingJob(Base):
    """
    SQLAlchemy model for shrimp counting jobs.
    
    Stores information about video processing jobs including status,
    results, and metadata.
    """
    
    __tablename__ = "counting_jobs"
    
    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(50), unique=True, index=True, nullable=False)
    
    # Job metadata
    video_path = Column(String(500), nullable=False)
    original_filename = Column(String(255), nullable=True)
    file_size_mb = Column(Float, nullable=True)
    
    # Job status and tracking
    status = Column(String(20), default="uploaded", index=True, nullable=False)
    celery_task_id = Column(String(100), nullable=True)
    
    # Processing parameters
    confidence_threshold = Column(Float, default=0.5)
    enable_tracking = Column(Boolean, default=True)
    enable_temporal_averaging = Column(Boolean, default=True)
    
    # Results
    shrimp_count = Column(Integer, nullable=True)
    frames_processed = Column(Integer, nullable=True)
    processing_time = Column(Float, nullable=True)
    
    # Error handling
    error_message = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    queued_time = Column(DateTime, nullable=True)
    processing_start_time = Column(DateTime, nullable=True)
    completed_time = Column(DateTime, nullable=True)
    
    # Additional metadata (JSON field for flexible storage)
    metadata_json = Column(JSON, nullable=True)
    
    @validates('status')
    def validate_status(self, key, status):
        """Validate job status values."""
        valid_statuses = ['uploaded', 'queued', 'processing', 'completed', 'failed']
        if status not in valid_statuses:
            raise ValueError(f"Invalid status: {status}. Must be one of: {valid_statuses}")
        return status
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert model instance to dictionary."""
        return {
            'id': self.id,
            'job_id': self.job_id,
            'video_path': self.video_path,
            'original_filename': self.original_filename,
            'file_size_mb': self.file_size_mb,
            'status': self.status,
            'celery_task_id': self.celery_task_id,
            'confidence_threshold': self.confidence_threshold,
            'enable_tracking': self.enable_tracking,
            'enable_temporal_averaging': self.enable_temporal_averaging,
            'shrimp_count': self.shrimp_count,
            'frames_processed': self.frames_processed,
            'processing_time': self.processing_time,
            'error_message': self.error_message,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None,
            'queued_time': self.queued_time.isoformat() if self.queued_time else None,
            'processing_start_time': self.processing_start_time.isoformat() if self.processing_start_time else None,
            'completed_time': self.completed_time.isoformat() if self.completed_time else None,
            'metadata_json': self.metadata_json
        }
    
    def __repr__(self):
        return f"<CountingJob(id={self.id}, job_id='{self.job_id}', status='{self.status}')>"


class JobResult(Base):
    """
    SQLAlchemy model for detailed job results.
    
    Stores comprehensive results and metrics for completed jobs.
    """
    
    __tablename__ = "job_results"
    
    # Primary key
    result_id = Column(String(50), primary_key=True, index=True)
    job_id = Column(String(50), nullable=False, index=True)
    
    # Result data
    total_shrimp_count = Column(Integer, nullable=False)
    frame_analysis = Column(JSON, nullable=True)
    tracking_data = Column(JSON, nullable=True)
    confidence_scores = Column(JSON, nullable=True)
    
    # Processing metrics
    total_frames = Column(Integer, nullable=False)
    processed_frames = Column(Integer, nullable=False)
    skipped_frames = Column(Integer, nullable=False, default=0)
    processing_duration = Column(Float, nullable=False)
    
    # Quality metrics
    detection_accuracy = Column(Float, nullable=True)
    tracking_accuracy = Column(Float, nullable=True)
    temporal_consistency = Column(Float, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert model instance to dictionary."""
        return {
            'result_id': self.result_id,
            'job_id': self.job_id,
            'total_shrimp_count': self.total_shrimp_count,
            'frame_analysis': self.frame_analysis,
            'tracking_data': self.tracking_data,
            'confidence_scores': self.confidence_scores,
            'total_frames': self.total_frames,
            'processed_frames': self.processed_frames,
            'skipped_frames': self.skipped_frames,
            'processing_duration': self.processing_duration,
            'detection_accuracy': self.detection_accuracy,
            'tracking_accuracy': self.tracking_accuracy,
            'temporal_consistency': self.temporal_consistency,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'updated_at': self.updated_at.isoformat() if self.updated_at else None
        }
    
    def __repr__(self):
        return f"<JobResult(result_id='{self.result_id}', job_id='{self.job_id}', count={self.total_shrimp_count})>"


class JobLog(Base):
    """
    SQLAlchemy model for job operation logs.
    
    Stores detailed logging information for job operations.
    """
    
    __tablename__ = "job_logs"
    
    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(50), nullable=False, index=True)
    
    # Log information
    log_level = Column(String(10), nullable=False)  # DEBUG, INFO, WARNING, ERROR
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Additional context
    operation = Column(String(50), nullable=True)  # e.g., "upload", "processing", "result_storage"
    details = Column(JSON, nullable=True)  # Additional structured data
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert model instance to dictionary."""
        return {
            'id': self.id,
            'job_id': self.job_id,
            'log_level': self.log_level,
            'message': self.message,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'operation': self.operation,
            'details': self.details
        }
    
    def __repr__(self):
        return f"<JobLog(id={self.id}, job_id='{self.job_id}', level='{self.log_level}')>"


# CRUD Helper Functions

def create_job(
    session,
    job_id: str,
    video_path: str,
    original_filename: Optional[str] = None,
    file_size_mb: Optional[float] = None,
    confidence_threshold: float = 0.5,
    enable_tracking: bool = True,
    enable_temporal_averaging: bool = True,
    metadata_json: Optional[Dict[str, Any]] = None
) -> CountingJob:
    """
    Create a new counting job.
    
    Args:
        session: Database session
        job_id: Unique job identifier
        video_path: Path to the video file
        original_filename: Original filename (optional)
        file_size_mb: File size in megabytes (optional)
        confidence_threshold: Detection confidence threshold
        enable_tracking: Whether to enable tracking
        enable_temporal_averaging: Whether to enable temporal averaging
        metadata_json: Additional metadata (optional)
    
    Returns:
        Created CountingJob instance
    """
    try:
        job = CountingJob(
            job_id=job_id,
            video_path=video_path,
            original_filename=original_filename,
            file_size_mb=file_size_mb,
            confidence_threshold=confidence_threshold,
            enable_tracking=enable_tracking,
            enable_temporal_averaging=enable_temporal_averaging,
            metadata_json=metadata_json
        )
        
        session.add(job)
        session.commit()
        session.refresh(job)
        
        logger.info(f"Job created: {job_id} for video {video_path}")
        return job
        
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to create job {job_id}: {e}")
        raise


def update_job_status(
    session,
    job_id: str,
    status: str,
    celery_task_id: Optional[str] = None,
    error_message: Optional[str] = None,
    metadata_update: Optional[Dict[str, Any]] = None
) -> Optional[CountingJob]:
    """
    Update job status and related fields.
    
    Args:
        session: Database session
        job_id: Job identifier
        status: New status
        celery_task_id: Celery task ID (optional)
        error_message: Error message (optional)
        metadata_update: Additional metadata to update (optional)
    
    Returns:
        Updated CountingJob instance or None if not found
    """
    try:
        job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
        
        if not job:
            logger.warning(f"Job not found for status update: {job_id}")
            return None
        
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
        
        # Update other fields
        if celery_task_id:
            job.celery_task_id = celery_task_id
        if error_message:
            job.error_message = error_message
        
        # Update metadata
        if metadata_update:
            if job.metadata_json is None:
                job.metadata_json = {}
            job.metadata_json.update(metadata_update)
        
        session.commit()
        session.refresh(job)
        
        logger.info(f"Job status updated: {job_id} -> {status}")
        return job
        
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to update job status for {job_id}: {e}")
        return None


def store_count_result(
    session,
    job_id: str,
    shrimp_count: int,
    frames_processed: int,
    processing_time: float,
    frame_analysis: Optional[Dict[str, Any]] = None,
    tracking_data: Optional[Dict[str, Any]] = None,
    confidence_scores: Optional[Dict[str, Any]] = None,
    total_frames: Optional[int] = None,
    skipped_frames: Optional[int] = None,
    processing_duration: Optional[float] = None,
    detection_accuracy: Optional[float] = None,
    tracking_accuracy: Optional[float] = None,
    temporal_consistency: Optional[float] = None
) -> bool:
    """
    Store comprehensive counting results for a job.
    
    Args:
        session: Database session
        job_id: Job identifier
        shrimp_count: Total shrimp count
        frames_processed: Number of frames processed
        processing_time: Total processing time in seconds
        frame_analysis: Frame-by-frame analysis data
        tracking_data: Tracking information
        confidence_scores: Confidence score distribution
        total_frames: Total frames in video
        skipped_frames: Number of skipped frames
        processing_duration: Processing duration
        detection_accuracy: Detection accuracy score
        tracking_accuracy: Tracking accuracy score
        temporal_consistency: Temporal consistency score
    
    Returns:
        True if successful, False otherwise
    """
    try:
        # Update main job record
        job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
        
        if not job:
            logger.warning(f"Job not found for result storage: {job_id}")
            return False
        
        # Update job with basic results
        job.shrimp_count = shrimp_count
        job.frames_processed = frames_processed
        job.processing_time = processing_time
        job.status = "completed"
        job.completed_time = datetime.utcnow()
        job.updated_at = datetime.utcnow()
        
        # Create detailed result record
        result = JobResult(
            result_id=f"result_{job_id}",
            job_id=job_id,
            total_shrimp_count=shrimp_count,
            frame_analysis=frame_analysis,
            tracking_data=tracking_data,
            confidence_scores=confidence_scores,
            total_frames=total_frames or frames_processed,
            processed_frames=frames_processed,
            skipped_frames=skipped_frames or 0,
            processing_duration=processing_duration or processing_time,
            detection_accuracy=detection_accuracy,
            tracking_accuracy=tracking_accuracy,
            temporal_consistency=temporal_consistency
        )
        
        session.add(result)
        session.commit()
        
        logger.info(f"Job results stored: {job_id} - {shrimp_count} shrimp in {processing_time:.2f}s")
        return True
        
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to store count result for {job_id}: {e}")
        return False


def get_job_by_id(session, job_id: str) -> Optional[CountingJob]:
    """
    Get a job by its ID.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        CountingJob instance or None if not found
    """
    try:
        job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
        
        if job:
            logger.debug(f"Job retrieved: {job_id}")
        else:
            logger.warning(f"Job not found: {job_id}")
        
        return job
        
    except Exception as e:
        logger.error(f"Failed to get job {job_id}: {e}")
        return None


def get_job_with_results(session, job_id: str) -> Optional[Dict[str, Any]]:
    """
    Get a job with its detailed results.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        Combined job and result data or None if not found
    """
    try:
        # Get job
        job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
        
        if not job:
            logger.warning(f"Job not found for results: {job_id}")
            return None
        
        # Get detailed results
        result = session.query(JobResult).filter(JobResult.job_id == job_id).first()
        
        # Combine job and result data
        job_data = job.to_dict()
        if result:
            job_data.update(result.to_dict())
        
        logger.debug(f"Job with results retrieved: {job_id}")
        return job_data
        
    except Exception as e:
        logger.error(f"Failed to get job with results for {job_id}: {e}")
        return None


def list_jobs(session, status: Optional[str] = None, limit: int = 20) -> list:
    """
    List jobs with optional status filter.
    
    Args:
        session: Database session
        status: Filter by status (optional)
        limit: Maximum number of jobs to return
    
    Returns:
        List of job dictionaries
    """
    try:
        query = session.query(CountingJob)
        
        if status:
            query = query.filter(CountingJob.status == status)
        
        jobs = query.order_by(CountingJob.created_at.desc()).limit(limit).all()
        job_list = [job.to_dict() for job in jobs]
        
        logger.info(f"Listed {len(job_list)} jobs (status: {status})")
        return job_list
        
    except Exception as e:
        logger.error(f"Failed to list jobs: {e}")
        return []


def delete_job(session, job_id: str) -> bool:
    """
    Delete a job and its associated data.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        True if deleted, False if not found
    """
    try:
        # Delete related records first
        session.query(JobResult).filter(JobResult.job_id == job_id).delete()
        session.query(JobLog).filter(JobLog.job_id == job_id).delete()
        
        # Delete job
        job = session.query(CountingJob).filter(CountingJob.job_id == job_id).first()
        
        if job:
            session.delete(job)
            session.commit()
            logger.info(f"Job deleted: {job_id}")
            return True
        else:
            logger.warning(f"Job not found for deletion: {job_id}")
            return False
            
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to delete job {job_id}: {e}")
        return False


def log_job_operation(
    session,
    job_id: str,
    log_level: str,
    message: str,
    operation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Log a job operation.
    
    Args:
        session: Database session
        job_id: Job identifier
        log_level: Log level (DEBUG, INFO, WARNING, ERROR)
        message: Log message
        operation: Operation type (optional)
        details: Additional structured data (optional)
    
    Returns:
        True if logged successfully, False otherwise
    """
    try:
        log_entry = JobLog(
            job_id=job_id,
            log_level=log_level,
            message=message,
            operation=operation,
            details=details
        )
        
        session.add(log_entry)
        session.commit()
        
        logger.debug(f"Job log entry created: {job_id} - {log_level}")
        return True
        
    except Exception as e:
        session.rollback()
        logger.error(f"Failed to log job operation for {job_id}: {e}")
        return False


def init_database(engine):
    """
    Initialize database tables.
    
    Args:
        engine: SQLAlchemy engine
    """
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize database tables: {e}")
        raise