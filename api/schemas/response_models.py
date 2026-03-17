"""
Response models for the Shrimp Larvae Counting API.

This module defines Pydantic models for API response validation and serialization.
"""

from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field
from enum import Enum


class JobStatus(str, Enum):
    """Job status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DetectionResult(BaseModel):
    """
    Detection result model.
    
    Attributes:
        id: Detection identifier
        confidence: Detection confidence score
        bounding_box: Bounding box coordinates [x1, y1, x2, y2]
        class_id: Class identifier
        class_name: Class name
    """
    id: str = Field(..., description="Detection identifier")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score")
    bounding_box: List[float] = Field(..., min_items=4, max_items=4, description="Bounding box coordinates [x1, y1, x2, y2]")
    class_id: int = Field(..., ge=0, description="Class identifier")
    class_name: str = Field(..., description="Class name")


class FrameResult(BaseModel):
    """
    Frame result model.
    
    Attributes:
        frame_id: Frame identifier
        timestamp: Frame timestamp in seconds
        count: Number of shrimp detected in frame
        detections: List of detection results
        processing_time: Time taken to process frame
    """
    frame_id: int = Field(..., ge=0, description="Frame identifier")
    timestamp: float = Field(..., ge=0.0, description="Frame timestamp in seconds")
    count: int = Field(..., ge=0, description="Number of shrimp detected in frame")
    detections: List[DetectionResult] = Field(default_factory=list, description="List of detection results")
    processing_time: float = Field(..., ge=0.0, description="Time taken to process frame")


class TrackingResult(BaseModel):
    """
    Tracking result model.
    
    Attributes:
        total_tracks: Total number of tracks
        active_tracks: Number of active tracks
        avg_track_length: Average track length
        tracking_accuracy: Tracking accuracy score
    """
    total_tracks: int = Field(..., ge=0, description="Total number of tracks")
    active_tracks: int = Field(..., ge=0, description="Number of active tracks")
    avg_track_length: float = Field(..., ge=0.0, description="Average track length")
    tracking_accuracy: float = Field(..., ge=0.0, le=1.0, description="Tracking accuracy score")


class TemporalAveragingResult(BaseModel):
    """
    Temporal averaging result model.
    
    Attributes:
        window_size: Averaging window size
        method: Averaging method used
        stabilized_count: Stabilized count after averaging
        confidence_interval: Confidence interval for the count
    """
    window_size: int = Field(..., ge=1, description="Averaging window size")
    method: str = Field(..., description="Averaging method used")
    stabilized_count: int = Field(..., ge=0, description="Stabilized count after averaging")
    confidence_interval: List[float] = Field(..., min_items=2, max_items=2, description="Confidence interval for the count")


class ShrimpCountingResponse(BaseModel):
    """
    Shrimp counting response model.
    
    Attributes:
        job_id: Job identifier
        status: Job status
        shrimp_count: Estimated shrimp count
        confidence_score: Overall confidence score
        processing_time: Total processing time in seconds
        model_version: Model version used
        frame_results: List of frame-by-frame results
        tracking_results: Tracking results
        temporal_averaging_results: Temporal averaging results
        metadata: Additional metadata
        created_at: Job creation timestamp
        completed_at: Job completion timestamp
    """
    job_id: str = Field(..., description="Job identifier")
    status: JobStatus = Field(..., description="Job status")
    shrimp_count: int = Field(..., ge=0, description="Estimated shrimp count")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Overall confidence score")
    processing_time: float = Field(..., ge=0.0, description="Total processing time in seconds")
    model_version: str = Field(..., description="Model version used")
    frame_results: Optional[List[FrameResult]] = Field(default=None, description="List of frame-by-frame results")
    tracking_results: Optional[TrackingResult] = Field(default=None, description="Tracking results")
    temporal_averaging_results: Optional[TemporalAveragingResult] = Field(default=None, description="Temporal averaging results")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    created_at: datetime = Field(..., description="Job creation timestamp")
    completed_at: Optional[datetime] = Field(default=None, description="Job completion timestamp")


class JobInfo(BaseModel):
    """
    Job information model.
    
    Attributes:
        job_id: Job identifier
        status: Job status
        input_type: Type of input processed
        input_data: Input data processed
        counting_mode: Counting mode used
        confidence_threshold: Confidence threshold used
        metadata: Additional metadata
        created_at: Job creation timestamp
        updated_at: Job last update timestamp
        user_id: User identifier
    """
    job_id: str = Field(..., description="Job identifier")
    status: JobStatus = Field(..., description="Job status")
    input_type: str = Field(..., description="Type of input processed")
    input_data: str = Field(..., description="Input data processed")
    counting_mode: str = Field(..., description="Counting mode used")
    confidence_threshold: float = Field(..., ge=0.0, le=1.0, description="Confidence threshold used")
    metadata: Optional[Dict[str, Any]] = Field(default=None, description="Additional metadata")
    created_at: datetime = Field(..., description="Job creation timestamp")
    updated_at: datetime = Field(..., description="Job last update timestamp")
    user_id: Optional[str] = Field(default=None, description="User identifier")


class JobListResponse(BaseModel):
    """
    Job list response model.
    
    Attributes:
        jobs: List of job information
        total: Total number of jobs
        limit: Number of jobs returned
        offset: Number of jobs skipped
        has_more: Whether there are more jobs available
    """
    jobs: List[JobInfo] = Field(..., description="List of job information")
    total: int = Field(..., ge=0, description="Total number of jobs")
    limit: int = Field(..., ge=1, description="Number of jobs returned")
    offset: int = Field(..., ge=0, description="Number of jobs skipped")
    has_more: bool = Field(..., description="Whether there are more jobs available")


class HealthResponse(BaseModel):
    """
    Health check response model.
    
    Attributes:
        status: Health status
        service: Service name
        version: Service version
        environment: Environment name
        timestamp: Health check timestamp
        uptime: Service uptime status
        api_version: API version
        dependencies: Dependencies status
    """
    status: str = Field(..., description="Health status")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="Service version")
    environment: str = Field(..., description="Environment name")
    timestamp: str = Field(..., description="Health check timestamp")
    uptime: str = Field(..., description="Service uptime status")
    api_version: str = Field(..., description="API version")
    dependencies: Dict[str, str] = Field(..., description="Dependencies status")


class ErrorResponse(BaseModel):
    """
    Error response model.
    
    Attributes:
        error: Error message
        error_code: Error code
        details: Additional error details
        timestamp: Error timestamp
    """
    error: str = Field(..., description="Error message")
    error_code: Optional[str] = Field(default=None, description="Error code")
    details: Optional[Dict[str, Any]] = Field(default=None, description="Additional error details")
    timestamp: str = Field(..., description="Error timestamp")


class SystemStatusResponse(BaseModel):
    """
    System status response model.
    
    Attributes:
        status: System status
        version: System version
        environment: Environment name
        api_version: API version
        model_loaded: Whether model is loaded
        model_version: Model version
        memory_usage: Memory usage information
        disk_usage: Disk usage information
        active_jobs: Number of active jobs
        queued_jobs: Number of queued jobs
        last_update: Last system update timestamp
    """
    status: str = Field(..., description="System status")
    version: str = Field(..., description="System version")
    environment: str = Field(..., description="Environment name")
    api_version: str = Field(..., description="API version")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    model_version: Optional[str] = Field(default=None, description="Model version")
    memory_usage: Optional[Dict[str, Any]] = Field(default=None, description="Memory usage information")
    disk_usage: Optional[Dict[str, Any]] = Field(default=None, description="Disk usage information")
    active_jobs: int = Field(default=0, ge=0, description="Number of active jobs")
    queued_jobs: int = Field(default=0, ge=0, description="Number of queued jobs")
    last_update: datetime = Field(..., description="Last system update timestamp")


class ConfigurationResponse(BaseModel):
    """
    Configuration response model.
    
    Attributes:
        model_path: Path to detection model
        confidence_threshold: Default confidence threshold
        max_processing_time: Maximum processing time in seconds
        enable_logging: Whether logging is enabled
        log_level: Current logging level
        cors_origins: Allowed CORS origins
        batch_size: Default batch size
        tracking_enabled: Whether tracking is enabled
        temporal_averaging_enabled: Whether temporal averaging is enabled
        updated_at: Last configuration update timestamp
    """
    model_path: str = Field(..., description="Path to detection model")
    confidence_threshold: float = Field(..., ge=0.0, le=1.0, description="Default confidence threshold")
    max_processing_time: float = Field(..., gt=0.0, description="Maximum processing time in seconds")
    enable_logging: bool = Field(..., description="Whether logging is enabled")
    log_level: str = Field(..., description="Current logging level")
    cors_origins: List[str] = Field(..., description="Allowed CORS origins")
    batch_size: int = Field(..., ge=1, description="Default batch size")
    tracking_enabled: bool = Field(..., description="Whether tracking is enabled")
    temporal_averaging_enabled: bool = Field(..., description="Whether temporal averaging is enabled")
    updated_at: datetime = Field(..., description="Last configuration update timestamp")