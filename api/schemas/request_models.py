"""
Request models for the Shrimp Larvae Counting API.

This module defines Pydantic models for API request validation and serialization.
"""

from typing import Optional, List, Dict, Any
from pydantic import BaseModel, Field, validator
from enum import Enum


class CountingMode(str, Enum):
    """Counting mode enumeration."""
    DETECTION = "detection"
    TRACKING = "tracking"
    HYBRID = "hybrid"


class InputType(str, Enum):
    """Input type enumeration."""
    SINGLE_IMAGE = "single_image"
    VIDEO = "video"
    BATCH = "batch"


class ShrimpCountingRequest(BaseModel):
    """
    Request model for shrimp counting.
    
    Attributes:
        input_type: Type of input (single_image, video, batch)
        input_data: Input data (image URL, video URL, or file list)
        counting_mode: Counting mode (detection, tracking, hybrid)
        confidence_threshold: Minimum confidence for detection
        metadata: Additional metadata
        user_id: User identifier
    """
    input_type: InputType = Field(..., description="Type of input data")
    input_data: str = Field(..., description="Input data (image/video URL or file path)")
    counting_mode: CountingMode = Field(
        default=CountingMode.DETECTION,
        description="Counting mode: detection, tracking, or hybrid"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for detection"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata for the request"
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User identifier for tracking"
    )
    
    @validator('confidence_threshold')
    def validate_confidence_threshold(cls, v):
        """Validate confidence threshold is between 0 and 1."""
        if not 0.0 <= v <= 1.0:
            raise ValueError('Confidence threshold must be between 0.0 and 1.0')
        return v


class BatchCountingRequest(BaseModel):
    """
    Request model for batch shrimp counting.
    
    Attributes:
        input_files: List of file paths or URLs
        batch_size: Number of files to process in parallel
        counting_mode: Counting mode for batch processing
        confidence_threshold: Minimum confidence for detection
        enable_parallel_processing: Enable parallel processing
        metadata: Additional metadata
        user_id: User identifier
    """
    input_files: List[str] = Field(..., min_items=1, description="List of input file paths or URLs")
    batch_size: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Number of files to process in parallel"
    )
    counting_mode: CountingMode = Field(
        default=CountingMode.DETECTION,
        description="Counting mode for batch processing"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for detection"
    )
    enable_parallel_processing: bool = Field(
        default=False,
        description="Enable parallel processing for batch"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata for the batch request"
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User identifier for tracking"
    )


class VideoProcessingRequest(BaseModel):
    """
    Request model for video processing.
    
    Attributes:
        video_url: URL or path to video file
        video_format: Video format (mp4, avi, etc.)
        frame_rate: Target frame rate for processing
        start_time: Start time in seconds
        end_time: End time in seconds
        skip_frames: Number of frames to skip between processing
        counting_mode: Counting mode for video processing
        confidence_threshold: Minimum confidence for detection
        enable_tracking: Enable object tracking
        tracking_algorithm: Tracking algorithm to use
        enable_temporal_averaging: Enable temporal averaging
        temporal_window_size: Window size for temporal averaging
        metadata: Additional metadata
        user_id: User identifier
    """
    video_url: str = Field(..., description="URL or path to video file")
    video_format: str = Field(default="mp4", description="Video format")
    frame_rate: int = Field(
        default=30,
        ge=1,
        le=60,
        description="Target frame rate for processing"
    )
    start_time: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Start time in seconds"
    )
    end_time: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="End time in seconds"
    )
    skip_frames: int = Field(
        default=0,
        ge=0,
        description="Number of frames to skip between processing"
    )
    counting_mode: CountingMode = Field(
        default=CountingMode.HYBRID,
        description="Counting mode for video processing"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum confidence threshold for detection"
    )
    enable_tracking: bool = Field(
        default=True,
        description="Enable object tracking across frames"
    )
    tracking_algorithm: str = Field(
        default="bytetrack",
        description="Tracking algorithm to use"
    )
    enable_temporal_averaging: bool = Field(
        default=True,
        description="Enable temporal averaging for stable counts"
    )
    temporal_window_size: int = Field(
        default=10,
        ge=1,
        le=100,
        description="Window size for temporal averaging"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata for video processing"
    )
    user_id: Optional[str] = Field(
        default=None,
        description="User identifier for tracking"
    )


class JobStatusRequest(BaseModel):
    """
    Request model for job status check.
    
    Attributes:
        job_id: Job identifier
    """
    job_id: str = Field(..., description="Job identifier")


class JobListRequest(BaseModel):
    """
    Request model for job list.
    
    Attributes:
        status: Filter by job status
        limit: Maximum number of jobs to return
        offset: Number of jobs to skip
    """
    status: Optional[str] = Field(
        default=None,
        description="Filter by job status"
    )
    limit: int = Field(
        default=100,
        ge=1,
        le=1000,
        description="Maximum number of jobs to return"
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="Number of jobs to skip"
    )


class CancelJobRequest(BaseModel):
    """
    Request model for job cancellation.
    
    Attributes:
        job_id: Job identifier
    """
    job_id: str = Field(..., description="Job identifier")


class SystemConfigRequest(BaseModel):
    """
    Request model for system configuration.
    
    Attributes:
        model_path: Path to detection model
        confidence_threshold: Default confidence threshold
        max_processing_time: Maximum processing time in seconds
        enable_logging: Enable detailed logging
        log_level: Logging level
    """
    model_path: Optional[str] = Field(
        default=None,
        description="Path to detection model"
    )
    confidence_threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Default confidence threshold"
    )
    max_processing_time: Optional[float] = Field(
        default=None,
        gt=0.0,
        description="Maximum processing time in seconds"
    )
    enable_logging: Optional[bool] = Field(
        default=None,
        description="Enable detailed logging"
    )
    log_level: Optional[str] = Field(
        default=None,
        description="Logging level (debug, info, warning, error)"
    )