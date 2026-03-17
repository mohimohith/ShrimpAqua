"""
API schemas and validation for the shrimp counting system.

This module defines Pydantic schemas for request/response validation
and data serialization.
"""

from datetime import datetime
from typing import List, Optional, Dict, Any, Union
from pydantic import BaseModel, Field, validator
from enum import Enum

# Import the new models from the separate files
from .schemas.request_models import (
    CountingMethod,
    ImageFormat,
    VideoFormat,
    CountingMode,
    PreprocessingMode,
    CountingRequest,
    BatchCountingRequest,
    VideoProcessingRequest,
    ModelConfigurationRequest,
    SystemConfigurationRequest,
    HealthCheckRequest
)

from .schemas.response_models import (
    Status,
    CountingResult,
    VideoCountingResult,
    BatchCountingResult,
    CountingResponse,
    JobStatus as ResponseJobStatus,
    ErrorResponse as ResponseError,
    HealthResponse,
    MetricsResponse,
    ConfigurationResponse
)


class JobStatus(str, Enum):
    """Job status enum."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DetectionStatus(str, Enum):
    """Detection status enum."""
    DETECTED = "detected"
    TRACKED = "tracked"
    CONFIRMED = "confirmed"
    LOST = "lost"


class VideoConfig(BaseModel):
    """Video processing configuration."""
    frame_skip: int = Field(default=1, ge=1, le=100)
    target_fps: Optional[int] = Field(default=None, ge=1, le=60)
    max_frames: Optional[int] = Field(default=None, ge=1)
    resize_width: Optional[int] = Field(default=None, ge=32, le=4096)
    resize_height: Optional[int] = Field(default=None, ge=32, le=4096)
    
    class Config:
        schema_extra = {
            "example": {
                "frame_skip": 1,
                "target_fps": 30,
                "max_frames": 1000,
                "resize_width": 640,
                "resize_height": 480
            }
        }


class DetectionConfig(BaseModel):
    """Object detection configuration."""
    confidence_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    model_name: str = Field(default="yolov8n")
    
    class Config:
        schema_extra = {
            "example": {
                "confidence_threshold": 0.5,
                "iou_threshold": 0.5,
                "model_name": "yolov8n"
            }
        }


class TrackingConfig(BaseModel):
    """Object tracking configuration."""
    track_buffer: int = Field(default=30, ge=1)
    match_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    enable_tracking: bool = Field(default=True)
    
    class Config:
        schema_extra = {
            "example": {
                "track_buffer": 30,
                "match_threshold": 0.8,
                "enable_tracking": True
            }
        }


class CountingConfig(BaseModel):
    """Shrimp counting configuration."""
    temporal_window_size: int = Field(default=10, ge=1)
    smoothing_factor: float = Field(default=0.8, ge=0.0, le=1.0)
    enable_duplicate_removal: bool = Field(default=True)
    enable_temporal_averaging: bool = Field(default=True)
    
    class Config:
        schema_extra = {
            "example": {
                "temporal_window_size": 10,
                "smoothing_factor": 0.8,
                "enable_duplicate_removal": True,
                "enable_temporal_averaging": True
            }
        }


class ProcessingConfig(BaseModel):
    """Complete processing configuration."""
    video: VideoConfig = Field(default_factory=VideoConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    counting: CountingConfig = Field(default_factory=CountingConfig)
    
    class Config:
        schema_extra = {
            "example": {
                "video": {
                    "frame_skip": 1,
                    "target_fps": 30,
                    "max_frames": 1000
                },
                "detection": {
                    "confidence_threshold": 0.5,
                    "iou_threshold": 0.5
                },
                "tracking": {
                    "track_buffer": 30,
                    "match_threshold": 0.8
                },
                "counting": {
                    "temporal_window_size": 10,
                    "smoothing_factor": 0.8
                }
            }
        }


class DetectionResult(BaseModel):
    """Single detection result."""
    x: float
    y: float
    width: float
    height: float
    confidence: float
    class_id: int
    class_name: str
    track_id: Optional[int] = None
    status: DetectionStatus = DetectionStatus.DETECTED
    
    class Config:
        schema_extra = {
            "example": {
                "x": 100.5,
                "y": 200.0,
                "width": 50.0,
                "height": 30.0,
                "confidence": 0.85,
                "class_id": 0,
                "class_name": "shrimp",
                "track_id": 1,
                "status": "tracked"
            }
        }


class FrameResult(BaseModel):
    """Frame-level processing result."""
    frame_id: int
    timestamp: float
    detections: List[DetectionResult]
    processing_time: float
    frame_shape: tuple
    
    class Config:
        schema_extra = {
            "example": {
                "frame_id": 100,
                "timestamp": 3.33,
                "detections": [
                    {
                        "x": 100.5,
                        "y": 200.0,
                        "width": 50.0,
                        "height": 30.0,
                        "confidence": 0.85,
                        "class_id": 0,
                        "class_name": "shrimp",
                        "track_id": 1
                    }
                ],
                "processing_time": 0.05,
                "frame_shape": [720, 1280, 3]
            }
        }


class JobResult(BaseModel):
    """Complete job processing result."""
    job_id: str
    shrimp_count: int
    confidence: float
    processing_time: float
    frame_count: int
    frame_results: List[FrameResult]
    tracking_results: Optional[List[Dict[str, Any]]] = None
    error_message: Optional[str] = None
    
    class Config:
        schema_extra = {
            "example": {
                "job_id": "abc123-def456",
                "shrimp_count": 42,
                "confidence": 0.95,
                "processing_time": 120.5,
                "frame_count": 1000,
                "frame_results": [
                    {
                        "frame_id": 100,
                        "timestamp": 3.33,
                        "detections": [
                            {
                                "x": 100.5,
                                "y": 200.0,
                                "width": 50.0,
                                "height": 30.0,
                                "confidence": 0.85,
                                "class_id": 0,
                                "class_name": "shrimp",
                                "track_id": 1
                            }
                        ],
                        "processing_time": 0.05,
                        "frame_shape": [720, 1280, 3]
                    }
                ],
                "tracking_results": [
                    {
                        "track_id": 1,
                        "lifetime": 50,
                        "avg_confidence": 0.85
                    }
                ]
            }
        }


class JobInfo(BaseModel):
    """Job information for status queries."""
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
    
    class Config:
        schema_extra = {
            "example": {
                "job_id": "abc123-def456",
                "status": "completed",
                "created_at": "2023-01-01T10:00:00Z",
                "updated_at": "2023-01-01T10:02:00Z",
                "original_filename": "shrimp_video.mp4",
                "video_path": "/uploads/abc123-def456.mp4",
                "shrimp_count": 42,
                "processing_time": 120.5,
                "error_message": None
            }
        }


class JobProgress(BaseModel):
    """Job processing progress."""
    current_step: str
    step_progress: float
    total_progress: float
    message: str
    estimated_completion: Optional[datetime] = None
    
    class Config:
        schema_extra = {
            "example": {
                "current_step": "processing_frames",
                "step_progress": 0.75,
                "total_progress": 0.5,
                "message": "Processing frame 500 of 1000",
                "estimated_completion": "2023-01-01T10:02:30Z"
            }
        }


class UploadResponse(BaseModel):
    """Response for video upload."""
    job_id: str
    status: JobStatus
    message: str
    upload_time: datetime
    file_size: int
    original_filename: str
    
    class Config:
        schema_extra = {
            "example": {
                "job_id": "abc123-def456",
                "status": "pending",
                "message": "Video uploaded successfully",
                "upload_time": "2023-01-01T10:00:00Z",
                "file_size": 15728640,
                "original_filename": "shrimp_video.mp4"
            }
        }


class BatchUploadResponse(BaseModel):
    """Response for batch video upload."""
    total_files: int
    successful_uploads: int
    failed_uploads: int
    results: List[Dict[str, Any]]
    
    class Config:
        schema_extra = {
            "example": {
                "total_files": 3,
                "successful_uploads": 2,
                "failed_uploads": 1,
                "results": [
                    {
                        "job_id": "abc123",
                        "original_filename": "video1.mp4",
                        "status": "uploaded",
                        "file_size": 15728640
                    },
                    {
                        "job_id": "def456",
                        "original_filename": "video2.mp4",
                        "status": "uploaded",
                        "file_size": 20971520
                    },
                    {
                        "original_filename": "video3.avi",
                        "status": "failed",
                        "error": "File type not supported"
                    }
                ]
            }
        }


class SystemStats(BaseModel):
    """System statistics and metrics."""
    jobs: Dict[str, Any]
    storage: Dict[str, Any]
    system: Dict[str, Any]
    
    class Config:
        schema_extra = {
            "example": {
                "jobs": {
                    "total": 100,
                    "pending": 5,
                    "processing": 3,
                    "completed": 85,
                    "failed": 7,
                    "success_rate_percent": 85.0
                },
                "storage": {
                    "upload_directory": "/uploads",
                    "upload_size_bytes": 1048576000,
                    "results_directory": "/results",
                    "results_size_bytes": 524288000,
                    "total_size_bytes": 1572864000
                },
                "system": {
                    "api_version": "1.0.0",
                    "python_version": "3.9.7",
                    "flask_version": "2.0.1"
                }
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    message: str
    details: Optional[Dict[str, Any]] = None
    
    class Config:
        schema_extra = {
            "example": {
                "error": "Bad Request",
                "message": "Invalid file type",
                "details": {
                    "allowed_types": ["mp4", "avi", "mov"],
                    "received_type": "txt"
                }
            }
        }


# Validation functions
@validator('confidence_threshold')
def validate_confidence_threshold(cls, v):
    """Validate confidence threshold is between 0 and 1."""
    if not 0.0 <= v <= 1.0:
        raise ValueError('Confidence threshold must be between 0 and 1')
    return v


@validator('iou_threshold')
def validate_iou_threshold(cls, v):
    """Validate IoU threshold is between 0 and 1."""
    if not 0.0 <= v <= 1.0:
        raise ValueError('IoU threshold must be between 0 and 1')
    return v


@validator('frame_skip')
def validate_frame_skip(cls, v):
    """Validate frame skip is positive."""
    if v < 1:
        raise ValueError('Frame skip must be at least 1')
    return v


@validator('target_fps')
def validate_target_fps(cls, v):
    """Validate target FPS is reasonable."""
    if v is not None and (v < 1 or v > 60):
        raise ValueError('Target FPS must be between 1 and 60')
    return v