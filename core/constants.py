"""
Application constants for the shrimp counting system.

This module defines all the constants used throughout the application,
including file extensions, status codes, error messages, and configuration values.
"""

from enum import Enum
from typing import List


class VideoFormat(str, Enum):
    """Supported video formats."""
    MP4 = "mp4"
    AVI = "avi"
    MOV = "mov"
    MKV = "mkv"
    WEBM = "webm"


class ImageFormat(str, Enum):
    """Supported image formats."""
    JPG = "jpg"
    JPEG = "jpeg"
    PNG = "png"
    BMP = "bmp"
    TIFF = "tiff"


class JobStatus(str, Enum):
    """Job status enumeration."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class DetectionStatus(str, Enum):
    """Detection status enumeration."""
    DETECTED = "detected"
    TRACKED = "tracked"
    LOST = "lost"
    CONFIRMED = "confirmed"


class ShrimpSize(str, Enum):
    """Shrimp size categories."""
    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    UNKNOWN = "unknown"


# File format constants
SUPPORTED_VIDEO_FORMATS: List[str] = [f".{fmt.value}" for fmt in VideoFormat]
SUPPORTED_IMAGE_FORMATS: List[str] = [f".{fmt.value}" for fmt in ImageFormat]

# Processing constants
DEFAULT_CONFIDENCE_THRESHOLD: float = 0.5
DEFAULT_IOU_THRESHOLD: float = 0.5
DEFAULT_FRAME_SKIP: int = 1
DEFAULT_MAX_TRACK_AGE: int = 30
DEFAULT_MIN_TRACK_HITS: int = 3

# Size thresholds (in pixels, approximate)
SHRIMP_SIZE_THRESHOLDS = {
    ShrimpSize.SMALL: 20,
    ShrimpSize.MEDIUM: 40,
    ShrimpSize.LARGE: 60,
}

# Error messages
ERROR_MESSAGES = {
    "INVALID_VIDEO": "Invalid video file format",
    "VIDEO_TOO_LARGE": "Video file size exceeds maximum limit",
    "VIDEO_TOO_LONG": "Video duration exceeds maximum allowed duration",
    "PROCESSING_FAILED": "Video processing failed",
    "MODEL_LOAD_FAILED": "Failed to load detection model",
    "TRACKER_INIT_FAILED": "Failed to initialize object tracker",
    "FRAME_EXTRACTION_FAILED": "Failed to extract video frames",
    "DETECTION_FAILED": "Object detection failed",
    "TRACKING_FAILED": "Object tracking failed",
    "COUNTING_FAILED": "Shrimp counting failed",
    "DATABASE_ERROR": "Database operation failed",
    "STORAGE_ERROR": "File storage operation failed",
    "INVALID_JOB_ID": "Invalid job ID",
    "JOB_NOT_FOUND": "Job not found",
    "JOB_ALREADY_COMPLETED": "Job has already been completed",
    "INVALID_PARAMETERS": "Invalid processing parameters",
    "INSUFFICIENT_FRAMES": "Insufficient video frames for processing",
}

# Success messages
SUCCESS_MESSAGES = {
    "JOB_SUBMITTED": "Counting job submitted successfully",
    "JOB_COMPLETED": "Counting job completed successfully",
    "MODEL_LOADED": "Detection model loaded successfully",
    "TRACKER_INITIALIZED": "Object tracker initialized successfully",
    "FRAMES_EXTRACTED": "Video frames extracted successfully",
    "DETECTION_COMPLETED": "Object detection completed successfully",
    "TRACKING_COMPLETED": "Object tracking completed successfully",
    "COUNTING_COMPLETED": "Shrimp counting completed successfully",
}

# API constants
API_VERSION = "v1"
API_PREFIX = f"/api/{API_VERSION}"
MAX_CONCURRENT_JOBS = 10
JOB_TIMEOUT_SECONDS = 300  # 5 minutes

# Database constants
MAX_RETRIES = 3
RETRY_DELAY_SECONDS = 1

# Storage constants
TEMP_FILE_PREFIX = "shrimp_counting_"
RESULT_FILE_PREFIX = "counting_result_"
FRAME_FILE_PREFIX = "frame_"

# Performance constants
BATCH_SIZE = 32
MAX_FRAME_BUFFER_SIZE = 1000
TRACKER_UPDATE_INTERVAL = 10  # Update tracker every N frames

# Configuration keys
CONFIG_KEYS = {
    "MODEL_PATH": "model_path",
    "CONFIDENCE_THRESHOLD": "confidence_threshold",
    "IOU_THRESHOLD": "iou_threshold",
    "FRAME_SKIP": "frame_skip",
    "MAX_TRACK_AGE": "max_track_age",
    "MIN_TRACK_HITS": "min_track_hits",
    "TARGET_FPS": "target_fps",
    "RESIZE_WIDTH": "resize_width",
    "RESIZE_HEIGHT": "resize_height",
}

# Validation constants
MIN_CONFIDENCE_THRESHOLD = 0.0
MAX_CONFIDENCE_THRESHOLD = 1.0
MIN_IOU_THRESHOLD = 0.0
MAX_IOU_THRESHOLD = 1.0
MIN_FRAME_SKIP = 1
MAX_FRAME_SKIP = 10
MIN_TRACK_AGE = 1
MAX_TRACK_AGE = 100
MIN_TRACK_HITS = 1
MAX_TRACK_HITS = 20
MIN_TARGET_FPS = 1
MAX_TARGET_FPS = 60
MIN_IMAGE_SIZE = 64
MAX_IMAGE_SIZE = 4096

# Default values
DEFAULT_VIDEO_DURATION_LIMIT = 30  # seconds
DEFAULT_FILE_SIZE_LIMIT = 100  # MB
DEFAULT_FRAME_RATE = 30  # fps
DEFAULT_IMAGE_WIDTH = 1280
DEFAULT_IMAGE_HEIGHT = 720

# Color constants for visualization
COLORS = {
    "DETECTION_BOX": (0, 255, 0),  # Green
    "TRACK_BOX": (255, 0, 0),     # Blue
    "TEXT": (255, 255, 255),       # White
    "BACKGROUND": (0, 0, 0),       # Black
}

# Font constants
FONT_FACE = 0  # Simple font
FONT_SCALE = 1.0
FONT_THICKNESS = 2
TEXT_PADDING = 10

# Metrics constants
METRICS_WINDOW_SIZE = 100  # Number of frames to consider for metrics
MIN_CONFIDENCE_FOR_COUNTING = 0.3
MAX_OVERLAP_THRESHOLD = 0.5