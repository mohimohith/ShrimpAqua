"""
Configuration management for the shrimp counting system.

This module provides centralized configuration management using Pydantic settings,
supporting environment variables, validation, and different configuration profiles.
"""

from typing import List, Optional
from pathlib import Path
from pydantic import BaseModel, Field, validator
from pydantic_settings import BaseSettings


class DatabaseConfig(BaseModel):
    """Database configuration settings for PostgreSQL."""
    
    # PostgreSQL connection settings
    host: str = Field(
        default="localhost",
        description="Database host"
    )
    port: int = Field(
        default=5432,
        description="Database port"
    )
    username: str = Field(
        default="shrimp_user",
        description="Database username"
    )
    password: str = Field(
        default="shrimp_password",
        description="Database password"
    )
    db_name: str = Field(
        default="shrimp_counting",
        description="Database name"
    )
    
    # Connection pooling settings
    pool_size: int = Field(
        default=10,
        description="Connection pool size"
    )
    max_overflow: int = Field(
        default=20,
        description="Maximum overflow connections"
    )
    pool_timeout: int = Field(
        default=30,
        description="Pool connection timeout in seconds"
    )
    pool_recycle: int = Field(
        default=3600,
        description="Pool recycle time in seconds"
    )
    connect_timeout: int = Field(
        default=10,
        description="Connection timeout in seconds"
    )
    
    # Logging settings
    echo: bool = Field(
        default=False,
        description="Enable SQL query logging"
    )
    echo_pool: bool = Field(
        default=False,
        description="Enable pool logging"
    )
    
    # Legacy SQLite URL for backward compatibility
    url: str = Field(
        default="sqlite:///./shrimp_counting.db",
        description="Database connection URL (legacy)"
    )


class ModelConfig(BaseModel):
    """ML model configuration settings."""
    
    yolov8_model_path: str = Field(
        default="yolov8n.pt",
        description="Path to YOLOv8 model weights"
    )
    confidence_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Detection confidence threshold"
    )
    iou_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="IoU threshold for NMS"
    )
    tracker_max_age: int = Field(
        default=30,
        description="Maximum frames to keep lost tracks"
    )
    tracker_min_hits: int = Field(
        default=3,
        description="Minimum hits to confirm track"
    )


class VideoConfig(BaseModel):
    """Video processing configuration settings."""
    
    frame_skip: int = Field(
        default=1,
        description="Process every Nth frame"
    )
    target_fps: int = Field(
        default=30,
        description="Target frames per second"
    )
    max_duration_seconds: int = Field(
        default=10,
        description="Maximum video duration in seconds"
    )
    resize_width: int = Field(
        default=1280,
        description="Target frame width"
    )
    resize_height: int = Field(
        default=720,
        description="Target frame height"
    )


class StorageConfig(BaseModel):
    """Storage configuration settings."""
    
    upload_dir: Path = Field(
        default=Path("./uploads"),
        description="Directory for uploaded videos"
    )
    results_dir: Path = Field(
        default=Path("./results"),
        description="Directory for results storage"
    )
    temp_dir: Path = Field(
        default=Path("./temp"),
        description="Directory for temporary files"
    )
    max_file_size_mb: int = Field(
        default=100,
        description="Maximum upload file size in MB"
    )


class CeleryConfig(BaseModel):
    """Celery configuration settings."""
    
    broker_url: str = Field(
        default="redis://localhost:6379/0",
        description="Celery broker URL"
    )
    result_backend: str = Field(
        default="redis://localhost:6379/1",
        description="Celery result backend URL"
    )
    task_serializer: str = Field(
        default="json",
        description="Task serialization format"
    )
    result_serializer: str = Field(
        default="json",
        description="Result serialization format"
    )
    accept_content: List[str] = Field(
        default=["json"],
        description="Accepted content types"
    )
    timezone: str = Field(
        default="UTC",
        description="Celery timezone"
    )
    enable_utc: bool = Field(
        default=True,
        description="Enable UTC timezone"
    )


class APIConfig(BaseModel):
    """API configuration settings."""
    
    host: str = Field(
        default="0.0.0.0",
        description="API server host"
    )
    port: int = Field(
        default=8000,
        description="API server port"
    )
    debug: bool = Field(
        default=False,
        description="Enable debug mode"
    )
    log_level: str = Field(
        default="info",
        description="Logging level"
    )
    cors_origins: List[str] = Field(
        default=["*"],
        description="Allowed CORS origins"
    )
    max_concurrent_requests: int = Field(
        default=10,
        description="Maximum concurrent API requests"
    )


class ShrimpCountingConfig(BaseSettings):
    """Main application configuration."""
    
    # Application settings
    app_name: str = Field(default="Shrimp Counting System", description="Application name")
    version: str = Field(default="1.0.0", description="Application version")
    environment: str = Field(default="development", description="Environment (development/production)")
    
    # Component configurations
    database: DatabaseConfig = DatabaseConfig()
    model: ModelConfig = ModelConfig()
    video: VideoConfig = VideoConfig()
    storage: StorageConfig = StorageConfig()
    celery: CeleryConfig = CeleryConfig()
    api: APIConfig = APIConfig()
    
    # Validation
    @validator('environment')
    def validate_environment(cls, v):
        """Validate environment value."""
        valid_environments = ['development', 'staging', 'production']
        if v not in valid_environments:
            raise ValueError(f"Environment must be one of: {valid_environments}")
        return v
    
    class Config:
        """Pydantic configuration."""
        env_file = ".env"
        env_prefix = "SHRIMP_"
        env_nested_delimiter = "__"
        case_sensitive = False


# Global configuration instance
config = ShrimpCountingConfig()

# Create required directories
def setup_directories():
    """Create required directories if they don't exist."""
    for directory in [config.storage.upload_dir, config.storage.results_dir, config.storage.temp_dir]:
        directory.mkdir(parents=True, exist_ok=True)

# Initialize directories on import
setup_directories()