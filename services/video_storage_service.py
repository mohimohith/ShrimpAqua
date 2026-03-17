"""
Video Storage Service for the Shrimp Larvae Counting API.

This service handles video file uploads, storage, and management for shrimp counting operations.
"""

import logging
import uuid
import mimetypes
from pathlib import Path
from typing import Optional, Tuple, Dict, Any
from datetime import datetime

from core.logging import get_logger
from core.config import config
from core.constants import SUPPORTED_VIDEO_FORMATS

logger = get_logger(__name__)


class VideoStorageService:
    """
    Service for handling video file storage operations.
    
    Features:
    - Video file validation
    - Unique job ID generation
    - Structured file storage
    - File size and format validation
    - Comprehensive logging
    """
    
    def __init__(self):
        """Initialize the video storage service."""
        self.storage_base_dir = Path(config.storage.upload_dir) / "videos"
        self.storage_base_dir.mkdir(parents=True, exist_ok=True)
        
        # Supported video formats
        self.supported_formats = SUPPORTED_VIDEO_FORMATS
        
        logger.info(f"Video storage service initialized at {self.storage_base_dir}")
    
    def generate_job_id(self) -> str:
        """
        Generate a unique job ID for video processing.
        
        Returns:
            Unique job ID string
        """
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        logger.debug(f"Generated job ID: {job_id}")
        return job_id
    
    def validate_video_file(
        self, 
        filename: str, 
        file_size: int
    ) -> Tuple[bool, Optional[str]]:
        """
        Validate uploaded video file.
        
        Args:
            filename: Name of the uploaded file
            file_size: Size of the file in bytes
            
        Returns:
            Tuple of (is_valid, error_message)
        """
        # Check file extension
        file_extension = Path(filename).suffix.lower()
        if file_extension not in self.supported_formats:
            error_msg = f"Unsupported video format: {file_extension}. Supported: {self.supported_formats}"
            logger.warning(f"Video validation failed: {error_msg}")
            return False, error_msg
        
        # Check file size
        max_size_bytes = config.storage.max_file_size_mb * 1024 * 1024
        if file_size > max_size_bytes:
            error_msg = f"File size {file_size} bytes exceeds maximum {max_size_bytes} bytes"
            logger.warning(f"Video validation failed: {error_msg}")
            return False, error_msg
        
        # Check if filename is valid
        if not filename or not filename.strip():
            error_msg = "Invalid filename provided"
            logger.warning(f"Video validation failed: {error_msg}")
            return False, error_msg
        
        logger.debug(f"Video file validation passed: {filename}")
        return True, None
    
    def save_video(
        self, 
        file_content: bytes, 
        filename: str, 
        job_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Save uploaded video file to storage.
        
        Args:
            file_content: Binary content of the video file
            filename: Original filename
            job_id: Optional job ID (will generate if not provided)
            
        Returns:
            Dictionary with storage information
        """
        # Generate job ID if not provided
        if job_id is None:
            job_id = self.generate_job_id()
        
        # Validate file
        is_valid, error_message = self.validate_video_file(filename, len(file_content))
        if not is_valid:
            raise ValueError(f"Video validation failed: {error_message}")
        
        # Create job-specific directory
        job_dir = self.storage_base_dir / job_id
        job_dir.mkdir(exist_ok=True)
        
        # Determine file extension and create target path
        file_extension = Path(filename).suffix.lower()
        target_filename = f"video{file_extension}"
        target_path = job_dir / target_filename
        
        try:
            # Save the video file
            with open(target_path, 'wb') as f:
                f.write(file_content)
            
            # Get file info
            file_size = len(file_content)
            file_size_mb = round(file_size / (1024 * 1024), 2)
            
            # Log successful upload
            logger.info(
                f"Video uploaded successfully: "
                f"job_id={job_id}, "
                f"original_name={filename}, "
                f"stored_name={target_filename}, "
                f"size={file_size_mb}MB"
            )
            
            return {
                "job_id": job_id,
                "original_filename": filename,
                "stored_filename": target_filename,
                "stored_path": str(target_path),
                "file_size_bytes": file_size,
                "file_size_mb": file_size_mb,
                "upload_time": datetime.utcnow().isoformat(),
                "storage_directory": str(job_dir)
            }
            
        except Exception as e:
            logger.error(f"Failed to save video file for job {job_id}: {e}")
            # Clean up directory if save failed
            if job_dir.exists():
                import shutil
                shutil.rmtree(job_dir, ignore_errors=True)
            raise RuntimeError(f"Failed to save video file: {e}")
    
    def get_video_path(self, job_id: str) -> Optional[Path]:
        """
        Get the path to a stored video file.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Path to video file or None if not found
        """
        job_dir = self.storage_base_dir / job_id
        if not job_dir.exists():
            logger.warning(f"Job directory not found: {job_id}")
            return None
        
        # Look for video file in job directory
        for video_file in job_dir.glob("video.*"):
            if video_file.suffix.lower() in self.supported_formats:
                return video_file
        
        logger.warning(f"No video file found in job directory: {job_id}")
        return None
    
    def delete_video(self, job_id: str) -> bool:
        """
        Delete video file and associated directory.
        
        Args:
            job_id: Job identifier
            
        Returns:
            True if deletion successful, False otherwise
        """
        job_dir = self.storage_base_dir / job_id
        if not job_dir.exists():
            logger.warning(f"Job directory not found for deletion: {job_id}")
            return False
        
        try:
            import shutil
            shutil.rmtree(job_dir)
            logger.info(f"Video directory deleted: {job_id}")
            return True
        except Exception as e:
            logger.error(f"Failed to delete video directory {job_id}: {e}")
            return False
    
    def get_video_info(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get information about a stored video.
        
        Args:
            job_id: Job identifier
            
        Returns:
            Dictionary with video information or None if not found
        """
        video_path = self.get_video_path(job_id)
        if video_path is None:
            return None
        
        try:
            file_size = video_path.stat().st_size
            file_size_mb = round(file_size / (1024 * 1024), 2)
            
            # Try to get MIME type
            mime_type, _ = mimetypes.guess_type(str(video_path))
            
            return {
                "job_id": job_id,
                "file_path": str(video_path),
                "file_size_bytes": file_size,
                "file_size_mb": file_size_mb,
                "file_extension": video_path.suffix.lower(),
                "mime_type": mime_type,
                "created_time": datetime.fromtimestamp(video_path.stat().st_ctime).isoformat(),
                "last_modified": datetime.fromtimestamp(video_path.stat().st_mtime).isoformat()
            }
            
        except Exception as e:
            logger.error(f"Failed to get video info for job {job_id}: {e}")
            return None
    
    def list_videos(self) -> Dict[str, Any]:
        """
        List all stored videos.
        
        Returns:
            Dictionary with video listing information
        """
        videos = []
        total_size = 0
        
        try:
            for job_dir in self.storage_base_dir.iterdir():
                if job_dir.is_dir():
                    video_info = self.get_video_info(job_dir.name)
                    if video_info:
                        videos.append(video_info)
                        total_size += video_info["file_size_bytes"]
            
            total_size_mb = round(total_size / (1024 * 1024), 2)
            
            logger.info(f"Listed {len(videos)} videos, total size: {total_size_mb}MB")
            
            return {
                "videos": videos,
                "total_count": len(videos),
                "total_size_bytes": total_size,
                "total_size_mb": total_size_mb,
                "storage_directory": str(self.storage_base_dir)
            }
            
        except Exception as e:
            logger.error(f"Failed to list videos: {e}")
            return {
                "videos": [],
                "total_count": 0,
                "total_size_bytes": 0,
                "total_size_mb": 0,
                "storage_directory": str(self.storage_base_dir),
                "error": str(e)
            }
    
    def cleanup_old_videos(self, max_age_days: int = 7) -> Dict[str, Any]:
        """
        Clean up old video files based on age.
        
        Args:
            max_age_days: Maximum age in days before deletion
            
        Returns:
            Dictionary with cleanup results
        """
        import shutil
        from datetime import timedelta
        
        deleted_count = 0
        deleted_size = 0
        errors = []
        
        try:
            cutoff_time = datetime.now() - timedelta(days=max_age_days)
            
            for job_dir in self.storage_base_dir.iterdir():
                if job_dir.is_dir():
                    try:
                        # Check if directory is older than cutoff
                        dir_time = datetime.fromtimestamp(job_dir.stat().st_mtime)
                        
                        if dir_time < cutoff_time:
                            # Get size before deletion
                            for video_file in job_dir.glob("video.*"):
                                if video_file.exists():
                                    deleted_size += video_file.stat().st_size
                            
                            # Delete directory
                            shutil.rmtree(job_dir)
                            deleted_count += 1
                            logger.info(f"Cleaned up old video directory: {job_dir.name}")
                            
                    except Exception as e:
                        error_msg = f"Failed to cleanup job {job_dir.name}: {e}"
                        errors.append(error_msg)
                        logger.error(error_msg)
            
            deleted_size_mb = round(deleted_size / (1024 * 1024), 2)
            
            logger.info(
                f"Cleanup completed: {deleted_count} videos deleted, "
                f"{deleted_size_mb}MB freed"
            )
            
            return {
                "deleted_count": deleted_count,
                "deleted_size_bytes": deleted_size,
                "deleted_size_mb": deleted_size_mb,
                "errors": errors,
                "cleanup_age_days": max_age_days
            }
            
        except Exception as e:
            logger.error(f"Cleanup failed: {e}")
            return {
                "deleted_count": 0,
                "deleted_size_bytes": 0,
                "deleted_size_mb": 0,
                "errors": [str(e)],
                "cleanup_age_days": max_age_days
            }


# Global video storage service instance
video_storage_service = VideoStorageService()