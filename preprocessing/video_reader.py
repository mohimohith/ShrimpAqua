"""
Video reading utilities for the shrimp counting system.

This module provides functionality to read and process video files with
efficient frame extraction and format handling.
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union, List, Dict, Any
from dataclasses import dataclass
import time

from core.logging import get_logger
from core.config import config
from core.constants import SUPPORTED_VIDEO_FORMATS

logger = get_logger(__name__)


@dataclass
class VideoInfo:
    """Information about a video file."""
    path: str
    duration: float
    frame_count: int
    fps: float
    width: int
    height: int
    codec: str
    format: str
    size_mb: float
    is_valid: bool = True


class VideoReader:
    """Efficient video reader for shrimp counting system."""
    
    def __init__(self, video_path: Union[str, Path]):
        """
        Initialize video reader.
        
        Args:
            video_path: Path to video file
        """
        self.video_path = Path(video_path)
        self.cap = None
        self._video_info = None
        
        # Validate video file
        self._validate_video_file()
        
        logger.info(f"Initialized video reader for {self.video_path}")
    
    def _validate_video_file(self) -> None:
        """Validate that the video file exists and is supported."""
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        
        if self.video_path.suffix.lower() not in SUPPORTED_VIDEO_FORMATS:
            raise ValueError(f"Unsupported video format: {self.video_path.suffix}")
    
    def open(self) -> None:
        """Open video file for reading."""
        if self.cap is not None:
            self.close()
        
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {self.video_path}")
        
        logger.info(f"Opened video file: {self.video_path}")
    
    def close(self) -> None:
        """Close video file."""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
            logger.info(f"Closed video file: {self.video_path}")
    
    def get_video_info(self) -> VideoInfo:
        """Get video information."""
        if self._video_info is None:
            self._video_info = self._extract_video_info()
        
        return self._video_info
    
    def _extract_video_info(self) -> VideoInfo:
        """Extract video information."""
        if self.cap is None:
            self.open()
        
        # Get video properties
        frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        codec = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        codec_str = self._fourcc_to_str(codec)
        
        # Calculate duration
        duration = frame_count / fps if fps > 0 else 0
        
        # Get file size
        size_mb = self.video_path.stat().st_size / (1024 * 1024)
        
        return VideoInfo(
            path=str(self.video_path),
            duration=duration,
            frame_count=frame_count,
            fps=fps,
            width=width,
            height=height,
            codec=codec_str,
            format=self.video_path.suffix.lower(),
            size_mb=size_mb
        )
    
    def _fourcc_to_str(self, fourcc: int) -> str:
        """Convert FourCC code to string."""
        return "".join([chr((fourcc >> 8 * i) & 0xFF) for i in range(4)])
    
    def read_frame(self, frame_number: Optional[int] = None) -> Optional[np.ndarray]:
        """
        Read a specific frame from the video.
        
        Args:
            frame_number: Frame number to read (0-based). If None, reads next frame.
            
        Returns:
            Frame as numpy array, or None if end of video
        """
        if self.cap is None:
            self.open()
        
        # Set frame position if specified
        if frame_number is not None:
            if frame_number < 0 or frame_number >= self.get_video_info().frame_count:
                logger.warning(f"Frame number {frame_number} out of range")
                return None
            
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        
        # Read frame
        ret, frame = self.cap.read()
        
        if not ret:
            return None
        
        return frame
    
    def read_frames_batch(
        self,
        start_frame: int,
        batch_size: int
    ) -> List[np.ndarray]:
        """
        Read a batch of frames starting from a specific frame.
        
        Args:
            start_frame: Starting frame number
            batch_size: Number of frames to read
            
        Returns:
            List of frames
        """
        frames = []
        
        for i in range(batch_size):
            frame_num = start_frame + i
            frame = self.read_frame(frame_num)
            
            if frame is None:
                break
            
            frames.append(frame)
        
        return frames
    
    def read_all_frames(self) -> Iterator[np.ndarray]:
        """Read all frames from the video."""
        if self.cap is None:
            self.open()
        
        while True:
            frame = self.read_frame()
            if frame is None:
                break
            yield frame
    
    def seek_frame(self, frame_number: int) -> bool:
        """
        Seek to a specific frame.
        
        Args:
            frame_number: Frame number to seek to
            
        Returns:
            True if successful, False otherwise
        """
        if self.cap is None:
            self.open()
        
        if frame_number < 0 or frame_number >= self.get_video_info().frame_count:
            return False
        
        return self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    def get_frame_timestamp(self, frame_number: int) -> float:
        """
        Get timestamp for a specific frame.
        
        Args:
            frame_number: Frame number
            
        Returns:
            Timestamp in seconds
        """
        video_info = self.get_video_info()
        return frame_number / video_info.fps if video_info.fps > 0 else 0
    
    def extract_frames_at_intervals(
        self,
        interval_seconds: float
    ) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Extract frames at regular time intervals.
        
        Args:
            interval_seconds: Time interval in seconds
            
        Returns:
            Iterator of (frame_number, frame) tuples
        """
        video_info = self.get_video_info()
        
        if interval_seconds <= 0:
            raise ValueError("Interval must be positive")
        
        current_time = 0.0
        frame_rate = video_info.fps
        
        while current_time < video_info.duration:
            frame_number = int(current_time * frame_rate)
            
            frame = self.read_frame(frame_number)
            if frame is None:
                break
            
            yield frame_number, frame
            current_time += interval_seconds
    
    def extract_keyframes(self) -> Iterator[Tuple[int, np.ndarray]]:
        """
        Extract keyframes (frames with significant changes).
        
        Returns:
            Iterator of (frame_number, frame) tuples
        """
        if self.cap is None:
            self.open()
        
        prev_frame = None
        frame_number = 0
        
        while True:
            frame = self.read_frame()
            if frame is None:
                break
            
            # Convert to grayscale for comparison
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            if prev_frame is not None:
                # Calculate frame difference
                diff = cv2.absdiff(gray, prev_frame)
                mean_diff = np.mean(diff)
                
                # If difference is significant, yield frame
                if mean_diff > 10:  # Threshold for significant change
                    yield frame_number, frame
            
            prev_frame = gray
            frame_number += 1
    
    def get_optimal_frame_skip(self, target_fps: Optional[float] = None) -> int:
        """
        Calculate optimal frame skip to achieve target FPS.
        
        Args:
            target_fps: Target FPS. If None, uses config value.
            
        Returns:
            Frame skip value
        """
        target_fps = target_fps or config.video.target_fps
        video_info = self.get_video_info()
        
        if target_fps >= video_info.fps:
            return 1
        
        frame_skip = max(1, int(video_info.fps / target_fps))
        return frame_skip
    
    def validate_video_integrity(self) -> Dict[str, Any]:
        """
        Validate video file integrity.
        
        Returns:
            Dictionary with validation results
        """
        results = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'video_info': None
        }
        
        try:
            # Check if file can be opened
            self.open()
            
            # Get video info
            video_info = self.get_video_info()
            results['video_info'] = video_info
            
            # Validate properties
            if video_info.frame_count <= 0:
                results['errors'].append("Video has no frames")
                results['is_valid'] = False
            
            if video_info.fps <= 0:
                results['errors'].append("Invalid FPS")
                results['is_valid'] = False
            
            if video_info.width <= 0 or video_info.height <= 0:
                results['errors'].append("Invalid video dimensions")
                results['is_valid'] = False
            
            # Check duration
            if video_info.duration > config.video.max_duration_seconds:
                results['warnings'].append(f"Video duration ({video_info.duration:.1f}s) exceeds maximum ({config.video.max_duration_seconds}s)")
            
            # Check file size
            max_size_mb = config.storage.max_file_size_mb
            if video_info.size_mb > max_size_mb:
                results['warnings'].append(f"Video size ({video_info.size_mb:.1f}MB) exceeds maximum ({max_size_mb}MB)")
            
            # Test frame reading
            test_frame = self.read_frame(0)
            if test_frame is None:
                results['errors'].append("Cannot read first frame")
                results['is_valid'] = False
            
            self.close()
            
        except Exception as e:
            results['errors'].append(f"Video validation failed: {str(e)}")
            results['is_valid'] = False
        
        return results
    
    def __enter__(self):
        """Context manager entry."""
        self.open()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


class VideoBatchReader:
    """Batch video reader for processing multiple videos."""
    
    def __init__(self, video_paths: List[Union[str, Path]]):
        """
        Initialize batch video reader.
        
        Args:
            video_paths: List of video file paths
        """
        self.video_paths = [Path(p) for p in video_paths]
        self.readers = []
        
        logger.info(f"Initialized batch reader for {len(video_paths)} videos")
    
    def open_all(self) -> None:
        """Open all video files."""
        for video_path in self.video_paths:
            try:
                reader = VideoReader(video_path)
                reader.open()
                self.readers.append(reader)
                logger.info(f"Opened video: {video_path}")
            except Exception as e:
                logger.error(f"Failed to open video {video_path}: {e}")
    
    def close_all(self) -> None:
        """Close all video files."""
        for reader in self.readers:
            try:
                reader.close()
            except Exception as e:
                logger.error(f"Error closing video reader: {e}")
        
        self.readers.clear()
    
    def get_all_video_info(self) -> List[VideoInfo]:
        """Get information for all videos."""
        return [reader.get_video_info() for reader in self.readers]
    
    def validate_all_videos(self) -> Dict[str, Any]:
        """Validate all videos in the batch."""
        results = {
            'total_videos': len(self.video_paths),
            'valid_videos': 0,
            'invalid_videos': 0,
            'errors': [],
            'warnings': [],
            'video_details': []
        }
        
        for reader in self.readers:
            validation_result = reader.validate_video_integrity()
            results['video_details'].append({
                'path': reader.video_path,
                'validation': validation_result
            })
            
            if validation_result['is_valid']:
                results['valid_videos'] += 1
            else:
                results['invalid_videos'] += 1
                results['errors'].extend(validation_result['errors'])
            
            results['warnings'].extend(validation_result['warnings'])
        
        return results
    
    def __enter__(self):
        """Context manager entry."""
        self.open_all()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close_all()


def create_video_reader(video_path: Union[str, Path]) -> VideoReader:
    """
    Factory function to create a video reader.
    
    Args:
        video_path: Path to video file
        
    Returns:
        VideoReader instance
    """
    return VideoReader(video_path)


def validate_video_file(video_path: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate a single video file.
    
    Args:
        video_path: Path to video file
        
    Returns:
        Validation results
    """
    reader = VideoReader(video_path)
    return reader.validate_video_integrity()