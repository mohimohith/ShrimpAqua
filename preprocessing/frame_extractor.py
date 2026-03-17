"""
Video Frame Extractor for Shrimp Counting System.

This module provides functionality to extract evenly spaced frames from video files
for shrimp counting analysis. It handles various edge cases and provides comprehensive
logging for debugging and monitoring purposes.
"""

import cv2
import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Union
import numpy as np

logger = logging.getLogger(__name__)


class FrameExtractor:
    """
    A robust video frame extractor for shrimp counting system.
    
    Extracts evenly spaced frames from video files with comprehensive error handling
    and logging capabilities.
    """
    
    def __init__(self, target_frames: int = 10):
        """
        Initialize the FrameExtractor.
        
        Args:
            target_frames: Number of frames to extract (default: 10).
        """
        self.target_frames = target_frames
        self._video_capture: Optional[cv2.VideoCapture] = None
    
    def extract_frames(self, video_path: Union[str, Path]) -> List[np.ndarray]:
        """
        Extract evenly spaced frames from a video file.
        
        Args:
            video_path: Path to the video file.
            
        Returns:
            List of extracted frames as numpy arrays.
            
        Raises:
            FileNotFoundError: If video file doesn't exist.
            ValueError: If video is invalid or has zero frames.
            RuntimeError: If frame extraction fails.
        """
        video_path = Path(video_path)
        
        # Validate input file
        if not video_path.exists():
            error_msg = f"Video file not found: {video_path}"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        if not video_path.is_file():
            error_msg = f"Path is not a file: {video_path}"
            logger.error(error_msg)
            raise ValueError(error_msg)
        
        start_time = time.time()
        frames = []
        
        try:
            # Open video file
            self._video_capture = cv2.VideoCapture(str(video_path))
            
            if not self._video_capture.isOpened():
                error_msg = f"Failed to open video file: {video_path}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
            
            # Get video metadata
            metadata = self._get_video_metadata()
            logger.info(
                f"Video metadata - Duration: {metadata['duration']:.2f}s, "
                f"FPS: {metadata['fps']:.2f}, Total frames: {metadata['total_frames']}, "
                f"Resolution: {metadata['width']}x{metadata['height']}"
            )
            
            # Handle edge cases
            if metadata['total_frames'] == 0:
                error_msg = f"Video has zero frames: {video_path}"
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            if metadata['total_frames'] < self.target_frames:
                logger.warning(
                    f"Video has fewer frames ({metadata['total_frames']}) "
                    f"than target ({self.target_frames}). "
                    f"Extracting all available frames."
                )
                target_frames = metadata['total_frames']
            else:
                target_frames = self.target_frames
            
            # Compute frame indices
            frame_indices = self._compute_frame_indices(
                metadata['total_frames'], target_frames
            )
            logger.debug(f"Frame indices to extract: {frame_indices}")
            
            # Extract frames
            frames = self._extract_frames_by_indices(frame_indices)
            
            # Validate extraction
            if len(frames) != len(frame_indices):
                logger.warning(
                    f"Expected {len(frame_indices)} frames, got {len(frames)}. "
                    f"Video may have been corrupted or truncated."
                )
            
            processing_time = time.time() - start_time
            logger.info(
                f"Successfully extracted {len(frames)} frames from {video_path} "
                f"in {processing_time:.3f} seconds"
            )
            
            return frames
            
        except Exception as e:
            processing_time = time.time() - start_time
            logger.error(
                f"Failed to extract frames from {video_path} "
                f"in {processing_time:.3f} seconds: {e}"
            )
            raise
        
        finally:
            self._cleanup()
    
    def _get_video_metadata(self) -> dict:
        """
        Get video metadata including FPS, frame count, and resolution.
        
        Returns:
            Dictionary containing video metadata.
        """
        if self._video_capture is None:
            raise RuntimeError("Video capture not initialized")
        
        try:
            fps = self._video_capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(self._video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
            width = int(self._video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self._video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            duration = frame_count / fps if fps > 0 else 0.0
            
            return {
                'fps': fps,
                'total_frames': frame_count,
                'width': width,
                'height': height,
                'duration': duration
            }
        except Exception as e:
            logger.error(f"Failed to get video metadata: {e}")
            raise RuntimeError(f"Failed to get video metadata: {e}")
    
    def _compute_frame_indices(self, total_frames: int, target_frames: int) -> List[int]:
        """
        Compute evenly spaced frame indices.
        
        Args:
            total_frames: Total number of frames in the video.
            target_frames: Number of frames to extract.
            
        Returns:
            List of frame indices to extract.
        """
        if target_frames <= 0:
            raise ValueError(f"Target frames must be positive, got {target_frames}")
        
        if total_frames <= 0:
            raise ValueError(f"Total frames must be positive, got {total_frames}")
        
        if target_frames >= total_frames:
            # Extract all frames
            return list(range(total_frames))
        
        # Compute evenly spaced indices
        # Use linspace to get evenly distributed indices, then convert to integers
        indices = np.linspace(0, total_frames - 1, target_frames, dtype=int)
        
        # Ensure we don't have duplicates due to rounding
        unique_indices = sorted(list(set(indices)))
        
        # If we lost indices due to deduplication, add them back
        while len(unique_indices) < target_frames:
            # Find gaps and add indices
            for i in range(len(unique_indices) - 1):
                if unique_indices[i + 1] - unique_indices[i] > 1:
                    new_index = (unique_indices[i] + unique_indices[i + 1]) // 2
                    unique_indices.append(new_index)
                    unique_indices.sort()
                    break
        
        return unique_indices[:target_frames]
    
    def _extract_frames_by_indices(self, frame_indices: List[int]) -> List[np.ndarray]:
        """
        Extract frames at specified indices.
        
        Args:
            frame_indices: List of frame indices to extract.
            
        Returns:
            List of extracted frames as numpy arrays.
        """
        if not frame_indices:
            return []
        
        frames = []
        current_frame = 0
        
        try:
            for target_index in frame_indices:
                # Seek to the target frame
                # Note: set(CAP_PROP_POS_FRAMES) may not be perfectly accurate for all codecs
                # so we'll read frames sequentially for better reliability
                while current_frame < target_index:
                    ret, _ = self._video_capture.read()
                    if not ret:
                        logger.warning(f"Failed to read frame {current_frame}")
                        break
                    current_frame += 1
                
                # Read the target frame
                ret, frame = self._video_capture.read()
                if ret and frame is not None:
                    frames.append(frame)
                    current_frame += 1
                    logger.debug(f"Successfully extracted frame {target_index}")
                else:
                    logger.warning(f"Failed to extract frame {target_index}")
                    # Continue with remaining frames if possible
                    current_frame += 1
            
        except Exception as e:
            logger.error(f"Error during frame extraction: {e}")
            raise RuntimeError(f"Frame extraction failed: {e}")
        
        return frames
    
    def _cleanup(self) -> None:
        """Clean up video capture resources."""
        if self._video_capture is not None:
            try:
                self._video_capture.release()
                logger.debug("Video capture resources released")
            except Exception as e:
                logger.warning(f"Error releasing video capture: {e}")
            finally:
                self._video_capture = None


def extract_frames_from_video(
    video_path: Union[str, Path], 
    target_frames: int = 10
) -> List[np.ndarray]:
    """
    Convenience function to extract frames from a video file.
    
    Args:
        video_path: Path to the video file.
        target_frames: Number of frames to extract (default: 10).
        
    Returns:
        List of extracted frames as numpy arrays.
    """
    extractor = FrameExtractor(target_frames)
    return extractor.extract_frames(video_path)


def extract_frames_with_metadata(
    video_path: Union[str, Path], 
    target_frames: int = 10
) -> Tuple[List[np.ndarray], dict]:
    """
    Extract frames from a video file and return metadata.
    
    Args:
        video_path: Path to the video file.
        target_frames: Number of frames to extract (default: 10).
        
    Returns:
        Tuple of (frames, metadata) where frames is a list of numpy arrays
        and metadata is a dictionary containing video information.
    """
    extractor = FrameExtractor(target_frames)
    
    # Get metadata first
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")
    
    try:
        video_capture = cv2.VideoCapture(str(video_path))
        if not video_capture.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")
        
        metadata = {
            'fps': video_capture.get(cv2.CAP_PROP_FPS),
            'total_frames': int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'duration': 0.0
        }
        metadata['duration'] = metadata['total_frames'] / metadata['fps'] if metadata['fps'] > 0 else 0.0
        
        video_capture.release()
        
    except Exception as e:
        logger.error(f"Failed to get video metadata: {e}")
        raise
    
    # Extract frames
    frames = extractor.extract_frames(video_path)
    
    return frames, metadata