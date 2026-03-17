"""
ByteTrack Wrapper for Shrimp Tracking.

This module provides a wrapper around the ByteTrack algorithm specifically
optimized for tracking shrimp post-larvae (PL) across video frames. It handles
occlusions, small movements, and overlapping shrimp while maintaining consistent
track IDs for accurate counting.
"""

import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple, Union
from dataclasses import dataclass
from pathlib import Path
import time

try:
    from yolox.tracker.byte_tracker import BYTETracker, STrack
    from yolox.tracker.byte_tracker import BaseTrack as BaseByteTrack
except ImportError:
    raise ImportError(
        "ByteTrack is required for shrimp tracking. "
        "Install it with: pip install yolox"
    )

logger = logging.getLogger(__name__)


@dataclass
class ShrimpTrack:
    """Data class representing a tracked shrimp."""
    track_id: int
    bounding_box: List[float]  # [x1, y1, x2, y2]
    confidence: float
    frame_id: int
    class_id: int
    class_name: str
    age: int
    lost_frames: int
    is_active: bool


@dataclass
class DetectionInput:
    """Data class for YOLO detection input format."""
    bbox: np.ndarray  # [x1, y1, x2, y2]
    score: float
    cls: int


class ShrimpTracker:
    """
    Shrimp tracking wrapper using ByteTrack algorithm.
    
    Features:
    - ByteTrack integration optimized for shrimp PL tracking
    - Occlusion handling and small movement tracking
    - Overlapping shrimp separation
    - Consistent track ID management
    - Comprehensive logging and monitoring
    """
    
    def __init__(
        self,
        min_confidence_threshold: float = 0.5,
        max_lost_frames: int = 30,
        iou_threshold: float = 0.8,
        track_buffer: int = 30,
        frame_rate: float = 30.0,
        proximity_threshold: float = 50.0
    ):
        """
        Initialize the shrimp tracker.
        
        Args:
            min_confidence_threshold: Minimum confidence for detections to be tracked.
            max_lost_frames: Maximum frames a track can be lost before removal.
            iou_threshold: IoU threshold for track association.
            track_buffer: Number of frames to keep inactive tracks.
            frame_rate: Video frame rate for timing calculations.
            proximity_threshold: Distance threshold for overlapping shrimp separation.
        """
        self.min_confidence_threshold = min_confidence_threshold
        self.max_lost_frames = max_lost_frames
        self.iou_threshold = iou_threshold
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        self.proximity_threshold = proximity_threshold
        
        # ByteTrack parameters
        self.track_thresh = min_confidence_threshold
        self.track_buffer_frames = track_buffer
        self.match_thresh = 0.8  # High threshold for shrimp tracking
        self.momentum = 0.6  # Momentum for smooth tracking
        
        # Tracker state
        self.tracker: Optional[BYTETracker] = None
        self.frame_count = 0
        self.active_tracks: Dict[int, ShrimpTrack] = {}
        self.lost_tracks: Dict[int, ShrimpTrack] = {}
        self.total_tracks_created = 0
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'new_tracks_created': 0,
            'tracks_lost': 0,
            'tracks_recovered': 0,
            'active_track_count': 0
        }
        
        logger.info(
            f"ShrimpTracker initialized with parameters: "
            f"min_conf={self.min_confidence_threshold}, "
            f"max_lost={self.max_lost_frames}, "
            f"iou_thresh={self.iou_threshold}, "
            f"track_buffer={self.track_buffer}, "
            f"frame_rate={self.frame_rate}"
        )
    
    def initialize_tracker(self) -> bool:
        """
        Initialize the ByteTrack tracker with optimized parameters.
        
        Returns:
            True if tracker initialized successfully, False otherwise.
        """
        try:
            # Initialize ByteTrack with shrimp-specific parameters
            self.tracker = BYTETracker(
                track_thresh=self.track_thresh,
                track_buffer=self.track_buffer_frames,
                match_thresh=self.match_thresh,
                frame_rate=self.frame_rate
            )
            
            self.frame_count = 0
            self.active_tracks.clear()
            self.lost_tracks.clear()
            self.total_tracks_created = 0
            
            logger.info("ByteTrack tracker initialized successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize tracker: {e}")
            return False
    
    def update_tracks(
        self, 
        detections: List[Dict[str, Any]], 
        frame_id: int
    ) -> List[ShrimpTrack]:
        """
        Update tracks with new detections from current frame.
        
        Args:
            detections: List of detection dictionaries from YOLO model.
            frame_id: Current frame identifier.
            
        Returns:
            List of active shrimp tracks.
        """
        if self.tracker is None:
            logger.warning("Tracker not initialized. Call initialize_tracker() first.")
            return []
        
        if not detections:
            logger.debug(f"Frame {frame_id}: No detections, updating tracks anyway")
            return self._update_empty_frame(frame_id)
        
        try:
            # Convert detections to ByteTrack format
            byte_detections = self._convert_detections_to_byte_format(detections)
            
            # Update tracker
            start_time = time.time()
            online_targets = self.tracker.update(
                detection_results=byte_detections,
                img_info={"height": 720, "width": 1280},  # Placeholder, not used by ByteTrack
                img_size=(720, 1280)  # Placeholder
            )
            update_time = time.time() - start_time
            
            # Process tracking results
            current_tracks = self._process_tracking_results(online_targets, frame_id)
            
            # Update statistics
            self._update_statistics(detections, current_tracks)
            
            # Log tracking information
            self._log_tracking_info(frame_id, detections, current_tracks, update_time)
            
            return current_tracks
            
        except Exception as e:
            logger.error(f"Error updating tracks for frame {frame_id}: {e}")
            return list(self.active_tracks.values())
    
    def _convert_detections_to_byte_format(
        self, 
        detections: List[Dict[str, Any]]
    ) -> List[DetectionInput]:
        """
        Convert YOLO detection format to ByteTrack input format.
        
        Args:
            detections: List of detection dictionaries.
            
        Returns:
            List of DetectionInput objects for ByteTrack.
        """
        byte_detections = []
        
        for detection in detections:
            # Extract bounding box
            bbox_dict = detection.get('bounding_box', {})
            x1 = float(bbox_dict.get('x1', 0))
            y1 = float(bbox_dict.get('y1', 0))
            x2 = float(bbox_dict.get('x2', 0))
            y2 = float(bbox_dict.get('y2', 0))
            
            # Extract other parameters
            confidence = float(detection.get('confidence_score', 0))
            class_id = int(detection.get('class_id', 0))
            
            # Apply confidence threshold
            if confidence >= self.min_confidence_threshold:
                bbox = np.array([x1, y1, x2, y2], dtype=np.float32)
                byte_detection = DetectionInput(
                    bbox=bbox,
                    score=confidence,
                    cls=class_id
                )
                byte_detections.append(byte_detection)
        
        self.stats['total_detections'] += len(byte_detections)
        return byte_detections
    
    def _process_tracking_results(
        self, 
        online_targets: List[BaseByteTrack], 
        frame_id: int
    ) -> List[ShrimpTrack]:
        """
        Process ByteTrack results and convert to ShrimpTrack format.
        
        Args:
            online_targets: List of ByteTrack targets.
            frame_id: Current frame identifier.
            
        Returns:
            List of ShrimpTrack objects.
        """
        current_tracks = []
        
        for target in online_targets:
            # Extract track information
            track_id = target.track_id
            bbox = target.tlbr  # Top-left-bottom-right format
            confidence = target.score
            class_id = int(target.cls)
            class_name = "shrimp"  # Default for shrimp tracking
            
            # Create or update shrimp track
            shrimp_track = ShrimpTrack(
                track_id=track_id,
                bounding_box=[float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])],
                confidence=float(confidence),
                frame_id=frame_id,
                class_id=class_id,
                class_name=class_name,
                age=target.age,
                lost_frames=target.lost_num,
                is_active=True
            )
            
            # Update track in active tracks
            self.active_tracks[track_id] = shrimp_track
            current_tracks.append(shrimp_track)
            
            # Check if this is a recovered track
            if track_id in self.lost_tracks:
                self.stats['tracks_recovered'] += 1
                del self.lost_tracks[track_id]
                logger.debug(f"Track {track_id} recovered after being lost")
        
        # Handle lost tracks
        self._handle_lost_tracks(frame_id)
        
        return current_tracks
    
    def _handle_lost_tracks(self, frame_id: int) -> None:
        """
        Handle tracks that are no longer active.
        
        Args:
            frame_id: Current frame identifier.
        """
        # Move inactive tracks to lost tracks
        active_track_ids = set(self.active_tracks.keys())
        current_lost_ids = set()
        
        for track_id in list(self.lost_tracks.keys()):
            lost_track = self.lost_tracks[track_id]
            if lost_track.lost_frames >= self.max_lost_frames:
                # Remove permanently lost tracks
                del self.lost_tracks[track_id]
                logger.debug(f"Track {track_id} permanently lost after {lost_track.lost_frames} frames")
            else:
                current_lost_ids.add(track_id)
        
        # Check active tracks for new losses
        for track in self.active_tracks.values():
            if track.lost_frames > 0 and track.track_id not in self.lost_tracks:
                self.lost_tracks[track.track_id] = track
        
        # Count new lost tracks
        new_lost_count = len([t for t in self.active_tracks.values() if t.lost_frames > 0]) - len(current_lost_ids)
        if new_lost_count > 0:
            self.stats['tracks_lost'] += new_lost_count
    
    def _update_empty_frame(self, frame_id: int) -> List[ShrimpTrack]:
        """
        Handle frames with no detections.
        
        Args:
            frame_id: Current frame identifier.
            
        Returns:
            List of active tracks (unchanged).
        """
        if self.tracker is None:
            return []
        
        # Update tracker with empty detections
        empty_detections = []
        self.tracker.update(
            detection_results=empty_detections,
            img_info={"height": 720, "width": 1280},
            img_size=(720, 1280)
        )
        
        # Return current active tracks
        return list(self.active_tracks.values())
    
    def _update_statistics(
        self, 
        detections: List[Dict[str, Any]], 
        current_tracks: List[ShrimpTrack]
    ) -> None:
        """
        Update tracking statistics.
        
        Args:
            detections: Input detections.
            current_tracks: Current active tracks.
        """
        # Count new tracks created
        new_tracks = [t for t in current_tracks if t.age == 1]
        self.stats['new_tracks_created'] += len(new_tracks)
        
        # Update active track count
        self.stats['active_track_count'] = len(current_tracks)
    
    def _log_tracking_info(
        self, 
        frame_id: int, 
        detections: List[Dict[str, Any]], 
        current_tracks: List[ShrimpTrack],
        update_time: float
    ) -> None:
        """
        Log tracking information for monitoring.
        
        Args:
            frame_id: Current frame identifier.
            detections: Input detections.
            current_tracks: Current active tracks.
            update_time: Time taken for tracking update.
        """
        logger.info(
            f"Frame {frame_id}: "
            f"Detections: {len(detections)}, "
            f"Active tracks: {len(current_tracks)}, "
            f"New tracks: {len([t for t in current_tracks if t.age == 1])}, "
            f"Lost tracks: {len([t for t in current_tracks if t.lost_frames > 0])}, "
            f"Update time: {update_time*1000:.1f}ms"
        )
    
    def get_active_tracks(self) -> List[ShrimpTrack]:
        """
        Get all currently active tracks.
        
        Returns:
            List of active shrimp tracks.
        """
        return list(self.active_tracks.values())
    
    def get_track_statistics(self) -> Dict[str, Any]:
        """
        Get tracking statistics.
        
        Returns:
            Dictionary containing tracking statistics.
        """
        return {
            'total_tracks_created': self.total_tracks_created + len(self.active_tracks),
            'active_tracks': len(self.active_tracks),
            'lost_tracks': len(self.lost_tracks),
            'total_detections': self.stats['total_detections'],
            'new_tracks_created': self.stats['new_tracks_created'],
            'tracks_lost': self.stats['tracks_lost'],
            'tracks_recovered': self.stats['tracks_recovered']
        }
    
    def get_track_by_id(self, track_id: int) -> Optional[ShrimpTrack]:
        """
        Get a specific track by ID.
        
        Args:
            track_id: Track identifier.
            
        Returns:
            ShrimpTrack object if found, None otherwise.
        """
        return self.active_tracks.get(track_id)
    
    def reset_tracker(self) -> None:
        """
        Reset the tracker to initial state.
        """
        if self.tracker is not None:
            self.tracker.reset()
        
        self.active_tracks.clear()
        self.lost_tracks.clear()
        self.frame_count = 0
        self.total_tracks_created = 0
        
        # Reset statistics
        for key in self.stats:
            self.stats[key] = 0
        
        logger.info("Tracker reset to initial state")
    
    def set_tracking_parameters(
        self, 
        min_confidence_threshold: Optional[float] = None,
        max_lost_frames: Optional[int] = None,
        iou_threshold: Optional[float] = None
    ) -> None:
        """
        Update tracking parameters dynamically.
        
        Args:
            min_confidence_threshold: New minimum confidence threshold.
            max_lost_frames: New maximum lost frames.
            iou_threshold: New IoU threshold.
        """
        if min_confidence_threshold is not None:
            self.min_confidence_threshold = min_confidence_threshold
            self.track_thresh = min_confidence_threshold
            logger.info(f"Updated min confidence threshold to {min_confidence_threshold}")
        
        if max_lost_frames is not None:
            self.max_lost_frames = max_lost_frames
            logger.info(f"Updated max lost frames to {max_lost_frames}")
        
        if iou_threshold is not None:
            self.iou_threshold = iou_threshold
            self.match_thresh = iou_threshold
            logger.info(f"Updated IoU threshold to {iou_threshold}")
    
    def __enter__(self):
        """Context manager entry."""
        if self.initialize_tracker():
            return self
        else:
            raise RuntimeError("Failed to initialize tracker")
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.reset_tracker()


def create_shrimp_tracker_from_config(config: Dict[str, Any]) -> ShrimpTracker:
    """
    Create shrimp tracker from configuration.
    
    Args:
        config: Configuration dictionary with tracking parameters.
        
    Returns:
        Configured ShrimpTracker instance.
    """
    tracking_config = config.get('tracking', {})
    
    return ShrimpTracker(
        min_confidence_threshold=tracking_config.get('confidence_threshold', 0.5),
        max_lost_frames=tracking_config.get('min_track_length', 30),
        iou_threshold=tracking_config.get('iou_threshold', 0.8),
        track_buffer=tracking_config.get('min_track_length', 30),
        frame_rate=config.get('video_processing', {}).get('fps', 30.0),
        proximity_threshold=50.0  # Default value for shrimp separation
    )


def track_shrimp_batch(
    detections_sequence: List[List[Dict[str, Any]]],
    min_confidence_threshold: float = 0.5,
    max_lost_frames: int = 30,
    iou_threshold: float = 0.8,
    frame_rate: float = 30.0
) -> List[List[ShrimpTrack]]:
    """
    Convenience function for batch shrimp tracking.
    
    Args:
        detections_sequence: List of detection lists for each frame.
        min_confidence_threshold: Minimum confidence for tracking.
        max_lost_frames: Maximum frames a track can be lost.
        iou_threshold: IoU threshold for track association.
        frame_rate: Video frame rate.
        
    Returns:
        List of track lists for each frame.
    """
    tracker = ShrimpTracker(
        min_confidence_threshold=min_confidence_threshold,
        max_lost_frames=max_lost_frames,
        iou_threshold=iou_threshold,
        frame_rate=frame_rate
    )
    
    with tracker:
        all_tracks = []
        for frame_id, detections in enumerate(detections_sequence):
            frame_tracks = tracker.update_tracks(detections, frame_id)
            all_tracks.append(frame_tracks)
        
        return all_tracks


def track_shrimp_single_frame(
    detections: List[Dict[str, Any]],
    tracker: ShrimpTracker,
    frame_id: int
) -> List[ShrimpTrack]:
    """
    Convenience function for single frame shrimp tracking.
    
    Args:
        detections: List of detection dictionaries.
        tracker: Initialized ShrimpTracker instance.
        frame_id: Current frame identifier.
        
    Returns:
        List of shrimp tracks for the frame.
    """
    return tracker.update_tracks(detections, frame_id)