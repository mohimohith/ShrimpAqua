"""
Duplicate Shrimp Removal Module.

This module provides functionality to remove duplicate shrimp counts by using
tracking IDs to count only unique shrimp across multiple frames. It handles
edge cases like temporary disappearances and short-lived false detections.
"""

import logging
from typing import List, Dict, Set, Optional, Any, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import time

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus

logger = get_logger(__name__)


@dataclass
class ShrimpTrackInfo:
    """Information about a tracked shrimp."""
    track_id: int
    first_seen_frame: int
    last_seen_frame: int
    total_detections: int
    confidence_history: List[float]
    is_valid: bool = True
    removed_reason: Optional[str] = None


@dataclass
class DuplicateRemovalConfig:
    """Configuration for duplicate removal."""
    # Minimum track length to consider a shrimp valid
    minimum_track_length: int = 3
    
    # Minimum average confidence for a valid track
    minimum_average_confidence: float = 0.5
    
    # Maximum allowed gap in frames for track continuity
    max_frame_gap: int = 5
    
    # Whether to enable confidence-based filtering
    enable_confidence_filtering: bool = True
    
    # Whether to enable track length filtering
    enable_length_filtering: bool = True
    
    # Whether to enable gap-based filtering
    enable_gap_filtering: bool = True


class DuplicateRemover:
    """
    Duplicate shrimp remover using tracking IDs.
    
    Features:
    - Unique shrimp counting using track IDs
    - Configurable minimum track length filtering
    - Confidence-based track validation
    - Gap-based track continuity checking
    - Comprehensive tracking statistics
    """
    
    def __init__(self, config: Optional[DuplicateRemovalConfig] = None):
        """
        Initialize the duplicate remover.
        
        Args:
            config: Configuration for duplicate removal
        """
        self.config = config or DuplicateRemovalConfig()
        
        # Track storage
        self.shrimp_tracks: Dict[int, ShrimpTrackInfo] = {}
        self.current_frame_id: int = 0
        
        # Statistics
        self.stats = {
            'total_detections': 0,
            'unique_tracks_found': 0,
            'tracks_removed_short': 0,
            'tracks_removed_low_confidence': 0,
            'tracks_removed_gaps': 0,
            'current_active_tracks': 0,
            'processing_time': 0.0
        }
        
        logger.info(
            f"DuplicateRemover initialized with config: "
            f"min_track_length={self.config.minimum_track_length}, "
            f"min_confidence={self.config.minimum_average_confidence}, "
            f"max_gap={self.config.max_frame_gap}"
        )
    
    def update_tracks(
        self, 
        tracked_objects: List[Dict[str, Any]], 
        frame_id: Optional[int] = None
    ) -> Dict[str, Any]:
        """
        Update shrimp tracks with new tracked objects from current frame.
        
        Args:
            tracked_objects: List of tracked objects from tracker
            frame_id: Current frame identifier
            
        Returns:
            Dictionary containing update results and statistics
        """
        start_time = time.time()
        
        if frame_id is not None:
            self.current_frame_id = frame_id
        
        # Reset current frame statistics
        frame_stats = {
            'new_tracks': 0,
            'existing_tracks': 0,
            'total_objects': len(tracked_objects)
        }
        
        try:
            # Process each tracked object
            for obj in tracked_objects:
                track_id = obj.get('track_id')
                confidence = obj.get('confidence', 0.0)
                
                if track_id is None:
                    continue
                
                self.stats['total_detections'] += 1
                
                if track_id in self.shrimp_tracks:
                    # Update existing track
                    self._update_existing_track(track_id, confidence)
                    frame_stats['existing_tracks'] += 1
                else:
                    # Create new track
                    self._create_new_track(track_id, confidence)
                    frame_stats['new_tracks'] += 1
                    self.stats['unique_tracks_found'] += 1
            
            # Update current active tracks count
            self.stats['current_active_tracks'] = len(self.shrimp_tracks)
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.stats['processing_time'] += processing_time
            
            # Log frame update
            logger.debug(
                f"Frame {self.current_frame_id}: {frame_stats['total_objects']} objects, "
                f"{frame_stats['new_tracks']} new tracks, {frame_stats['existing_tracks']} existing"
            )
            
            return {
                'success': True,
                'frame_stats': frame_stats,
                'total_unique_tracks': len(self.shrimp_tracks),
                'processing_time': processing_time
            }
            
        except Exception as e:
            logger.error(f"Error updating tracks for frame {self.current_frame_id}: {e}")
            return {
                'success': False,
                'error': str(e),
                'frame_stats': frame_stats,
                'processing_time': time.time() - start_time
            }
    
    def _create_new_track(self, track_id: int, confidence: float) -> None:
        """Create a new shrimp track."""
        track_info = ShrimpTrackInfo(
            track_id=track_id,
            first_seen_frame=self.current_frame_id,
            last_seen_frame=self.current_frame_id,
            total_detections=1,
            confidence_history=[confidence]
        )
        
        self.shrimp_tracks[track_id] = track_info
        logger.debug(f"Created new track {track_id} at frame {self.current_frame_id}")
    
    def _update_existing_track(self, track_id: int, confidence: float) -> None:
        """Update an existing shrimp track."""
        track_info = self.shrimp_tracks[track_id]
        
        # Update track information
        track_info.last_seen_frame = self.current_frame_id
        track_info.total_detections += 1
        track_info.confidence_history.append(confidence)
        
        # Check for gaps (if enabled)
        if (self.config.enable_gap_filtering and 
            track_info.last_seen_frame - track_info.first_seen_frame > self.config.max_frame_gap):
            self._remove_track(track_id, "excessive_frame_gap")
    
    def _remove_track(self, track_id: int, reason: str) -> None:
        """Remove a track with specified reason."""
        if track_id in self.shrimp_tracks:
            track_info = self.shrimp_tracks[track_id]
            track_info.is_valid = False
            track_info.removed_reason = reason
            
            # Update statistics based on removal reason
            if reason == "too_short":
                self.stats['tracks_removed_short'] += 1
            elif reason == "low_confidence":
                self.stats['tracks_removed_low_confidence'] += 1
            elif reason == "excessive_frame_gap":
                self.stats['tracks_removed_gaps'] += 1
            
            logger.debug(f"Removed track {track_id} due to {reason}")
    
    def get_unique_count(self) -> int:
        """
        Get the count of unique shrimp (valid tracks).
        
        Returns:
            Number of unique shrimp
        """
        valid_tracks = self._get_valid_tracks()
        return len(valid_tracks)
    
    def get_unique_track_ids(self) -> List[int]:
        """
        Get list of unique track IDs (valid tracks).
        
        Returns:
            List of valid track IDs
        """
        valid_tracks = self._get_valid_tracks()
        return [track.track_id for track in valid_tracks]
    
    def get_unique_tracks_info(self) -> List[ShrimpTrackInfo]:
        """
        Get detailed information about all unique tracks.
        
        Returns:
            List of valid ShrimpTrackInfo objects
        """
        return self._get_valid_tracks()
    
    def _get_valid_tracks(self) -> List[ShrimpTrackInfo]:
        """Get list of valid tracks based on current configuration."""
        valid_tracks = []
        
        for track_info in self.shrimp_tracks.values():
            if not track_info.is_valid:
                continue
            
            # Apply filters based on configuration
            if self.config.enable_length_filtering:
                if track_info.total_detections < self.config.minimum_track_length:
                    self._remove_track(track_info.track_id, "too_short")
                    continue
            
            if self.config.enable_confidence_filtering:
                avg_confidence = sum(track_info.confidence_history) / len(track_info.confidence_history)
                if avg_confidence < self.config.minimum_average_confidence:
                    self._remove_track(track_info.track_id, "low_confidence")
                    continue
            
            # If we reach here, the track is valid
            valid_tracks.append(track_info)
        
        return valid_tracks
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the duplicate removal process.
        
        Returns:
            Dictionary containing all statistics
        """
        valid_tracks = self._get_valid_tracks()
        
        stats = self.stats.copy()
        stats.update({
            'valid_tracks': len(valid_tracks),
            'invalid_tracks': len(self.shrimp_tracks) - len(valid_tracks),
            'average_track_length': self._calculate_average_track_length(),
            'average_confidence': self._calculate_average_confidence(),
            'removal_rate': self._calculate_removal_rate(),
            'processing_efficiency': self._calculate_processing_efficiency()
        })
        
        return stats
    
    def _calculate_average_track_length(self) -> float:
        """Calculate average length of all tracks."""
        if not self.shrimp_tracks:
            return 0.0
        
        total_length = sum(track.total_detections for track in self.shrimp_tracks.values())
        return total_length / len(self.shrimp_tracks)
    
    def _calculate_average_confidence(self) -> float:
        """Calculate average confidence across all tracks."""
        if not self.shrimp_tracks:
            return 0.0
        
        total_confidence = 0.0
        total_detections = 0
        
        for track in self.shrimp_tracks.values():
            total_confidence += sum(track.confidence_history)
            total_detections += len(track.confidence_history)
        
        return total_confidence / total_detections if total_detections > 0 else 0.0
    
    def _calculate_removal_rate(self) -> float:
        """Calculate the rate of track removal."""
        total_tracks = len(self.shrimp_tracks)
        if total_tracks == 0:
            return 0.0
        
        invalid_tracks = sum(1 for track in self.shrimp_tracks.values() if not track.is_valid)
        return invalid_tracks / total_tracks
    
    def _calculate_processing_efficiency(self) -> float:
        """Calculate processing efficiency (valid detections per second)."""
        if self.stats['processing_time'] == 0:
            return 0.0
        
        valid_tracks = self._get_valid_tracks()
        total_valid_detections = sum(track.total_detections for track in valid_tracks)
        
        return total_valid_detections / self.stats['processing_time']
    
    def reset(self) -> None:
        """Reset the duplicate remover to initial state."""
        self.shrimp_tracks.clear()
        self.current_frame_id = 0
        
        # Reset statistics
        for key in self.stats:
            if key != 'processing_time':  # Keep cumulative processing time
                self.stats[key] = 0
        
        logger.info("DuplicateRemover reset to initial state")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.reset()
        logger.info("DuplicateRemover cleanup completed")
    
    def get_track_details(self, track_id: int) -> Optional[ShrimpTrackInfo]:
        """
        Get detailed information about a specific track.
        
        Args:
            track_id: Track identifier
            
        Returns:
            ShrimpTrackInfo if found, None otherwise
        """
        return self.shrimp_tracks.get(track_id)
    
    def remove_inactive_tracks(self, max_inactive_frames: int = 10) -> int:
        """
        Remove tracks that haven't been seen recently.
        
        Args:
            max_inactive_frames: Maximum frames since last seen
            
        Returns:
            Number of tracks removed
        """
        removed_count = 0
        current_frame = self.current_frame_id
        
        tracks_to_remove = []
        for track_id, track_info in self.shrimp_tracks.items():
            if current_frame - track_info.last_seen_frame > max_inactive_frames:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            self._remove_track(track_id, "inactive")
            removed_count += 1
        
        if removed_count > 0:
            logger.info(f"Removed {removed_count} inactive tracks")
        
        return removed_count
    
    def set_config(self, config: DuplicateRemovalConfig) -> None:
        """
        Update configuration dynamically.
        
        Args:
            config: New configuration
        """
        old_config = self.config
        self.config = config
        
        logger.info(
            f"Updated configuration: "
            f"min_track_length={config.minimum_track_length}, "
            f"min_confidence={config.minimum_average_confidence}, "
            f"max_gap={config.max_frame_gap}"
        )
        
        # Re-evaluate existing tracks with new configuration
        self._re_evaluate_tracks(old_config, config)
    
    def _re_evaluate_tracks(self, old_config: DuplicateRemovalConfig, new_config: DuplicateRemovalConfig) -> None:
        """Re-evaluate existing tracks with new configuration."""
        # Only re-evaluate if filtering was enabled/disabled
        if (old_config.enable_length_filtering != new_config.enable_length_filtering or
            old_config.enable_confidence_filtering != new_config.enable_confidence_filtering):
            
            # Re-check all tracks
            for track_id in list(self.shrimp_tracks.keys()):
                track_info = self.shrimp_tracks[track_id]
                
                # If track was previously removed, restore it temporarily for re-evaluation
                if not track_info.is_valid:
                    track_info.is_valid = True
                    track_info.removed_reason = None
                
                # Re-evaluate with new config
                if new_config.enable_length_filtering:
                    if track_info.total_detections < new_config.minimum_track_length:
                        self._remove_track(track_id, "too_short")
                        continue
                
                if new_config.enable_confidence_filtering:
                    avg_confidence = sum(track_info.confidence_history) / len(track_info.confidence_history)
                    if avg_confidence < new_config.minimum_average_confidence:
                        self._remove_track(track_id, "low_confidence")
                        continue


def create_duplicate_remover_from_config(config_dict: Dict[str, Any]) -> DuplicateRemover:
    """
    Create duplicate remover from configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        
    Returns:
        Configured DuplicateRemover instance
    """
    duplicate_config = config_dict.get('duplicate_removal', {})
    
    config = DuplicateRemovalConfig(
        minimum_track_length=duplicate_config.get('minimum_track_length', 3),
        minimum_average_confidence=duplicate_config.get('minimum_average_confidence', 0.5),
        max_frame_gap=duplicate_config.get('max_frame_gap', 5),
        enable_confidence_filtering=duplicate_config.get('enable_confidence_filtering', True),
        enable_length_filtering=duplicate_config.get('enable_length_filtering', True),
        enable_gap_filtering=duplicate_config.get('enable_gap_filtering', True)
    )
    
    return DuplicateRemover(config)


def remove_duplicates_batch(
    tracked_objects_sequence: List[List[Dict[str, Any]]],
    minimum_track_length: int = 3,
    minimum_average_confidence: float = 0.5
) -> Dict[str, Any]:
    """
    Convenience function for batch duplicate removal.
    
    Args:
        tracked_objects_sequence: List of tracked object lists for each frame
        minimum_track_length: Minimum track length for valid shrimp
        minimum_average_confidence: Minimum average confidence for valid tracks
        
    Returns:
        Dictionary containing results and statistics
    """
    remover = DuplicateRemover(
        config=DuplicateRemovalConfig(
            minimum_track_length=minimum_track_length,
            minimum_average_confidence=minimum_average_confidence
        )
    )
    
    # Process all frames
    for frame_id, tracked_objects in enumerate(tracked_objects_sequence):
        remover.update_tracks(tracked_objects, frame_id)
    
    # Get results
    unique_count = remover.get_unique_count()
    unique_ids = remover.get_unique_track_ids()
    statistics = remover.get_statistics()
    
    return {
        'unique_count': unique_count,
        'unique_track_ids': unique_ids,
        'statistics': statistics,
        'success': True
    }


def count_unique_shrimp_from_tracks(
    tracked_objects_sequence: List[List[Dict[str, Any]]],
    config: Optional[DuplicateRemovalConfig] = None
) -> int:
    """
    Count unique shrimp from a sequence of tracked objects.
    
    Args:
        tracked_objects_sequence: List of tracked object lists for each frame
        config: Configuration for duplicate removal
        
    Returns:
        Number of unique shrimp
    """
    remover = DuplicateRemover(config)
    
    # Process all frames
    for frame_id, tracked_objects in enumerate(tracked_objects_sequence):
        remover.update_tracks(tracked_objects, frame_id)
    
    return remover.get_unique_count()