"""
Track management utilities for the shrimp counting system.

This module provides functionality to manage and analyze tracked objects,
including track lifecycle management, track analysis, and shrimp counting
based on tracking data.
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple, Any, Union
from dataclasses import dataclass
from collections import defaultdict, deque
import time

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus, JobStatus
from tracking.bytetrack_wrapper import Track, TrackConfig

logger = get_logger(__name__)


@dataclass
class TrackAnalysis:
    """Analysis results for a single track."""
    track_id: int
    lifetime: int
    total_confidence: float
    avg_confidence: float
    max_confidence: float
    min_confidence: float
    path_length: float
    avg_speed: float
    direction_changes: int
    shrimp_count: int = 1  # Each track represents one shrimp


@dataclass
class TrackManagerConfig:
    """Configuration for track management."""
    # Track analysis
    min_track_lifetime: int = 5
    min_avg_confidence: float = 0.5
    max_speed_threshold: float = 100.0
    
    # Counting logic
    count_active_tracks: bool = True
    count_confirmed_tracks: bool = True
    count_unique_tracks: bool = True
    
    # Track filtering
    filter_low_confidence: bool = True
    filter_short_tracks: bool = True
    filter_fast_moving: bool = True
    
    # Temporal analysis
    temporal_window_size: int = 10
    temporal_smoothing: bool = True


class TrackManager:
    """Manager for tracked objects with analysis and counting capabilities."""
    
    def __init__(self, config: Optional[TrackManagerConfig] = None):
        """
        Initialize track manager.
        
        Args:
            config: Track management configuration
        """
        self.config = config or TrackManagerConfig()
        self.tracks: Dict[int, Track] = {}
        self.track_history: Dict[int, List[Track]] = {}
        self.analysis_cache: Dict[int, TrackAnalysis] = {}
        
        # Track statistics
        self.total_tracks_created = 0
        self.total_tracks_removed = 0
        self.confirmed_tracks = set()
        
        # Temporal analysis
        self.temporal_windows: Dict[int, deque] = defaultdict(lambda: deque(maxlen=self.config.temporal_window_size))
        
        logger.info(f"Initialized track manager with config: {self.config}")
    
    def update_tracks(
        self,
        current_tracks: List[Track],
        frame_id: int
    ) -> Dict[str, Any]:
        """
        Update track manager with current frame tracks.
        
        Args:
            current_tracks: List of tracks from current frame
            frame_id: Current frame ID
            
        Returns:
            Update statistics
        """
        start_time = time.time()
        
        # Store track history
        for track in current_tracks:
            if track.track_id not in self.track_history:
                self.track_history[track.track_id] = []
                self.total_tracks_created += 1
            
            self.track_history[track.track_id].append(track)
            self.temporal_windows[track.track_id].append(track)
        
        # Update current tracks
        self.tracks = {track.track_id: track for track in current_tracks}
        
        # Analyze tracks
        self._analyze_tracks(current_tracks)
        
        # Filter tracks based on criteria
        filtered_tracks = self._filter_tracks(current_tracks)
        
        # Update confirmed tracks
        self._update_confirmed_tracks(filtered_tracks)
        
        processing_time = time.time() - start_time
        
        stats = {
            'frame_id': frame_id,
            'input_tracks': len(current_tracks),
            'filtered_tracks': len(filtered_tracks),
            'confirmed_tracks': len(self.confirmed_tracks),
            'total_tracks_created': self.total_tracks_created,
            'total_tracks_removed': self.total_tracks_removed,
            'processing_time': processing_time
        }
        
        logger.debug(f"Track update completed: {stats}")
        return stats
    
    def _analyze_tracks(self, tracks: List[Track]) -> None:
        """Analyze individual tracks for quality metrics."""
        for track in tracks:
            if track.track_id in self.analysis_cache:
                continue
            
            track_history = self.track_history.get(track.track_id, [])
            if len(track_history) < self.config.min_track_lifetime:
                continue
            
            # Calculate track metrics
            confidences = [t.confidence for t in track_history]
            positions = [(t.bbox[0], t.bbox[1]) for t in track_history]
            
            # Path length calculation
            path_length = 0.0
            for i in range(1, len(positions)):
                dx = positions[i][0] - positions[i-1][0]
                dy = positions[i][1] - positions[i-1][1]
                path_length += np.sqrt(dx**2 + dy**2)
            
            # Speed calculation
            speeds = []
            for i in range(1, len(positions)):
                distance = np.sqrt((positions[i][0] - positions[i-1][0])**2 + 
                                 (positions[i][1] - positions[i-1][1])**2)
                speeds.append(distance)
            
            avg_speed = np.mean(speeds) if speeds else 0.0
            
            # Direction changes
            direction_changes = 0
            if len(speeds) > 2:
                for i in range(1, len(speeds) - 1):
                    if speeds[i] > speeds[i-1] and speeds[i] > speeds[i+1]:
                        direction_changes += 1
            
            analysis = TrackAnalysis(
                track_id=track.track_id,
                lifetime=len(track_history),
                total_confidence=sum(confidences),
                avg_confidence=np.mean(confidences),
                max_confidence=max(confidences),
                min_confidence=min(confidences),
                path_length=path_length,
                avg_speed=avg_speed,
                direction_changes=direction_changes
            )
            
            self.analysis_cache[track.track_id] = analysis
    
    def _filter_tracks(self, tracks: List[Track]) -> List[Track]:
        """Filter tracks based on quality criteria."""
        filtered_tracks = []
        
        for track in tracks:
            analysis = self.analysis_cache.get(track.track_id)
            
            # Skip tracks without analysis
            if analysis is None:
                continue
            
            # Filter based on confidence
            if self.config.filter_low_confidence and analysis.avg_confidence < self.config.min_avg_confidence:
                continue
            
            # Filter based on track lifetime
            if self.config.filter_short_tracks and analysis.lifetime < self.config.min_track_lifetime:
                continue
            
            # Filter based on speed
            if self.config.filter_fast_moving and analysis.avg_speed > self.config.max_speed_threshold:
                continue
            
            filtered_tracks.append(track)
        
        return filtered_tracks
    
    def _update_confirmed_tracks(self, tracks: List[Track]) -> None:
        """Update set of confirmed tracks."""
        for track in tracks:
            if track.track_id not in self.confirmed_tracks:
                # A track is confirmed if it has been tracked for minimum lifetime
                analysis = self.analysis_cache.get(track.track_id)
                if analysis and analysis.lifetime >= self.config.min_track_lifetime:
                    self.confirmed_tracks.add(track.track_id)
    
    def get_shrimp_count(self) -> Dict[str, int]:
        """Get shrimp count based on different counting strategies."""
        counts = {}
        
        # Count active tracks
        if self.config.count_active_tracks:
            counts['active_tracks'] = len(self.tracks)
        
        # Count confirmed tracks
        if self.config.count_confirmed_tracks:
            counts['confirmed_tracks'] = len(self.confirmed_tracks)
        
        # Count unique tracks (all tracks ever seen)
        if self.config.count_unique_tracks:
            counts['unique_tracks'] = len(self.track_history)
        
        # Get best estimate
        if self.config.count_confirmed_tracks:
            counts['best_estimate'] = counts['confirmed_tracks']
        elif self.config.count_active_tracks:
            counts['best_estimate'] = counts['active_tracks']
        else:
            counts['best_estimate'] = counts['unique_tracks']
        
        return counts
    
    def get_track_statistics(self) -> Dict[str, Any]:
        """Get comprehensive track statistics."""
        if not self.analysis_cache:
            return {}
        
        analysis_values = list(self.analysis_cache.values())
        
        # Aggregate statistics
        avg_lifetime = np.mean([a.lifetime for a in analysis_values])
        avg_confidence = np.mean([a.avg_confidence for a in analysis_values])
        avg_path_length = np.mean([a.path_length for a in analysis_values])
        avg_speed = np.mean([a.avg_speed for a in analysis_values])
        
        # Track quality metrics
        good_tracks = [a for a in analysis_values if a.avg_confidence >= 0.7 and a.lifetime >= 10]
        track_quality = len(good_tracks) / len(analysis_values) if analysis_values else 0
        
        stats = {
            'total_tracks_created': self.total_tracks_created,
            'total_tracks_removed': self.total_tracks_removed,
            'current_active_tracks': len(self.tracks),
            'confirmed_tracks': len(self.confirmed_tracks),
            'unique_tracks': len(self.track_history),
            'avg_track_lifetime': avg_lifetime,
            'avg_track_confidence': avg_confidence,
            'avg_path_length': avg_path_length,
            'avg_speed': avg_speed,
            'track_quality_ratio': track_quality,
            'analysis_cache_size': len(self.analysis_cache)
        }
        
        return stats
    
    def get_temporal_analysis(self) -> Dict[str, Any]:
        """Get temporal analysis of tracking performance."""
        if not self.temporal_windows:
            return {}
        
        temporal_stats = {}
        
        # Analyze each track's temporal window
        for track_id, window in self.temporal_windows.items():
            if len(window) < 2:
                continue
            
            # Calculate temporal metrics
            confidences = [t.confidence for t in window]
            positions = [(t.bbox[0], t.bbox[1]) for t in window]
            
            temporal_stats[track_id] = {
                'window_size': len(window),
                'confidence_trend': self._calculate_trend(confidences),
                'position_stability': self._calculate_position_stability(positions),
                'recent_lifetime': len(window)
            }
        
        return temporal_stats
    
    def _calculate_trend(self, values: List[float]) -> float:
        """Calculate trend of a time series."""
        if len(values) < 2:
            return 0.0
        
        # Simple linear trend calculation
        x = np.arange(len(values))
        y = np.array(values)
        
        if len(x) != len(y):
            return 0.0
        
        # Calculate slope of linear regression
        n = len(x)
        slope = (n * np.sum(x * y) - np.sum(x) * np.sum(y)) / (n * np.sum(x**2) - np.sum(x)**2)
        
        return slope
    
    def _calculate_position_stability(self, positions: List[Tuple[float, float]]) -> float:
        """Calculate position stability of a track."""
        if len(positions) < 2:
            return 0.0
        
        # Calculate standard deviation of positions
        x_coords = [p[0] for p in positions]
        y_coords = [p[1] for p in positions]
        
        x_std = np.std(x_coords)
        y_std = np.std(y_coords)
        
        return np.sqrt(x_std**2 + y_std**2)
    
    def cleanup_lost_tracks(self, max_age: Optional[int] = None) -> int:
        """
        Clean up tracks that have been lost for too long.
        
        Args:
            max_age: Maximum age for lost tracks (uses config if None)
            
        Returns:
            Number of tracks removed
        """
        max_age = max_age or self.config.temporal_window_size
        
        removed_count = 0
        tracks_to_remove = []
        
        for track_id, track in self.tracks.items():
            if track.lost > max_age:
                tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            if track_id in self.tracks:
                del self.tracks[track_id]
                self.total_tracks_removed += 1
                removed_count += 1
        
        logger.info(f"Cleaned up {removed_count} lost tracks")
        return removed_count
    
    def reset(self) -> None:
        """Reset track manager state."""
        self.tracks.clear()
        self.track_history.clear()
        self.analysis_cache.clear()
        self.confirmed_tracks.clear()
        self.temporal_windows.clear()
        self.total_tracks_created = 0
        self.total_tracks_removed = 0
        
        logger.info("Reset track manager")
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        self.reset()
        logger.info("Track manager cleanup completed")


class ShrimpCounter:
    """Shrimp counter based on track analysis."""
    
    def __init__(self, config: Optional[TrackManagerConfig] = None):
        self.track_manager = TrackManager(config)
        self.counting_history: List[Dict[str, int]] = []
    
    def count_shrimp(
        self,
        tracks: List[Track],
        frame_id: int
    ) -> Dict[str, Any]:
        """
        Count shrimp based on current tracks.
        
        Args:
            tracks: List of current tracks
            frame_id: Current frame ID
            
        Returns:
            Counting results with confidence
        """
        # Update track manager
        update_stats = self.track_manager.update_tracks(tracks, frame_id)
        
        # Get shrimp counts
        counts = self.track_manager.get_shrimp_count()
        
        # Get track statistics
        track_stats = self.track_manager.get_track_statistics()
        
        # Calculate counting confidence
        counting_confidence = self._calculate_counting_confidence(track_stats)
        
        # Store in history
        counting_result = {
            'frame_id': frame_id,
            'counts': counts,
            'confidence': counting_confidence,
            'track_stats': track_stats,
            'update_stats': update_stats
        }
        
        self.counting_history.append(counting_result)
        
        return counting_result
    
    def _calculate_counting_confidence(self, track_stats: Dict[str, Any]) -> float:
        """Calculate confidence in shrimp counting."""
        if not track_stats:
            return 0.0
        
        # Factors affecting counting confidence
        track_quality = track_stats.get('track_quality_ratio', 0.0)
        active_tracks = track_stats.get('current_active_tracks', 0)
        confirmed_tracks = track_stats.get('confirmed_tracks', 0)
        avg_lifetime = track_stats.get('avg_track_lifetime', 0)
        
        # Confidence calculation
        quality_factor = track_quality
        stability_factor = min(1.0, avg_lifetime / 20.0)  # Normalize to 0-1
        confirmation_factor = confirmed_tracks / max(active_tracks, 1)  # Ratio of confirmed to active
        
        # Weighted combination
        confidence = (
            0.5 * quality_factor +
            0.3 * stability_factor +
            0.2 * confirmation_factor
        )
        
        return min(1.0, max(0.0, confidence))
    
    def get_temporal_counting_analysis(self) -> Dict[str, Any]:
        """Get temporal analysis of counting results."""
        if not self.counting_history:
            return {}
        
        # Extract counting history
        frame_ids = [result['frame_id'] for result in self.counting_history]
        counts = [result['counts']['best_estimate'] for result in self.counting_history]
        confidences = [result['confidence'] for result in self.counting_history]
        
        # Calculate temporal statistics
        count_trend = self._calculate_trend(counts)
        confidence_trend = self._calculate_trend(confidences)
        
        # Counting stability
        count_std = np.std(counts) if counts else 0.0
        confidence_avg = np.mean(confidences) if confidences else 0.0
        
        analysis = {
            'total_frames': len(self.counting_history),
            'count_trend': count_trend,
            'confidence_trend': confidence_trend,
            'count_std': count_std,
            'avg_confidence': confidence_avg,
            'max_count': max(counts) if counts else 0,
            'min_count': min(counts) if counts else 0,
            'final_count': counts[-1] if counts else 0
        }
        
        return analysis
    
    def cleanup(self) -> None:
        """Cleanup resources."""
        self.track_manager.cleanup()
        self.counting_history.clear()
        logger.info("Shrimp counter cleanup completed")


def create_track_manager(config: Optional[TrackManagerConfig] = None) -> TrackManager:
    """
    Factory function to create a track manager.
    
    Args:
        config: Track management configuration
        
    Returns:
        TrackManager instance
    """
    return TrackManager(config)


def create_shrimp_counter(config: Optional[TrackManagerConfig] = None) -> ShrimpCounter:
    """
    Factory function to create a shrimp counter.
    
    Args:
        config: Track management configuration
        
    Returns:
        ShrimpCounter instance
    """
    return ShrimpCounter(config)