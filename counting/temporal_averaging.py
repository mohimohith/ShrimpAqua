"""
Temporal Averaging Module for Shrimp Counting.

This module provides functionality to stabilize shrimp counts across multiple frames
using temporal averaging techniques. It helps mitigate detection model inconsistencies
and provides more reliable final counts through moving averages and median calculations.
"""

import logging
import statistics
from typing import List, Optional, Union, Dict, Any
from dataclasses import dataclass
from collections import deque
import time

from core.logging import get_logger
from core.config import config
from core.constants import DetectionStatus

logger = get_logger(__name__)


@dataclass
class TemporalAveragingConfig:
    """Configuration for temporal averaging."""
    # Window size for moving average calculation
    averaging_window_size: int = 10
    
    # Method for final count calculation: 'average' or 'median'
    averaging_method: str = 'median'
    
    # Minimum number of frames required before calculating average
    minimum_frames_for_averaging: int = 3
    
    # Whether to enable outlier detection and removal
    enable_outlier_detection: bool = True
    
    # Outlier detection threshold (in standard deviations)
    outlier_threshold: float = 2.0
    
    # Whether to log individual frame counts
    enable_frame_logging: bool = True


class TemporalAverager:
    """
    Temporal averager for stabilizing shrimp counts across frames.
    
    Features:
    - Moving average calculation with configurable window
    - Median count estimation for robustness
    - Outlier detection and removal
    - Configurable averaging methods (average vs median)
    - Comprehensive logging and statistics
    """
    
    def __init__(self, config: Optional[TemporalAveragingConfig] = None):
        """
        Initialize the temporal averager.
        
        Args:
            config: Configuration for temporal averaging
        """
        self.config = config or TemporalAveragingConfig()
        
        # Frame count storage
        self.frame_counts: deque = deque(maxlen=self.config.averaging_window_size)
        self.frame_timestamps: deque = deque(maxlen=self.config.averaging_window_size)
        
        # Statistics
        self.stats = {
            'total_frames_processed': 0,
            'frames_in_window': 0,
            'min_count': float('inf'),
            'max_count': float('-inf'),
            'average_count': 0.0,
            'median_count': 0.0,
            'outliers_removed': 0,
            'processing_time': 0.0
        }
        
        # Validation
        if self.config.averaging_method not in ['average', 'median']:
            raise ValueError(f"Invalid averaging method: {self.config.averaging_method}")
        
        logger.info(
            f"TemporalAverager initialized with config: "
            f"window_size={self.config.averaging_window_size}, "
            f"method={self.config.averaging_method}, "
            f"min_frames={self.config.minimum_frames_for_averaging}, "
            f"outlier_detection={self.config.enable_outlier_detection}"
        )
    
    def add_frame_count(self, count: Union[int, float]) -> Dict[str, Any]:
        """
        Add a frame count to the temporal averaging buffer.
        
        Args:
            count: Shrimp count from current frame
            
        Returns:
            Dictionary containing processing results and statistics
        """
        start_time = time.time()
        
        try:
            # Validate input
            if not isinstance(count, (int, float)) or count < 0:
                raise ValueError(f"Invalid count value: {count}")
            
            # Convert to float for consistency
            count = float(count)
            
            # Update statistics
            self.stats['total_frames_processed'] += 1
            self.stats['min_count'] = min(self.stats['min_count'], count)
            self.stats['max_count'] = max(self.stats['max_count'], count)
            
            # Add to buffer
            self.frame_counts.append(count)
            self.frame_timestamps.append(time.time())
            
            # Log frame count if enabled
            if self.config.enable_frame_logging:
                logger.debug(f"Frame {self.stats['total_frames_processed']}: count={count}")
            
            # Calculate processing time
            processing_time = time.time() - start_time
            self.stats['processing_time'] += processing_time
            
            return {
                'success': True,
                'frame_number': self.stats['total_frames_processed'],
                'count_added': count,
                'frames_in_buffer': len(self.frame_counts),
                'processing_time': processing_time
            }
            
        except Exception as e:
            logger.error(f"Error adding frame count {count}: {e}")
            return {
                'success': False,
                'error': str(e),
                'frame_number': self.stats['total_frames_processed'],
                'count_added': count,
                'processing_time': time.time() - start_time
            }
    
    def get_average_count(self) -> Optional[float]:
        """
        Calculate the moving average count across the current window.
        
        Returns:
            Moving average count, or None if insufficient data
        """
        if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
            logger.debug(
                f"Insufficient frames for averaging: {len(self.frame_counts)} "
                f"< {self.config.minimum_frames_for_averaging}"
            )
            return None
        
        try:
            # Get counts for averaging
            counts_for_averaging = self._get_counts_for_averaging()
            
            if not counts_for_averaging:
                return None
            
            # Calculate average
            average = sum(counts_for_averaging) / len(counts_for_averaging)
            
            # Update statistics
            self.stats['average_count'] = average
            
            logger.debug(f"Calculated average count: {average:.2f}")
            return average
            
        except Exception as e:
            logger.error(f"Error calculating average count: {e}")
            return None
    
    def get_median_count(self) -> Optional[float]:
        """
        Calculate the median count across the current window.
        
        Returns:
            Median count, or None if insufficient data
        """
        if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
            logger.debug(
                f"Insufficient frames for median: {len(self.frame_counts)} "
                f"< {self.config.minimum_frames_for_averaging}"
            )
            return None
        
        try:
            # Get counts for median calculation
            counts_for_median = self._get_counts_for_averaging()
            
            if not counts_for_median:
                return None
            
            # Calculate median
            median = statistics.median(counts_for_median)
            
            # Update statistics
            self.stats['median_count'] = median
            
            logger.debug(f"Calculated median count: {median:.2f}")
            return median
            
        except Exception as e:
            logger.error(f"Error calculating median count: {e}")
            return None
    
    def get_stabilized_count(self) -> Optional[float]:
        """
        Get the stabilized count using the configured averaging method.
        
        Returns:
            Stabilized count based on configured method, or None if insufficient data
        """
        if self.config.averaging_method == 'average':
            return self.get_average_count()
        elif self.config.averaging_method == 'median':
            return self.get_median_count()
        else:
            logger.error(f"Unknown averaging method: {self.config.averaging_method}")
            return None
    
    def _get_counts_for_averaging(self) -> List[float]:
        """
        Get counts for averaging, with optional outlier detection.
        
        Returns:
            List of counts to use for averaging
        """
        if not self.frame_counts:
            return []
        
        counts = list(self.frame_counts)
        
        # Apply outlier detection if enabled
        if self.config.enable_outlier_detection and len(counts) >= 3:
            counts = self._remove_outliers(counts)
        
        return counts
    
    def _remove_outliers(self, counts: List[float]) -> List[float]:
        """
        Remove outliers from the count list using standard deviation method.
        
        Args:
            counts: List of counts
            
        Returns:
            List of counts with outliers removed
        """
        if len(counts) < 3:
            return counts
        
        try:
            mean = statistics.mean(counts)
            stdev = statistics.stdev(counts) if len(counts) > 1 else 0
            
            # Filter out outliers
            threshold = self.config.outlier_threshold * stdev
            filtered_counts = [
                count for count in counts
                if abs(count - mean) <= threshold
            ]
            
            # If we removed too many counts, keep original
            if len(filtered_counts) < max(3, len(counts) // 2):
                logger.debug("Outlier removal would remove too many counts, keeping original")
                return counts
            
            removed_count = len(counts) - len(filtered_counts)
            if removed_count > 0:
                self.stats['outliers_removed'] += removed_count
                logger.debug(f"Removed {removed_count} outliers from {len(counts)} counts")
            
            return filtered_counts
            
        except statistics.StatisticsError:
            # If we can't calculate statistics, return original counts
            return counts
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get comprehensive statistics about the temporal averaging process.
        
        Returns:
            Dictionary containing all statistics
        """
        stats = self.stats.copy()
        
        # Add current window information
        stats.update({
            'current_window_size': len(self.frame_counts),
            'configured_window_size': self.config.averaging_window_size,
            'current_average': self.get_average_count(),
            'current_median': self.get_median_count(),
            'stabilized_count': self.get_stabilized_count(),
            'data_quality': self._assess_data_quality()
        })
        
        return stats
    
    def _assess_data_quality(self) -> str:
        """
        Assess the quality of the current data.
        
        Returns:
            Quality assessment string
        """
        if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
            return "insufficient_data"
        
        if len(self.frame_counts) < self.config.averaging_window_size:
            return "partial_window"
        
        # Calculate coefficient of variation
        try:
            counts = list(self.frame_counts)
            mean = statistics.mean(counts)
            if mean == 0:
                return "zero_mean"
            
            cv = statistics.stdev(counts) / mean if len(counts) > 1 else 0
            
            if cv < 0.05:  # Less than 5% variation
                return "excellent"
            elif cv < 0.10:  # Less than 10% variation
                return "good"
            elif cv < 0.20:  # Less than 20% variation
                return "fair"
            else:
                return "poor"
                
        except statistics.StatisticsError:
            return "error"
    
    def reset(self) -> None:
        """Reset the temporal averager to initial state."""
        self.frame_counts.clear()
        self.frame_timestamps.clear()
        
        # Reset statistics
        for key in self.stats:
            if key != 'processing_time':  # Keep cumulative processing time
                self.stats[key] = 0
        self.stats['min_count'] = float('inf')
        self.stats['max_count'] = float('-inf')
        
        logger.info("TemporalAverager reset to initial state")
    
    def cleanup(self) -> None:
        """Clean up resources."""
        self.reset()
        logger.info("TemporalAverager cleanup completed")
    
    def get_frame_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get the history of frame counts.
        
        Args:
            limit: Maximum number of frames to return (None for all)
            
        Returns:
            List of frame count history
        """
        history = []
        counts_list = list(self.frame_counts)
        timestamps_list = list(self.frame_timestamps)
        
        start_idx = max(0, len(counts_list) - (limit or len(counts_list)))
        
        for i in range(start_idx, len(counts_list)):
            history.append({
                'frame_index': i,
                'count': counts_list[i],
                'timestamp': timestamps_list[i],
                'relative_time': timestamps_list[i] - timestamps_list[0] if timestamps_list else 0
            })
        
        return history
    
    def set_config(self, config: TemporalAveragingConfig) -> None:
        """
        Update configuration dynamically.
        
        Args:
            config: New configuration
        """
        old_config = self.config
        self.config = config
        
        # Validate new configuration
        if self.config.averaging_method not in ['average', 'median']:
            raise ValueError(f"Invalid averaging method: {self.config.averaging_method}")
        
        # Update buffer size if changed
        if old_config.averaging_window_size != self.config.averaging_window_size:
            # Create new buffer with new size
            old_counts = list(self.frame_counts)
            old_timestamps = list(self.frame_timestamps)
            
            self.frame_counts = deque(old_counts, maxlen=self.config.averaging_window_size)
            self.frame_timestamps = deque(old_timestamps, maxlen=self.config.averaging_window_size)
        
        logger.info(
            f"Updated temporal averaging config: "
            f"window_size={config.averaging_window_size}, "
            f"method={config.averaging_method}, "
            f"min_frames={config.minimum_frames_for_averaging}"
        )
    
    def get_convergence_status(self) -> Dict[str, Any]:
        """
        Get convergence status of the temporal averaging.
        
        Returns:
            Dictionary with convergence information
        """
        if len(self.frame_counts) < self.config.minimum_frames_for_averaging:
            return {
                'converged': False,
                'reason': 'insufficient_data',
                'frames_needed': self.config.minimum_frames_for_averaging - len(self.frame_counts)
            }
        
        try:
            counts = list(self.frame_counts)
            if len(counts) < 2:
                return {'converged': False, 'reason': 'insufficient_variance_analysis'}
            
            # Calculate recent trend
            recent_counts = counts[-5:] if len(counts) >= 5 else counts
            if len(recent_counts) < 2:
                return {'converged': False, 'reason': 'insufficient_recent_data'}
            
            # Check if recent counts are stable
            recent_mean = statistics.mean(recent_counts)
            recent_stdev = statistics.stdev(recent_counts) if len(recent_counts) > 1 else 0
            
            # Convergence criteria
            cv_threshold = 0.05  # 5% coefficient of variation
            stability_threshold = 2  # Number of stable frames needed
            
            if recent_stdev / recent_mean < cv_threshold:
                return {
                    'converged': True,
                    'stability_score': 1.0 - (recent_stdev / recent_mean),
                    'recent_average': recent_mean,
                    'recent_variance': recent_stdev
                }
            else:
                return {
                    'converged': False,
                    'reason': 'high_variance',
                    'stability_score': 1.0 - (recent_stdev / recent_mean),
                    'recent_average': recent_mean,
                    'recent_variance': recent_stdev
                }
                
        except statistics.StatisticsError:
            return {'converged': False, 'reason': 'statistics_error'}


def create_temporal_averager_from_config(config_dict: Dict[str, Any]) -> TemporalAverager:
    """
    Create temporal averager from configuration dictionary.
    
    Args:
        config_dict: Configuration dictionary
        
    Returns:
        Configured TemporalAverager instance
    """
    temporal_config = config_dict.get('temporal_averaging', {})
    
    config = TemporalAveragingConfig(
        averaging_window_size=temporal_config.get('averaging_window_size', 10),
        averaging_method=temporal_config.get('averaging_method', 'median'),
        minimum_frames_for_averaging=temporal_config.get('minimum_frames_for_averaging', 3),
        enable_outlier_detection=temporal_config.get('enable_outlier_detection', True),
        outlier_threshold=temporal_config.get('outlier_threshold', 2.0),
        enable_frame_logging=temporal_config.get('enable_frame_logging', True)
    )
    
    return TemporalAverager(config)


def calculate_temporal_average(
    frame_counts: List[Union[int, float]],
    averaging_method: str = 'median',
    window_size: int = 10,
    minimum_frames: int = 3
) -> Optional[float]:
    """
    Convenience function for calculating temporal average.
    
    Args:
        frame_counts: List of frame counts
        averaging_method: Method to use ('average' or 'median')
        window_size: Size of averaging window
        minimum_frames: Minimum frames required for calculation
        
    Returns:
        Temporal average/median count
    """
    averager = TemporalAverager(
        config=TemporalAveragingConfig(
            averaging_window_size=window_size,
            averaging_method=averaging_method,
            minimum_frames_for_averaging=minimum_frames,
            enable_outlier_detection=True
        )
    )
    
    # Add all frame counts
    for count in frame_counts:
        averager.add_frame_count(count)
    
    # Get stabilized count
    return averager.get_stabilized_count()


def stabilize_shrimp_count(
    frame_counts: List[Union[int, float]],
    config: Optional[TemporalAveragingConfig] = None
) -> Dict[str, Any]:
    """
    Stabilize shrimp count using temporal averaging.
    
    Args:
        frame_counts: List of frame counts
        config: Configuration for temporal averaging
        
    Returns:
        Dictionary containing stabilized count and statistics
    """
    averager = TemporalAverager(config)
    
    # Add all frame counts
    for count in frame_counts:
        averager.add_frame_count(count)
    
    # Get results
    stabilized_count = averager.get_stabilized_count()
    statistics = averager.get_statistics()
    convergence = averager.get_convergence_status()
    
    return {
        'stabilized_count': stabilized_count,
        'statistics': statistics,
        'convergence': convergence,
        'success': stabilized_count is not None
    }