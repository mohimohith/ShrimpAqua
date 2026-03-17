"""
Performance monitoring tools for the shrimp counting system.

This module provides tools for monitoring system performance,
resource usage, and processing metrics.
"""

import os
import time
import psutil
import logging
import threading
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union
from pathlib import Path
import json
import statistics

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus

logger = get_logger(__name__)


class PerformanceMonitor:
    """Tool for monitoring system performance and resource usage."""
    
    def __init__(self):
        self.monitoring = False
        self.monitor_thread = None
        self.metrics_history = []
        self.current_metrics = {}
        
        # Performance thresholds
        self.cpu_threshold = 80.0  # CPU usage percentage
        self.memory_threshold = 80.0  # Memory usage percentage
        self.disk_threshold = 90.0  # Disk usage percentage
        
        logger.info("Initialized performance monitor")
    
    def start_monitoring(self, interval: float = 5.0) -> bool:
        """
        Start performance monitoring.
        
        Args:
            interval: Monitoring interval in seconds
            
        Returns:
            True if monitoring started successfully, False otherwise
        """
        try:
            if self.monitoring:
                logger.warning("Performance monitoring is already running")
                return False
            
            self.monitoring = True
            self.monitor_thread = threading.Thread(
                target=self._monitoring_loop,
                args=(interval,),
                daemon=True,
                name="PerformanceMonitor"
            )
            self.monitor_thread.start()
            
            logger.info(f"Started performance monitoring with {interval}s interval")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start performance monitoring: {e}")
            return False
    
    def stop_monitoring(self) -> bool:
        """
        Stop performance monitoring.
        
        Returns:
            True if monitoring stopped successfully, False otherwise
        """
        try:
            if not self.monitoring:
                logger.warning("Performance monitoring is not running")
                return False
            
            self.monitoring = False
            if self.monitor_thread and self.monitor_thread.is_alive():
                self.monitor_thread.join(timeout=5.0)
            
            logger.info("Stopped performance monitoring")
            return True
            
        except Exception as e:
            logger.error(f"Failed to stop performance monitoring: {e}")
            return False
    
    def _monitoring_loop(self, interval: float) -> None:
        """Main monitoring loop."""
        while self.monitoring:
            try:
                # Collect metrics
                metrics = self._collect_metrics()
                self.current_metrics = metrics
                self.metrics_history.append(metrics)
                
                # Check thresholds
                self._check_thresholds(metrics)
                
                # Limit history size
                if len(self.metrics_history) > 1000:
                    self.metrics_history.pop(0)
                
                # Sleep until next interval
                time.sleep(interval)
                
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                time.sleep(interval)
    
    def _collect_metrics(self) -> Dict[str, Any]:
        """Collect current system metrics."""
        try:
            # CPU metrics
            cpu_percent = psutil.cpu_percent(interval=1)
            cpu_count = psutil.cpu_count()
            cpu_freq = psutil.cpu_freq()
            
            # Memory metrics
            memory = psutil.virtual_memory()
            swap = psutil.swap_memory()
            
            # Disk metrics
            disk = psutil.disk_usage('/')
            
            # Network metrics
            network = psutil.net_io_counters()
            
            # Process metrics
            process = psutil.Process()
            process_memory = process.memory_info()
            
            # Timestamp
            timestamp = datetime.utcnow()
            
            metrics = {
                'timestamp': timestamp.isoformat(),
                'cpu': {
                    'percent': cpu_percent,
                    'count': cpu_count,
                    'frequency': {
                        'current': cpu_freq.current if cpu_freq else 0,
                        'min': cpu_freq.min if cpu_freq else 0,
                        'max': cpu_freq.max if cpu_freq else 0
                    }
                },
                'memory': {
                    'total': memory.total,
                    'available': memory.available,
                    'percent': memory.percent,
                    'used': memory.used,
                    'free': memory.free,
                    'buffers': getattr(memory, 'buffers', 0),
                    'cached': getattr(memory, 'cached', 0)
                },
                'swap': {
                    'total': swap.total,
                    'used': swap.used,
                    'free': swap.free,
                    'percent': swap.percent
                },
                'disk': {
                    'total': disk.total,
                    'used': disk.used,
                    'free': disk.free,
                    'percent': (disk.used / disk.total) * 100 if disk.total > 0 else 0
                },
                'network': {
                    'bytes_sent': network.bytes_sent,
                    'bytes_recv': network.bytes_recv,
                    'packets_sent': network.packets_sent,
                    'packets_recv': network.packets_recv
                },
                'process': {
                    'memory_rss': process_memory.rss,
                    'memory_vms': process_memory.vms,
                    'cpu_percent': process.cpu_percent()
                }
            }
            
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to collect metrics: {e}")
            return {}
    
    def _check_thresholds(self, metrics: Dict[str, Any]) -> None:
        """Check if metrics exceed thresholds."""
        try:
            # Check CPU threshold
            if metrics.get('cpu', {}).get('percent', 0) > self.cpu_threshold:
                logger.warning(f"CPU usage threshold exceeded: {metrics['cpu']['percent']:.1f}%")
            
            # Check memory threshold
            if metrics.get('memory', {}).get('percent', 0) > self.memory_threshold:
                logger.warning(f"Memory usage threshold exceeded: {metrics['memory']['percent']:.1f}%")
            
            # Check disk threshold
            if metrics.get('disk', {}).get('percent', 0) > self.disk_threshold:
                logger.warning(f"Disk usage threshold exceeded: {metrics['disk']['percent']:.1f}%")
            
        except Exception as e:
            logger.error(f"Failed to check thresholds: {e}")
    
    def get_current_metrics(self) -> Dict[str, Any]:
        """
        Get current system metrics.
        
        Returns:
            Current metrics
        """
        try:
            return self._collect_metrics()
        except Exception as e:
            logger.error(f"Failed to get current metrics: {e}")
            return {}
    
    def get_metrics_history(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Get metrics history.
        
        Args:
            limit: Maximum number of records to return (optional)
            
        Returns:
            Metrics history
        """
        try:
            if limit:
                return self.metrics_history[-limit:]
            return self.metrics_history.copy()
        except Exception as e:
            logger.error(f"Failed to get metrics history: {e}")
            return []
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """
        Get performance summary from history.
        
        Returns:
            Performance summary
        """
        try:
            if not self.metrics_history:
                return {}
            
            # Calculate statistics
            cpu_values = [m['cpu']['percent'] for m in self.metrics_history if 'cpu' in m]
            memory_values = [m['memory']['percent'] for m in self.metrics_history if 'memory' in m]
            disk_values = [m['disk']['percent'] for m in self.metrics_history if 'disk' in m]
            
            summary = {
                'history_size': len(self.metrics_history),
                'time_range': {
                    'start': self.metrics_history[0]['timestamp'] if self.metrics_history else None,
                    'end': self.metrics_history[-1]['timestamp'] if self.metrics_history else None
                },
                'cpu': {
                    'avg': statistics.mean(cpu_values) if cpu_values else 0,
                    'max': max(cpu_values) if cpu_values else 0,
                    'min': min(cpu_values) if cpu_values else 0,
                    'current': self.current_metrics.get('cpu', {}).get('percent', 0)
                },
                'memory': {
                    'avg': statistics.mean(memory_values) if memory_values else 0,
                    'max': max(memory_values) if memory_values else 0,
                    'min': min(memory_values) if memory_values else 0,
                    'current': self.current_metrics.get('memory', {}).get('percent', 0)
                },
                'disk': {
                    'avg': statistics.mean(disk_values) if disk_values else 0,
                    'max': max(disk_values) if disk_values else 0,
                    'min': min(disk_values) if disk_values else 0,
                    'current': self.current_metrics.get('disk', {}).get('percent', 0)
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to get performance summary: {e}")
            return {}
    
    def save_metrics_to_file(self, file_path: Union[str, Path]) -> bool:
        """
        Save metrics history to file.
        
        Args:
            file_path: Path to output file
            
        Returns:
            True if save successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            file_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(file_path, 'w') as f:
                json.dump(self.metrics_history, f, indent=2)
            
            logger.info(f"Saved {len(self.metrics_history)} metrics records to {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save metrics to {file_path}: {e}")
            return False
    
    def load_metrics_from_file(self, file_path: Union[str, Path]) -> bool:
        """
        Load metrics history from file.
        
        Args:
            file_path: Path to input file
            
        Returns:
            True if load successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                logger.warning(f"Metrics file not found: {file_path}")
                return False
            
            with open(file_path, 'r') as f:
                self.metrics_history = json.load(f)
            
            logger.info(f"Loaded {len(self.metrics_history)} metrics records from {file_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load metrics from {file_path}: {e}")
            return False
    
    def cleanup(self) -> None:
        """Cleanup monitor resources."""
        self.stop_monitoring()
        self.metrics_history.clear()
        self.current_metrics.clear()
        logger.info("Performance monitor cleanup completed")


class JobPerformanceTracker:
    """Tool for tracking job-specific performance metrics."""
    
    def __init__(self):
        self.job_metrics = {}
        self.active_jobs = set()
        
        logger.info("Initialized job performance tracker")
    
    def start_job_tracking(self, job_id: str) -> bool:
        """
        Start tracking performance for a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if tracking started successfully, False otherwise
        """
        try:
            if job_id in self.active_jobs:
                logger.warning(f"Job {job_id} is already being tracked")
                return False
            
            self.active_jobs.add(job_id)
            self.job_metrics[job_id] = {
                'job_id': job_id,
                'start_time': datetime.utcnow(),
                'end_time': None,
                'metrics': [],
                'status': 'running'
            }
            
            logger.info(f"Started tracking job {job_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start job tracking for {job_id}: {e}")
            return False
    
    def stop_job_tracking(self, job_id: str) -> bool:
        """
        Stop tracking performance for a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            True if tracking stopped successfully, False otherwise
        """
        try:
            if job_id not in self.active_jobs:
                logger.warning(f"Job {job_id} is not being tracked")
                return False
            
            self.active_jobs.discard(job_id)
            self.job_metrics[job_id]['end_time'] = datetime.utcnow()
            self.job_metrics[job_id]['status'] = 'completed'
            
            logger.info(f"Stopped tracking job {job_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to stop job tracking for {job_id}: {e}")
            return False
    
    def record_job_metric(self, job_id: str, metric_type: str, value: Any) -> bool:
        """
        Record a performance metric for a job.
        
        Args:
            job_id: Job ID
            metric_type: Type of metric
            value: Metric value
            
        Returns:
            True if metric recorded successfully, False otherwise
        """
        try:
            if job_id not in self.job_metrics:
                logger.warning(f"Job {job_id} is not being tracked")
                return False
            
            metric = {
                'timestamp': datetime.utcnow().isoformat(),
                'type': metric_type,
                'value': value
            }
            
            self.job_metrics[job_id]['metrics'].append(metric)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to record metric for job {job_id}: {e}")
            return False
    
    def get_job_metrics(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get performance metrics for a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            Job metrics or None if not found
        """
        try:
            return self.job_metrics.get(job_id)
        except Exception as e:
            logger.error(f"Failed to get job metrics for {job_id}: {e}")
            return None
    
    def get_job_performance_summary(self, job_id: str) -> Optional[Dict[str, Any]]:
        """
        Get performance summary for a job.
        
        Args:
            job_id: Job ID
            
        Returns:
            Performance summary or None if not found
        """
        try:
            job_data = self.job_metrics.get(job_id)
            if not job_data:
                return None
            
            metrics = job_data['metrics']
            
            # Calculate processing time
            start_time = datetime.fromisoformat(job_data['start_time'])
            end_time = datetime.fromisoformat(job_data['end_time']) if job_data['end_time'] else datetime.utcnow()
            processing_time = (end_time - start_time).total_seconds()
            
            # Extract metric values by type
            cpu_metrics = [m['value'] for m in metrics if m['type'] == 'cpu']
            memory_metrics = [m['value'] for m in metrics if m['type'] == 'memory']
            frame_metrics = [m['value'] for m in metrics if m['type'] == 'frames_processed']
            
            summary = {
                'job_id': job_id,
                'status': job_data['status'],
                'processing_time': processing_time,
                'start_time': job_data['start_time'],
                'end_time': job_data['end_time'],
                'total_metrics': len(metrics),
                'performance': {
                    'cpu': {
                        'avg': statistics.mean(cpu_metrics) if cpu_metrics else 0,
                        'max': max(cpu_metrics) if cpu_metrics else 0,
                        'min': min(cpu_metrics) if cpu_metrics else 0
                    },
                    'memory': {
                        'avg': statistics.mean(memory_metrics) if memory_metrics else 0,
                        'max': max(memory_metrics) if memory_metrics else 0,
                        'min': min(memory_metrics) if memory_metrics else 0
                    },
                    'frames': {
                        'total': sum(frame_metrics) if frame_metrics else 0,
                        'avg_per_second': statistics.mean(frame_metrics) if frame_metrics else 0
                    }
                }
            }
            
            return summary
            
        except Exception as e:
            logger.error(f"Failed to get job performance summary for {job_id}: {e}")
            return None
    
    def cleanup(self) -> None:
        """Cleanup tracker resources."""
        self.active_jobs.clear()
        self.job_metrics.clear()
        logger.info("Job performance tracker cleanup completed")


class PerformanceMonitorManager:
    """High-level performance monitor manager."""
    
    def __init__(self):
        self.system_monitor = PerformanceMonitor()
        self.job_tracker = JobPerformanceTracker()
        
        logger.info("Initialized performance monitor manager")
    
    def start_system_monitoring(self, interval: float = 5.0) -> bool:
        """
        Start system performance monitoring.
        
        Args:
            interval: Monitoring interval in seconds
            
        Returns:
            True if monitoring started successfully, False otherwise
        """
        return self.system_monitor.start_monitoring(interval)
    
    def stop_system_monitoring(self) -> bool:
        """
        Stop system performance monitoring.
        
        Returns:
            True if monitoring stopped successfully, False otherwise
        """
        return self.system_monitor.stop_monitoring()
    
    def get_system_performance_report(self) -> Dict[str, Any]:
        """
        Get comprehensive system performance report.
        
        Returns:
            Performance report
        """
        try:
            report = {
                'timestamp': datetime.utcnow().isoformat(),
                'current_metrics': self.system_monitor.get_current_metrics(),
                'performance_summary': self.system_monitor.get_performance_summary(),
                'job_performance': {}
            }
            
            # Add job performance data
            for job_id in self.job_tracker.active_jobs:
                job_summary = self.job_tracker.get_job_performance_summary(job_id)
                if job_summary:
                    report['job_performance'][job_id] = job_summary
            
            return report
            
        except Exception as e:
            logger.error(f"Failed to generate system performance report: {e}")
            return {}
    
    def cleanup(self) -> None:
        """Cleanup manager resources."""
        self.system_monitor.cleanup()
        self.job_tracker.cleanup()
        logger.info("Performance monitor manager cleanup completed")


def create_performance_monitor() -> PerformanceMonitor:
    """Factory function to create a performance monitor."""
    return PerformanceMonitor()


def create_job_performance_tracker() -> JobPerformanceTracker:
    """Factory function to create a job performance tracker."""
    return JobPerformanceTracker()


def create_performance_monitor_manager() -> PerformanceMonitorManager:
    """Factory function to create a performance monitor manager."""
    return PerformanceMonitorManager()