"""
Prometheus metrics monitoring for the shrimp counting service.

This module provides comprehensive metrics collection for monitoring
the shrimp counting service in production, including API performance,
video processing, model inference, and job queue metrics.
"""

import time
import logging
from typing import Optional, Dict, Any, Callable
from functools import wraps
from contextlib import contextmanager

try:
    from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry, generate_latest, CONTENT_TYPE_LATEST
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False
    logging.warning("Prometheus client not available - metrics collection disabled")

from core.logging import get_logger

logger = get_logger(__name__)


class PrometheusMetrics:
    """Prometheus metrics collection for shrimp counting service."""
    
    def __init__(self, registry: Optional['CollectorRegistry'] = None):
        """
        Initialize Prometheus metrics.
        
        Args:
            registry: Optional custom registry, uses default if None
        """
        if not PROMETHEUS_AVAILABLE:
            logger.warning("Prometheus client not available - metrics will not be collected")
            return
        
        self.registry = registry
        self._initialize_metrics()
        logger.info("Prometheus metrics initialized")
    
    def _initialize_metrics(self):
        """Initialize all Prometheus metrics."""
        # API metrics
        self.api_requests_total = Counter(
            'shrimp_api_requests_total',
            'Total number of API requests',
            ['method', 'endpoint', 'status_code'],
            registry=self.registry
        )
        
        self.api_request_duration = Histogram(
            'shrimp_api_request_duration_seconds',
            'API request duration in seconds',
            ['method', 'endpoint'],
            registry=self.registry
        )
        
        # Video processing metrics
        self.video_processing_duration = Histogram(
            'shrimp_video_processing_seconds',
            'Video processing duration in seconds',
            ['video_resolution', 'processing_stage'],
            registry=self.registry
        )
        
        self.video_processing_rate = Gauge(
            'shrimp_video_processing_rate_fps',
            'Video processing rate in frames per second',
            ['video_id'],
            registry=self.registry
        )
        
        # Model inference metrics
        self.inference_duration = Histogram(
            'shrimp_inference_latency_seconds',
            'Model inference latency in seconds',
            ['model_version', 'batch_size', 'device'],
            registry=self.registry
        )
        
        self.inference_requests_total = Counter(
            'shrimp_inference_requests_total',
            'Total number of inference requests',
            ['model_version', 'device'],
            registry=self.registry
        )
        
        self.inference_success_rate = Counter(
            'shrimp_inference_success_total',
            'Successful inference requests',
            ['model_version', 'device'],
            registry=self.registry
        )
        
        self.inference_error_rate = Counter(
            'shrimp_inference_errors_total',
            'Failed inference requests',
            ['model_version', 'device', 'error_type'],
            registry=self.registry
        )
        
        # Job queue metrics
        self.job_queue_length = Gauge(
            'shrimp_job_queue_length',
            'Current number of jobs in queue',
            ['queue_name'],
            registry=self.registry
        )
        
        self.job_processing_duration = Histogram(
            'shrimp_job_processing_seconds',
            'Job processing duration in seconds',
            ['job_type', 'status'],
            registry=self.registry
        )
        
        self.job_completion_rate = Counter(
            'shrimp_job_completions_total',
            'Total number of completed jobs',
            ['job_type', 'status'],
            registry=self.registry
        )
        
        # System resource metrics
        self.system_memory_usage = Gauge(
            'shrimp_system_memory_usage_bytes',
            'System memory usage in bytes',
            registry=self.registry
        )
        
        self.system_cpu_usage = Gauge(
            'shrimp_system_cpu_usage_percent',
            'System CPU usage percentage',
            registry=self.registry
        )
        
        # GPU metrics (when available)
        self.gpu_memory_usage = Gauge(
            'shrimp_gpu_memory_usage_bytes',
            'GPU memory usage in bytes',
            ['gpu_id'],
            registry=self.registry
        )
        
        self.gpu_utilization = Gauge(
            'shrimp_gpu_utilization_percent',
            'GPU utilization percentage',
            ['gpu_id'],
            registry=self.registry
        )
    
    def record_api_request(self, method: str, endpoint: str, status_code: int, duration: float):
        """
        Record an API request metric.
        
        Args:
            method: HTTP method (GET, POST, etc.)
            endpoint: API endpoint path
            status_code: HTTP status code
            duration: Request duration in seconds
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.api_requests_total.labels(
                method=method,
                endpoint=endpoint,
                status_code=status_code
            ).inc()
            
            self.api_request_duration.labels(
                method=method,
                endpoint=endpoint
            ).observe(duration)
        except Exception as e:
            logger.error(f"Failed to record API request metric: {e}")
    
    def record_video_processing(self, resolution: str, stage: str, duration: float, fps: Optional[float] = None, video_id: Optional[str] = None):
        """
        Record video processing metrics.
        
        Args:
            resolution: Video resolution (e.g., "1920x1080")
            stage: Processing stage (e.g., "frame_extraction", "preprocessing")
            duration: Processing duration in seconds
            fps: Frames per second (optional)
            video_id: Video identifier (optional)
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.video_processing_duration.labels(
                video_resolution=resolution,
                processing_stage=stage
            ).observe(duration)
            
            if fps is not None and video_id:
                self.video_processing_rate.labels(video_id=video_id).set(fps)
        except Exception as e:
            logger.error(f"Failed to record video processing metric: {e}")
    
    def record_inference(self, model_version: str, batch_size: int, device: str, duration: float, success: bool = True, error_type: Optional[str] = None):
        """
        Record model inference metrics.
        
        Args:
            model_version: Model version identifier
            batch_size: Batch size used for inference
            device: Device used for inference (cpu, cuda:0, etc.)
            duration: Inference duration in seconds
            success: Whether inference was successful
            error_type: Type of error if inference failed
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.inference_duration.labels(
                model_version=model_version,
                batch_size=batch_size,
                device=device
            ).observe(duration)
            
            self.inference_requests_total.labels(
                model_version=model_version,
                device=device
            ).inc()
            
            if success:
                self.inference_success_rate.labels(
                    model_version=model_version,
                    device=device
                ).inc()
            else:
                self.inference_error_rate.labels(
                    model_version=model_version,
                    device=device,
                    error_type=error_type or "unknown"
                ).inc()
        except Exception as e:
            logger.error(f"Failed to record inference metric: {e}")
    
    def update_job_queue_length(self, queue_name: str, length: int):
        """
        Update job queue length metric.
        
        Args:
            queue_name: Name of the job queue
            length: Current queue length
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.job_queue_length.labels(queue_name=queue_name).set(length)
        except Exception as e:
            logger.error(f"Failed to update job queue length metric: {e}")
    
    def record_job_completion(self, job_type: str, status: str, duration: float):
        """
        Record job completion metrics.
        
        Args:
            job_type: Type of job (e.g., "video_counting", "model_training")
            status: Job status (success, failed, cancelled)
            duration: Job processing duration in seconds
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.job_processing_duration.labels(
                job_type=job_type,
                status=status
            ).observe(duration)
            
            self.job_completion_rate.labels(
                job_type=job_type,
                status=status
            ).inc()
        except Exception as e:
            logger.error(f"Failed to record job completion metric: {e}")
    
    def update_system_metrics(self, memory_usage: float, cpu_usage: float):
        """
        Update system resource metrics.
        
        Args:
            memory_usage: Memory usage in bytes
            cpu_usage: CPU usage percentage
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.system_memory_usage.set(memory_usage)
            self.system_cpu_usage.set(cpu_usage)
        except Exception as e:
            logger.error(f"Failed to update system metrics: {e}")
    
    def update_gpu_metrics(self, gpu_id: str, memory_usage: float, utilization: float):
        """
        Update GPU metrics.
        
        Args:
            gpu_id: GPU identifier
            memory_usage: GPU memory usage in bytes
            utilization: GPU utilization percentage
        """
        if not PROMETHEUS_AVAILABLE:
            return
        
        try:
            self.gpu_memory_usage.labels(gpu_id=gpu_id).set(memory_usage)
            self.gpu_utilization.labels(gpu_id=gpu_id).set(utilization)
        except Exception as e:
            logger.error(f"Failed to update GPU metrics: {e}")
    
    def get_metrics(self) -> bytes:
        """
        Get current metrics in Prometheus format.
        
        Returns:
            Metrics data in Prometheus exposition format
        """
        if not PROMETHEUS_AVAILABLE:
            return b"# Prometheus metrics not available\n"
        
        try:
            return generate_latest(self.registry)
        except Exception as e:
            logger.error(f"Failed to generate metrics: {e}")
            return b"# Error generating metrics\n"
    
    def get_metrics_content_type(self) -> str:
        """Get the content type for metrics response."""
        return CONTENT_TYPE_LATEST


# Global metrics instance
metrics = PrometheusMetrics()


def track_api_request(endpoint_name: Optional[str] = None):
    """
    Decorator to track API request metrics.
    
    Args:
        endpoint_name: Optional custom endpoint name
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start_time = time.perf_counter()
            method = getattr(func, '__method__', 'UNKNOWN')
            endpoint = endpoint_name or getattr(func, '__endpoint__', func.__name__)
            
            try:
                result = func(*args, **kwargs)
                duration = time.perf_counter() - start_time
                
                # Try to extract status code from result
                status_code = getattr(result, 'status_code', 200) if hasattr(result, 'status_code') else 200
                
                metrics.record_api_request(method, endpoint, status_code, duration)
                return result
            except Exception as e:
                duration = time.perf_counter() - start_time
                status_code = getattr(e, 'status_code', 500) if hasattr(e, 'status_code') else 500
                metrics.record_api_request(method, endpoint, status_code, duration)
                raise
        return wrapper
    return decorator


@contextmanager
def track_video_processing(resolution: str, stage: str, video_id: Optional[str] = None):
    """
    Context manager to track video processing metrics.
    
    Args:
        resolution: Video resolution
        stage: Processing stage
        video_id: Optional video identifier
    """
    start_time = time.perf_counter()
    try:
        yield
        duration = time.perf_counter() - start_time
        metrics.record_video_processing(resolution, stage, duration, video_id=video_id)
    except Exception as e:
        duration = time.perf_counter() - start_time
        metrics.record_video_processing(resolution, stage, duration, video_id=video_id)
        raise


@contextmanager
def track_inference(model_version: str, batch_size: int, device: str):
    """
    Context manager to track model inference metrics.
    
    Args:
        model_version: Model version
        batch_size: Batch size
        device: Device used
    """
    start_time = time.perf_counter()
    try:
        yield
        duration = time.perf_counter() - start_time
        metrics.record_inference(model_version, batch_size, device, duration, success=True)
    except Exception as e:
        duration = time.perf_counter() - start_time
        error_type = type(e).__name__
        metrics.record_inference(model_version, batch_size, device, duration, success=False, error_type=error_type)
        raise


@contextmanager
def track_job_completion(job_type: str):
    """
    Context manager to track job completion metrics.
    
    Args:
        job_type: Type of job being tracked
    """
    start_time = time.perf_counter()
    try:
        yield
        duration = time.perf_counter() - start_time
        metrics.record_job_completion(job_type, "success", duration)
    except Exception as e:
        duration = time.perf_counter() - start_time
        status = "failed" if not isinstance(e, KeyboardInterrupt) else "cancelled"
        metrics.record_job_completion(job_type, status, duration)
        raise


def update_queue_metrics(queue_name: str, length: int):
    """
    Update queue length metrics.
    
    Args:
        queue_name: Name of the queue
        length: Current queue length
    """
    metrics.update_job_queue_length(queue_name, length)


def update_system_resource_metrics():
    """Update system resource metrics (memory and CPU)."""
    try:
        import psutil
        memory = psutil.Process().memory_info().rss
        cpu = psutil.cpu_percent()
        metrics.update_system_metrics(memory, cpu)
    except ImportError:
        logger.warning("psutil not available for system metrics")
    except Exception as e:
        logger.error(f"Failed to update system metrics: {e}")


def update_gpu_resource_metrics():
    """Update GPU resource metrics if available."""
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                gpu_id = f"cuda:{i}"
                memory_allocated = torch.cuda.memory_allocated(i)
                memory_cached = torch.cuda.memory_reserved(i)
                utilization = torch.cuda.utilization(i) if hasattr(torch.cuda, 'utilization') else 0
                
                total_memory = memory_allocated + memory_cached
                metrics.update_gpu_metrics(gpu_id, total_memory, utilization)
    except ImportError:
        logger.debug("PyTorch not available for GPU metrics")
    except Exception as e:
        logger.error(f"Failed to update GPU metrics: {e}")


def get_prometheus_metrics_handler():
    """
    Get a handler function for the /metrics endpoint.
    
    Returns:
        Function that returns metrics response
    """
    def metrics_handler():
        """Handler for /metrics endpoint."""
        from flask import Response
        
        metrics_data = metrics.get_metrics()
        content_type = metrics.get_metrics_content_type()
        
        return Response(metrics_data, mimetype=content_type)
    
    return metrics_handler


# Utility functions for common metric operations
def increment_counter(counter_name: str, labels: Dict[str, str]):
    """Increment a counter metric."""
    if not PROMETHEUS_AVAILABLE:
        return
    
    try:
        # This is a generic counter increment function
        # In practice, you'd use the specific counter methods
        logger.debug(f"Incrementing counter {counter_name} with labels {labels}")
    except Exception as e:
        logger.error(f"Failed to increment counter {counter_name}: {e}")


def set_gauge(gauge_name: str, value: float, labels: Dict[str, str]):
    """Set a gauge metric value."""
    if not PROMETHEUS_AVAILABLE:
        return
    
    try:
        # This is a generic gauge setter function
        # In practice, you'd use the specific gauge methods
        logger.debug(f"Setting gauge {gauge_name} to {value} with labels {labels}")
    except Exception as e:
        logger.error(f"Failed to set gauge {gauge_name}: {e}")


def observe_histogram(histogram_name: str, value: float, labels: Dict[str, str]):
    """Observe a value in a histogram metric."""
    if not PROMETHEUS_AVAILABLE:
        return
    
    try:
        # This is a generic histogram observer function
        # In practice, you'd use the specific histogram methods
        logger.debug(f"Observing histogram {histogram_name} with value {value} and labels {labels}")
    except Exception as e:
        logger.error(f"Failed to observe histogram {histogram_name}: {e}")


# Health check metrics
def record_health_check(success: bool, duration: float):
    """Record health check metrics."""
    if not PROMETHEUS_AVAILABLE:
        return
    
    try:
        health_check_counter = Counter(
            'shrimp_health_checks_total',
            'Total number of health checks',
            ['status'],
            registry=metrics.registry
        )
        
        health_check_duration = Histogram(
            'shrimp_health_check_duration_seconds',
            'Health check duration in seconds',
            registry=metrics.registry
        )
        
        health_check_counter.labels(status='success' if success else 'failed').inc()
        health_check_duration.observe(duration)
    except Exception as e:
        logger.error(f"Failed to record health check metrics: {e}")


# Initialization function
def init_prometheus_metrics():
    """Initialize Prometheus metrics collection."""
    global metrics
    metrics = PrometheusMetrics()
    logger.info("Prometheus metrics collection initialized")
    return metrics