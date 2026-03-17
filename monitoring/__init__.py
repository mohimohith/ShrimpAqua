"""
Monitoring module for the shrimp counting service.

This module provides comprehensive monitoring capabilities including
Prometheus metrics collection, system resource monitoring, and
performance tracking for production deployments.
"""

from .prometheus_metrics import (
    PrometheusMetrics,
    metrics,
    track_api_request,
    track_video_processing,
    track_inference,
    track_job_completion,
    update_queue_metrics,
    update_system_resource_metrics,
    update_gpu_resource_metrics,
    get_prometheus_metrics_handler,
    init_prometheus_metrics,
    record_health_check
)

__all__ = [
    'PrometheusMetrics',
    'metrics',
    'track_api_request',
    'track_video_processing',
    'track_inference',
    'track_job_completion',
    'update_queue_metrics',
    'update_system_resource_metrics',
    'update_gpu_resource_metrics',
    'get_prometheus_metrics_handler',
    'init_prometheus_metrics',
    'record_health_check'
]