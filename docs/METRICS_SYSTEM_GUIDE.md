# Prometheus Metrics System Guide

This guide provides comprehensive documentation for the Prometheus metrics system integration in the Shrimp Larvae Counting System.

## Overview

The metrics system provides comprehensive monitoring and observability for all components of the shrimp counting system. It tracks performance metrics, resource utilization, and operational statistics across the entire pipeline.

## Architecture

The metrics system is built on top of Prometheus and consists of several key components:

### Core Components

1. **Prometheus Metrics Module** (`monitoring/prometheus_metrics.py`)
   - Core metrics definitions and collection
   - System resource monitoring
   - GPU resource monitoring
   - Custom metric tracking

2. **Metrics Integration Points**
   - API endpoints (`api/routes/counting.py`)
   - Counting pipeline (`counting/counting_pipeline.py`)
   - Celery worker tasks (`workers/async_tasks.py`)
   - Main application (`api/main.py`)

3. **Metrics Endpoint**
   - `/metrics` endpoint for Prometheus scraping
   - Exposes all collected metrics in Prometheus format

## Metrics Categories

### 1. System Resource Metrics

Tracks overall system performance and resource utilization:

- **CPU Usage**: Current CPU utilization percentage
- **Memory Usage**: RAM usage percentage and absolute values
- **Disk Usage**: Storage utilization and available space
- **Network I/O**: Network traffic statistics

```python
# Example: System resource metrics
system_cpu_usage = Gauge('system_cpu_usage_percent', 'Current CPU usage percentage')
system_memory_usage = Gauge('system_memory_usage_percent', 'Current memory usage percentage')
system_disk_usage = Gauge('system_disk_usage_percent', 'Current disk usage percentage')
```

### 2. GPU Resource Metrics

Monitors GPU utilization when available:

- **GPU Memory Usage**: VRAM utilization percentage
- **GPU Utilization**: GPU compute utilization percentage
- **GPU Temperature**: GPU temperature in Celsius
- **GPU Power Usage**: GPU power consumption

```python
# Example: GPU metrics
gpu_memory_usage = Gauge('gpu_memory_usage_percent', 'GPU memory usage percentage', ['gpu_id'])
gpu_utilization = Gauge('gpu_utilization_percent', 'GPU utilization percentage', ['gpu_id'])
```

### 3. Video Processing Metrics

Tracks video processing operations:

- **Frame Extraction Time**: Time taken to extract frames from videos
- **Video Processing Count**: Number of videos processed
- **Frame Processing Rate**: Frames processed per second
- **Video Resolution**: Resolution of processed videos

```python
# Example: Video processing metrics
video_processing_duration = Histogram('video_processing_duration_seconds', 'Time taken for video processing', ['operation', 'resolution'])
video_processing_count = Counter('video_processing_count', 'Number of video processing operations', ['operation', 'status'])
```

### 4. Inference Metrics

Monitors model inference performance:

- **Inference Duration**: Time taken for model inference
- **Inference Count**: Number of inference operations
- **Model Accuracy**: Inference accuracy metrics
- **Device Utilization**: CPU/GPU usage during inference

```python
# Example: Inference metrics
inference_duration = Histogram('inference_duration_seconds', 'Time taken for model inference', ['model_name', 'device'])
inference_count = Counter('inference_count', 'Number of inference operations', ['model_name', 'status'])
```

### 5. Job Completion Metrics

Tracks job lifecycle and completion status:

- **Job Duration**: Total time for job completion
- **Job Success Rate**: Percentage of successful jobs
- **Job Queue Time**: Time jobs spend waiting in queue
- **Job Processing Time**: Actual processing time excluding queue time

```python
# Example: Job completion metrics
job_duration = Histogram('job_duration_seconds', 'Total job duration', ['job_type', 'status'])
job_count = Counter('job_count', 'Number of jobs processed', ['job_type', 'status'])
```

### 6. API Endpoint Metrics

Monitors API usage and performance:

- **Request Count**: Number of API requests
- **Request Duration**: API response times
- **Error Rate**: API error percentage
- **Endpoint Usage**: Usage statistics per endpoint

```python
# Example: API metrics
api_request_count = Counter('api_request_count', 'Number of API requests', ['endpoint', 'method', 'status'])
api_request_duration = Histogram('api_request_duration_seconds', 'API request duration', ['endpoint', 'method'])
```

## Usage Examples

### Basic Metrics Collection

```python
from monitoring import (
    track_video_processing,
    track_inference,
    track_job_completion,
    update_system_resource_metrics,
    update_gpu_resource_metrics
)

# Track video processing
with track_video_processing("1920x1080", "frame_extraction", "/path/to/video.mp4"):
    # Video processing code here
    pass

# Track inference
with track_inference("yolov8_shrimp.pt", "gpu", 100, 0.85):
    # Inference code here
    pass

# Track job completion
with track_job_completion("shrimp_counting") as job_context:
    job_context.set_job_metadata({
        "video_path": "/path/to/video.mp4",
        "model_version": "v1.0"
    })
    # Job processing code here
    job_context.set_job_result({
        "success": True,
        "count": 123,
        "processing_time": 1.5
    })
```

### System Resource Monitoring

```python
from monitoring import update_system_resource_metrics, update_gpu_resource_metrics

# Update system metrics periodically
update_system_resource_metrics()

# Update GPU metrics (if available)
update_gpu_resource_metrics()
```

### Custom Metrics

```python
from monitoring import metrics

# Create custom metrics
custom_counter = metrics.Counter('custom_operation_count', 'Custom operation counter')
custom_gauge = metrics.Gauge('custom_metric_value', 'Custom metric gauge')

# Use custom metrics
custom_counter.inc()
custom_gauge.set(42.5)
```

## Integration Points

### API Endpoints

The metrics system is integrated into API endpoints to track:

- Request/response times
- Success/failure rates
- Endpoint usage patterns
- User activity

```python
# Example integration in API endpoint
@router.post("/count")
async def count_shrimp_endpoint(request: CountRequest):
    with track_job_completion("api_shrimp_counting") as job_context:
        job_context.set_job_metadata({
            "endpoint": "/api/v1/counting/count",
            "method": "POST",
            "user_id": request.user_id
        })
        
        # Processing logic here
        
        job_context.set_job_result({
            "success": True,
            "count": result.count,
            "processing_time": result.processing_time
        })
```

### Counting Pipeline

The pipeline integration tracks:

- Frame extraction performance
- Detection accuracy
- Tracking efficiency
- Overall pipeline throughput

```python
# Example integration in counting pipeline
def count_shrimp(self, video_path: str) -> Dict[str, Any]:
    with track_job_completion("video_counting") as job_context:
        # Frame extraction with metrics
        with track_video_processing("1920x1080", "frame_extraction", video_path):
            frames = self.frame_extractor.extract_frames(video_path)
        
        # Processing frames with metrics
        for frame in frames:
            with track_inference(self.model_path, "gpu", 1, 0.9):
                detections = self.detection_model.predict(frame)
        
        # Update system metrics
        update_system_resource_metrics()
        update_gpu_resource_metrics()
```

### Celery Worker Tasks

Worker task integration monitors:

- Task execution times
- Worker utilization
- Task success rates
- Queue performance

```python
# Example integration in Celery task
@celery_app.task(bind=True)
def process_shrimp_counting(self, job_id: str, video_path: str):
    with track_job_completion("celery_shrimp_counting") as job_context:
        job_context.set_job_metadata({
            "job_id": job_id,
            "task_id": self.request.id,
            "worker_id": self.request.hostname
        })
        
        # Task processing logic
        
        job_context.set_job_result({
            "success": True,
            "count": result.count,
            "processing_time": result.processing_time
        })
```

## Prometheus Configuration

### Basic Prometheus Setup

```yaml
# prometheus.yml
global:
  scrape_interval: 15s
  evaluation_interval: 15s

rule_files:
  # - "first_rules.yml"
  # - "second_rules.yml"

scrape_configs:
  - job_name: 'shrimp-counting-api'
    static_configs:
      - targets: ['localhost:8000']
    metrics_path: '/metrics'
    scrape_interval: 5s

alerting:
  alertmanagers:
    - static_configs:
        - targets:
          # - alertmanager:9093

rule_files:
  # - "first_rules.yml"
  # - "second_rules.yml"

# A scrape configuration containing exactly one endpoint to scrape:
# Here it's Prometheus itself.
scrape_configs:
  # The job name is added as a label `job=<job_name>` to any timeseries scraped from this config.
  - job_name: "prometheus"

    # metrics_path defaults to '/metrics'
    # scheme defaults to 'http'.

    static_configs:
      - targets: ["localhost:9090"]
```

### Grafana Dashboard Configuration

Create a Grafana dashboard to visualize the metrics:

1. **System Overview Panel**
   - CPU usage over time
   - Memory usage trends
   - Disk space utilization
   - Network I/O rates

2. **Application Performance Panel**
   - API request rates
   - Response time percentiles
   - Error rates by endpoint
   - Job completion times

3. **GPU Monitoring Panel** (if applicable)
   - GPU memory usage
   - GPU utilization
   - GPU temperature
   - VRAM allocation

4. **Business Metrics Panel**
   - Shrimp count trends
   - Video processing throughput
   - Model accuracy metrics
   - Queue depth and wait times

## Alerting Rules

### System Resource Alerts

```yaml
# alert_rules.yml
groups:
  - name: system_alerts
    rules:
      - alert: HighCPUUsage
        expr: system_cpu_usage_percent > 80
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "High CPU usage detected"
          description: "CPU usage has been above 80% for 5 minutes"

      - alert: HighMemoryUsage
        expr: system_memory_usage_percent > 90
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "High memory usage detected"
          description: "Memory usage has been above 90% for 2 minutes"

      - alert: DiskSpaceLow
        expr: system_disk_usage_percent > 95
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "Disk space critically low"
          description: "Disk usage has exceeded 95%"
```

### Application Performance Alerts

```yaml
  - name: application_alerts
    rules:
      - alert: HighAPIResponseTime
        expr: histogram_quantile(0.95, rate(api_request_duration_seconds_bucket[5m])) > 2.0
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "High API response time"
          description: "95th percentile response time is above 2 seconds"

      - alert: HighErrorRate
        expr: rate(api_request_count{status="5xx"}[5m]) / rate(api_request_count[5m]) > 0.05
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "High error rate detected"
          description: "Error rate has exceeded 5% for 1 minute"

      - alert: JobFailureRateHigh
        expr: rate(job_count{status="failed"}[5m]) / rate(job_count[5m]) > 0.1
        for: 3m
        labels:
          severity: warning
        annotations:
          summary: "High job failure rate"
          description: "Job failure rate has exceeded 10% for 3 minutes"
```

### GPU Monitoring Alerts

```yaml
  - name: gpu_alerts
    rules:
      - alert: GPUHighMemoryUsage
        expr: gpu_memory_usage_percent > 90
        for: 2m
        labels:
          severity: warning
        annotations:
          summary: "High GPU memory usage"
          description: "GPU memory usage has been above 90% for 2 minutes"

      - alert: GPUHighTemperature
        expr: gpu_temperature_celsius > 85
        for: 1m
        labels:
          severity: critical
        annotations:
          summary: "High GPU temperature"
          description: "GPU temperature has exceeded 85°C"
```

## Testing the Metrics System

### Running the Test Suite

```bash
# Run the metrics system tests
python test_metrics_system.py

# Expected output:
# Starting metrics system tests...
# 
# ==================================================
# Running test: System Resource Metrics
# ==================================================
# ✓ System Resource Metrics - PASSED
# 
# ==================================================
# Running test: Video Processing Metrics
# ==================================================
# ✓ Video Processing Metrics - PASSED
# 
# ... (additional test results)
# 
# ==================================================
# METRICS SYSTEM TEST SUMMARY
# ==================================================
# Total tests: 9
# Passed: 9
# Failed: 0
# Success rate: 100.0%
# 
# 🎉 All metrics system tests passed!
```

### Manual Testing

```python
# Manual testing script
from monitoring import get_prometheus_metrics_handler

# Get current metrics
metrics_handler = get_prometheus_metrics_handler()
metrics_data = metrics_handler()

# Print metrics
print(metrics_data.decode('utf-8'))
```

## Best Practices

### 1. Metric Naming

- Use descriptive, consistent names
- Follow Prometheus naming conventions
- Use lowercase with underscores
- Include relevant labels for dimensionality

### 2. Label Management

- Use labels for high-cardinality dimensions
- Avoid high-cardinality labels that could cause performance issues
- Use consistent label names across metrics

### 3. Metric Types

- Use Counters for monotonic increasing values
- Use Gauges for values that can go up and down
- Use Histograms for latency and duration measurements
- Use Summaries for percentile calculations

### 4. Performance Considerations

- Update metrics efficiently to avoid performance overhead
- Use appropriate scrape intervals
- Monitor metric cardinality to prevent memory issues
- Regularly review and clean up unused metrics

### 5. Alerting Strategy

- Set appropriate thresholds based on historical data
- Use meaningful alert messages
- Implement proper escalation policies
- Test alerting rules regularly

## Troubleshooting

### Common Issues

1. **High Cardinality Metrics**
   - Problem: Too many label combinations causing memory issues
   - Solution: Review label usage and reduce cardinality

2. **Missing Metrics**
   - Problem: Expected metrics not appearing in Prometheus
   - Solution: Check metric registration and endpoint accessibility

3. **Inconsistent Data**
   - Problem: Metrics showing unexpected values or patterns
   - Solution: Verify metric collection logic and timing

4. **Performance Impact**
   - Problem: Metrics collection affecting application performance
   - Solution: Optimize metric collection and reduce frequency

### Debug Commands

```bash
# Check if metrics endpoint is accessible
curl http://localhost:8000/metrics

# Verify Prometheus is scraping correctly
curl http://localhost:9090/api/v1/targets

# Check for metric cardinality issues
curl 'http://localhost:9090/api/v1/label/__name__/values' | jq '.data[]' | grep shrimp
```

## Integration with Monitoring Stack

### Docker Compose Setup

```yaml
version: '3.8'
services:
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./prometheus.yml:/etc/prometheus/prometheus.yml
      - ./alert_rules.yml:/etc/prometheus/alert_rules.yml
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.console.libraries=/etc/prometheus/console_libraries'
      - '--web.console.templates=/etc/prometheus/consoles'
      - '--storage.tsdb.retention.time=200h'
      - '--web.enable-lifecycle'

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana-storage:/var/lib/grafana

  alertmanager:
    image: prom/alertmanager:latest
    ports:
      - "9093:9093"
    volumes:
      - ./alertmanager.yml:/etc/alertmanager/alertmanager.yml

volumes:
  grafana-storage:
```

### Kubernetes Deployment

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: prometheus-config
data:
  prometheus.yml: |
    global:
      scrape_interval: 15s
    scrape_configs:
      - job_name: 'shrimp-counting'
        static_configs:
          - targets: ['shrimp-counting-api:8000']
        metrics_path: '/metrics'

---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: prometheus
spec:
  replicas: 1
  selector:
    matchLabels:
      app: prometheus
  template:
    metadata:
      labels:
        app: prometheus
    spec:
      containers:
      - name: prometheus
        image: prom/prometheus:latest
        ports:
        - containerPort: 9090
        volumeMounts:
        - name: config-volume
          mountPath: /etc/prometheus
      volumes:
      - name: config-volume
        configMap:
          name: prometheus-config
```

This comprehensive metrics system provides deep observability into the shrimp counting system, enabling proactive monitoring, performance optimization, and reliable operation at scale.