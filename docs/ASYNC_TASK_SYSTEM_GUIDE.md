# Asynchronous Task System Guide

This guide explains the implementation of the asynchronous job system for shrimp counting tasks using Celery and Redis.

## Overview

The asynchronous task system allows video counting operations to run in the background, keeping the API responsive while processing intensive shrimp counting tasks.

## Architecture

```
User Upload → API Endpoint → Video Storage → Celery Queue → Worker Process → Results Storage
```

### Components

1. **Celery App**: Main task queue application
2. **Redis Broker**: Message broker for task distribution
3. **Worker Processes**: Background task processors
4. **Task Functions**: Individual counting operations
5. **Result Backend**: Task result storage

## Configuration

### Celery Settings

Located in `core/config.py`:

```python
class CeleryConfig(BaseModel):
    broker_url: str = "redis://localhost:6379/0"
    result_backend: str = "redis://localhost:6379/1"
    task_serializer: str = "json"
    result_serializer: str = "json"
    accept_content: List[str] = ["json"]
    timezone: str = "UTC"
    enable_utc: bool = True
```

### Worker Configuration

The worker is configured with:
- **Concurrency**: 2 worker processes
- **Queues**: counting, batch, default
- **Prefetch**: 1 task per worker
- **Retry**: Up to 3 attempts with exponential backoff
- **Task Acknowledgment**: Late acknowledgment enabled

## Task Functions

### 1. `process_shrimp_counting`

Processes a single video file for shrimp counting.

**Parameters:**
- `job_id`: Unique job identifier
- `video_path`: Path to video file
- `**kwargs`: Additional processing parameters

**Workflow:**
1. Update job status to "processing"
2. Load video and initialize counting pipeline
3. Run shrimp counting pipeline
4. Store results in database
5. Update job status to "completed"

### 2. `process_batch_counting`

Processes a batch of images for shrimp counting.

**Parameters:**
- `job_id`: Unique job identifier
- `image_paths`: List of image file paths
- `**kwargs`: Additional processing parameters

**Workflow:**
1. Update job status to "processing"
2. Process each image individually
3. Track progress and update job status
4. Store batch results
5. Update job status to "completed"

### 3. `cleanup_old_jobs`

Cleans up old completed and failed jobs.

**Parameters:**
- `max_age_days`: Maximum age in days (default: 7)

**Workflow:**
1. Find jobs older than specified age
2. Delete associated video files
3. Remove jobs from database
4. Return cleanup statistics

### 4. `health_check`

Performs health check on the system.

**Workflow:**
1. Test database connectivity
2. Test storage accessibility
3. Return system status

## Usage

### Starting the System

1. **Start Redis Server:**
   ```bash
   redis-server
   ```

2. **Start Celery Worker:**
   ```bash
   python scripts/run_celery_worker.py
   ```

3. **Start API Server:**
   ```bash
   uvicorn api.main:app --reload
   ```

### Uploading Videos

**Endpoint:** `POST /api/v1/counting/upload-video`

**Request:**
```
Content-Type: multipart/form-data
File: video file (mp4, mov, avi)
```

**Response:**
```json
{
  "job_id": "job_61f822a74121",
  "video_name": "shrimp_sample.mp4",
  "status": "uploaded",
  "file_size_mb": 15.25,
  "stored_path": "uploads/videos/job_61f822a74121/video.mp4",
  "upload_time": "2026-03-17T00:42:58.370Z"
}
```

### Task Management

#### Enqueue Tasks

```python
from workers.async_tasks import enqueue_shrimp_counting_job

# Enqueue video counting
task_id = enqueue_shrimp_counting_job(
    job_id="job_123",
    video_path="/path/to/video.mp4",
    confidence_threshold=0.5,
    enable_tracking=True
)
```

#### Check Task Status

```python
from workers.async_tasks import get_task_status

status = get_task_status(task_id)
print(f"Task {task_id} status: {status['status']}")
```

## Error Handling

### Retry Logic

Tasks automatically retry up to 3 times with exponential backoff:
- First retry: 60 seconds
- Second retry: 120 seconds
- Third retry: 180 seconds

### Error Logging

All task operations are logged with detailed error information:
- Job start/completion times
- Processing errors and stack traces
- Retry attempts and failures
- Resource usage statistics

### Fallback Mechanism

If Celery fails to enqueue a task, the system falls back to background processing:
```python
try:
    celery_task_id = enqueue_shrimp_counting_job(...)
except Exception as e:
    # Fallback to background task
    background_tasks.add_task(process_uploaded_video, job_id, video_path)
```

## Monitoring

### Task Status

Monitor task progress through:
- Job status updates in database
- Celery task result inspection
- System health checks

### Performance Metrics

Track:
- Task processing time
- Queue length
- Worker utilization
- Error rates

### Logging

Comprehensive logging includes:
- Task start/completion timestamps
- Processing progress
- Error details and stack traces
- Resource usage

## Deployment

### Production Setup

1. **Redis Configuration:**
   - Use Redis Sentinel for high availability
   - Configure persistence and backup
   - Set appropriate memory limits

2. **Celery Configuration:**
   - Use multiple worker nodes
   - Configure monitoring with Flower
   - Set up proper logging aggregation

3. **API Configuration:**
   - Use production WSGI server (Gunicorn)
   - Configure load balancing
   - Set up monitoring and alerting

### Docker Deployment

The system can be deployed using Docker Compose:

```yaml
version: '3.8'
services:
  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"
  
  celery-worker:
    build: .
    command: python scripts/run_celery_worker.py
    environment:
      - CELERY_BROKER_URL=redis://redis:6379/0
      - CELERY_RESULT_BACKEND=redis://redis:6379/1
    depends_on:
      - redis
  
  api:
    build: .
    command: uvicorn api.main:app --host 0.0.0.0 --port 8000
    ports:
      - "8000:8000"
    environment:
      - CELERY_BROKER_URL=redis://redis:6379/0
      - CELERY_RESULT_BACKEND=redis://redis:6379/1
    depends_on:
      - redis
```

## Troubleshooting

### Common Issues

1. **Redis Connection Failed:**
   - Check Redis server status
   - Verify connection URL
   - Check firewall settings

2. **Worker Not Processing Tasks:**
   - Verify worker is running
   - Check queue configuration
   - Review worker logs

3. **Task Timeouts:**
   - Increase task timeout settings
   - Optimize processing pipeline
   - Scale worker resources

4. **Memory Issues:**
   - Monitor worker memory usage
   - Configure garbage collection
   - Limit concurrent tasks

### Debug Commands

```bash
# Check Redis status
redis-cli ping

# List Celery queues
celery -A workers.async_tasks inspect active_queues

# Check worker status
celery -A workers.async_tasks inspect stats

# View task results
celery -A workers.async_tasks result <task-id>
```

## Best Practices

1. **Task Design:**
   - Keep tasks small and focused
   - Handle errors gracefully
   - Use appropriate retry policies

2. **Resource Management:**
   - Monitor memory usage
   - Configure proper timeouts
   - Use connection pooling

3. **Monitoring:**
   - Set up alerting for failures
   - Track performance metrics
   - Monitor queue lengths

4. **Security:**
   - Secure Redis connections
   - Validate task inputs
   - Use proper authentication

This asynchronous task system provides a robust foundation for processing shrimp counting operations in the background while maintaining API responsiveness.