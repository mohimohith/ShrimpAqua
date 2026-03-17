# Shrimp Counting API Endpoint Guide

This guide explains the implementation of the shrimp counting API endpoint that allows users to start counting jobs for uploaded videos.

## Overview

The shrimp counting endpoint provides a way to initiate shrimp counting operations on uploaded videos without blocking the API. It uses the CountingService to manage job validation, video path resolution, and Celery task enqueueing.

## Architecture

```
User Request → API Endpoint → CountingService → Job Validation → Video Path Resolution → Celery Queue → Worker Processing
```

### Components

1. **API Endpoint**: `/api/v1/counting/start-counting`
2. **CountingService**: Job management and validation
3. **VideoStorageService**: Video file management
4. **Celery Tasks**: Background processing
5. **Job Repository**: Job status tracking

## API Endpoint

### Endpoint Details

- **Method**: `POST`
- **Path**: `/api/v1/counting/start-counting`
- **Content-Type**: `application/json`
- **Response**: `application/json`

### Request Format

```json
{
  "job_id": "job_839203"
}
```

**Required Fields:**
- `job_id`: Unique identifier for the uploaded video job

### Response Format

**Success Response:**
```json
{
  "job_id": "job_839203",
  "status": "processing",
  "message": "Shrimp counting job started successfully",
  "celery_task_id": "task_abc123",
  "queued_time": "2026-03-17T00:49:23.000Z",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

**Error Response:**
```json
{
  "error": "Failed to start counting job",
  "message": "Job job_839203 not found",
  "job_id": "job_839203",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

## CountingService

### Service Methods

#### 1. `validate_job_id(job_id: str)`

Validates a job ID for counting operations.

**Parameters:**
- `job_id`: Job identifier to validate

**Returns:**
- Tuple of `(is_valid: bool, error_message: str | None)`

**Validation Rules:**
- Job ID cannot be empty
- Job ID must start with "job_"
- Job must exist in database
- Job status must not be "processing" or "completed"

#### 2. `get_video_path(job_id: str)`

Retrieves the path to the uploaded video file.

**Parameters:**
- `job_id`: Job identifier

**Returns:**
- Video file path as string, or `None` if not found

#### 3. `enqueue_counting_job(job_id: str, **kwargs)`

Enqueues a shrimp counting job for processing.

**Parameters:**
- `job_id`: Job identifier
- `confidence_threshold`: Detection confidence threshold (default: 0.5)
- `enable_tracking`: Enable object tracking (default: True)
- `enable_temporal_averaging`: Enable temporal averaging (default: True)
- `**kwargs`: Additional processing parameters

**Returns:**
- Dictionary with job status information

**Workflow:**
1. Validate job ID
2. Get video path
3. Update job status to "queued"
4. Enqueue Celery task
5. Update job with task ID
6. Return success or error response

#### 4. `get_job_status(job_id: str)`

Retrieves the current status of a counting job.

**Parameters:**
- `job_id`: Job identifier

**Returns:**
- Dictionary with job status information

#### 5. `cancel_job(job_id: str)`

Cancels a running or queued counting job.

**Parameters:**
- `job_id`: Job identifier

**Returns:**
- Dictionary with cancellation result

#### 6. `list_jobs(status: str = None)`

Lists counting jobs with optional filtering.

**Parameters:**
- `status`: Filter by job status (optional)

**Returns:**
- Dictionary with job listing information

## Usage Examples

### 1. Upload Video

First, upload a video file:

```bash
curl -X POST "http://localhost:8000/api/v1/counting/upload-video" \
  -F "file=@shrimp_video.mp4"
```

**Response:**
```json
{
  "job_id": "job_839203",
  "video_name": "shrimp_video.mp4",
  "status": "uploaded",
  "file_size_mb": 15.25,
  "stored_path": "uploads/videos/job_839203/video.mp4",
  "upload_time": "2026-03-17T00:49:23.000Z"
}
```

### 2. Start Counting

Use the returned job_id to start counting:

```bash
curl -X POST "http://localhost:8000/api/v1/counting/start-counting" \
  -H "Content-Type: application/json" \
  -d '{"job_id": "job_839203"}'
```

**Response:**
```json
{
  "job_id": "job_839203",
  "status": "processing",
  "message": "Shrimp counting job started successfully",
  "celery_task_id": "task_abc123",
  "queued_time": "2026-03-17T00:49:23.000Z",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

### 3. Check Job Status

Monitor the job status:

```bash
curl -X GET "http://localhost:8000/api/v1/counting/job/job_839203"
```

**Response:**
```json
{
  "job_id": "job_839203",
  "status": "processing",
  "created_at": "2026-03-17T00:49:23.000Z",
  "updated_at": "2026-03-17T00:49:23.000Z",
  "video_path": "uploads/videos/job_839203/video.mp4",
  "celery_task_id": "task_abc123",
  "task_status": {
    "task_id": "task_abc123",
    "status": "STARTED",
    "ready": false
  },
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

## Error Handling

### Common Errors

1. **Missing job_id:**
   ```json
   {
     "error": "Missing job_id",
     "message": "job_id is required in request body",
     "timestamp": "2026-03-17T00:49:23.000Z"
   }
   ```

2. **Invalid job_id format:**
   ```json
   {
     "error": "Failed to start counting job",
     "message": "Job ID must start with 'job_'",
     "job_id": "invalid_job_id",
     "timestamp": "2026-03-17T00:49:23.000Z"
   }
   ```

3. **Job not found:**
   ```json
   {
     "error": "Failed to start counting job",
     "message": "Job job_839203 not found",
     "job_id": "job_839203",
     "timestamp": "2026-03-17T00:49:23.000Z"
   }
   ```

4. **Job already processing:**
   ```json
   {
     "error": "Failed to start counting job",
     "message": "Job job_839203 is already processing",
     "job_id": "job_839203",
     "timestamp": "2026-03-17T00:49:23.000Z"
   }
   ```

5. **Video file not found:**
   ```json
   {
     "error": "Failed to start counting job",
     "message": "Video file not found for job job_839203",
     "job_id": "job_839203",
     "timestamp": "2026-03-17T00:49:23.000Z"
   }
   ```

## Logging

### Job Start Logging

```
INFO:shrimp_counting.services.counting_service:Enqueuing counting job: job_839203
INFO:shrimp_counting.services.counting_service:Job job_839203 enqueued successfully: task_abc123
INFO:shrimp_counting.api.routes.counting:Shrimp counting job started: job_839203
```

### Job Completion Logging

```
INFO:shrimp_counting.workers.async_tasks:Starting shrimp counting job: job_839203
INFO:shrimp_counting.workers.async_tasks:Loading video for job job_839203: uploads/videos/job_839203/video.mp4
INFO:shrimp_counting.workers.async_tasks:Running counting pipeline for job job_839203
INFO:shrimp_counting.workers.async_tasks:Storing results for job job_839203
INFO:shrimp_counting.workers.async_tasks:Shrimp counting job completed successfully: job_839203
```

### Error Logging

```
ERROR:shrimp_counting.services.counting_service:Failed to start shrimp counting job job_839203: Job not found
ERROR:shrimp_counting.api.routes.counting:Error starting shrimp counting job: Job not found
```

## Integration with Other Services

### VideoStorageService Integration

The CountingService integrates with VideoStorageService to:
- Retrieve video file paths
- Validate video existence
- Access video metadata

### Celery Integration

The CountingService uses Celery for:
- Asynchronous task execution
- Task queue management
- Worker process coordination
- Task result tracking

### Database Integration

The CountingService interacts with the job repository to:
- Store job status updates
- Retrieve job information
- Manage job metadata
- Track processing progress

## Performance Considerations

### Non-Blocking API

The endpoint is designed to be non-blocking:
- Returns immediately after enqueuing the task
- Does not wait for processing completion
- Allows multiple concurrent requests

### Resource Management

- Job validation prevents duplicate processing
- Video path resolution ensures file availability
- Celery task enqueueing handles resource allocation
- Error handling prevents resource leaks

### Scalability

- Multiple worker processes can handle concurrent jobs
- Task queue manages job distribution
- Database tracks job status across restarts
- Redis broker handles task distribution

## Security Considerations

### Input Validation

- Job ID format validation
- Job existence verification
- Status validation to prevent conflicts

### Access Control

- Job ownership verification
- Status update permissions
- Task cancellation authorization

### Data Protection

- Video file path validation
- Job metadata sanitization
- Error message sanitization

This implementation provides a robust, scalable, and secure shrimp counting API endpoint that integrates seamlessly with the existing asynchronous task system.