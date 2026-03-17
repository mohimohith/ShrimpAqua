# Result Retrieval API Endpoint Guide

This guide explains the implementation of the shrimp counting result retrieval API endpoints that allow users to fetch processing results once jobs are complete.

## Overview

The result retrieval endpoints provide a way to access shrimp counting results with support for different job statuses (uploaded, processing, completed, failed). The system includes comprehensive error handling, pagination, and detailed result information.

## Architecture

```
User Request → API Endpoint → ResultService → Job Repository → Database → Response
```

### Components

1. **API Endpoints**: 
   - `GET /api/v1/counting/result/{job_id}` - Get single result
   - `GET /api/v1/counting/results` - List results with filtering
   - `DELETE /api/v1/counting/result/{job_id}` - Delete result

2. **ResultService**: Result management and formatting
3. **JobRepository**: Database operations for job data
4. **CountingJob Model**: Database schema for job storage
5. **JobStatus Constants**: Status enumeration and validation

## Database Models

### CountingJob Model

```python
class CountingJob(Base):
    __tablename__ = "counting_jobs"
    
    # Primary key
    job_id = Column(String(50), primary_key=True, index=True)
    
    # Job metadata
    video_path = Column(String(500), nullable=False)
    original_filename = Column(String(255), nullable=True)
    file_size_mb = Column(Float, nullable=True)
    
    # Job status and tracking
    status = Column(String(20), default="uploaded", index=True)
    celery_task_id = Column(String(100), nullable=True)
    
    # Processing parameters
    confidence_threshold = Column(Float, default=0.5)
    enable_tracking = Column(Integer, default=1)
    enable_temporal_averaging = Column(Integer, default=1)
    
    # Results
    shrimp_count = Column(Integer, nullable=True)
    frames_processed = Column(Integer, nullable=True)
    processing_time = Column(Float, nullable=True)
    
    # Error handling
    error_message = Column(Text, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    queued_time = Column(DateTime, nullable=True)
    processing_start_time = Column(DateTime, nullable=True)
    completed_time = Column(DateTime, nullable=True)
    
    # Additional metadata
    metadata_json = Column(JSON, nullable=True)
```

### JobStatus Constants

```python
class JobStatus(Enum):
    UPLOADED = "uploaded"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
```

## API Endpoints

### 1. Get Single Result

**Endpoint**: `GET /api/v1/counting/result/{job_id}`

**Purpose**: Retrieve detailed results for a specific job

**Response Formats by Status:**

#### Uploaded Status
```json
{
  "job_id": "job_839203",
  "status": "uploaded",
  "message": "Video uploaded, waiting for processing to start"
}
```

#### Processing Status
```json
{
  "job_id": "job_839203",
  "status": "processing",
  "message": "Shrimp counting is in progress"
}
```

#### Completed Status
```json
{
  "job_id": "job_839203",
  "status": "completed",
  "shrimp_count": 488,
  "frames_processed": 10,
  "processing_time": 1.32,
  "created_at": "2026-03-17T00:49:23.000Z",
  "completed_at": "2026-03-17T00:49:24.320Z",
  "total_frames": 100,
  "detection_accuracy": 0.95,
  "tracking_accuracy": 0.88,
  "confidence_scores": [0.9, 0.85, 0.92, 0.88, 0.91]
}
```

#### Failed Status
```json
{
  "job_id": "job_839203",
  "status": "failed",
  "error_message": "Video file not found",
  "message": "Shrimp counting failed"
}
```

#### Error Response (404)
```json
{
  "error": "Job not found",
  "message": "Job job_839203 not found or result not available",
  "job_id": "job_839203",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

#### Error Response (500)
```json
{
  "error": "Failed to retrieve job result",
  "message": "Database connection failed",
  "job_id": "job_839203",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

### 2. List Results

**Endpoint**: `GET /api/v1/counting/results`

**Purpose**: List results with optional filtering and pagination

**Query Parameters:**
- `status`: Filter by job status (uploaded, processing, completed, failed)
- `limit`: Maximum number of results (default: 20)
- `offset`: Number of results to skip (default: 0)

**Response Format:**
```json
{
  "results": [
    {
      "job_id": "job_839203",
      "status": "completed",
      "shrimp_count": 488,
      "processing_time": 1.32,
      "created_at": "2026-03-17T00:49:23.000Z",
      "updated_at": "2026-03-17T00:49:24.320Z"
    }
  ],
  "total": 150,
  "limit": 20,
  "offset": 0,
  "has_more": true,
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

### 3. Delete Result

**Endpoint**: `DELETE /api/v1/counting/result/{job_id}`

**Purpose**: Delete a job result and associated data

**Response Format (Success):**
```json
{
  "message": "Job result job_839203 has been deleted",
  "job_id": "job_839203",
  "status": "deleted",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

**Response Format (404 Error):**
```json
{
  "error": "Job not found",
  "message": "Job job_839203 not found for deletion",
  "job_id": "job_839203",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

## ResultService

### Service Methods

#### 1. `get_job_result(job_id: str)`

Retrieves detailed result for a specific job.

**Workflow:**
1. Fetch job from repository
2. Check job existence
3. Format response based on job status
4. Add detailed result information for completed jobs
5. Return formatted result

#### 2. `list_job_results(status, limit, offset)`

Lists results with optional filtering and pagination.

**Workflow:**
1. Convert status string to JobStatus enum
2. Fetch jobs from repository with filters
3. Convert jobs to result format
4. Return paginated results

#### 3. `get_job_statistics()`

Retrieves job statistics including status breakdown and average processing time.

**Response:**
```json
{
  "total_jobs": 150,
  "status_breakdown": {
    "uploaded": 10,
    "queued": 5,
    "processing": 15,
    "completed": 100,
    "failed": 15,
    "cancelled": 5
  },
  "average_processing_time": 2.45,
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

#### 4. `delete_job_result(job_id: str)`

Deletes a job result and associated data.

#### 5. `cleanup_old_results(max_age_days: int)`

Cleans up old job results based on age threshold.

## Usage Examples

### 1. Get Single Result

```bash
curl -X GET "http://localhost:8000/api/v1/counting/result/job_839203"
```

**Response (Completed):**
```json
{
  "job_id": "job_839203",
  "status": "completed",
  "shrimp_count": 488,
  "frames_processed": 10,
  "processing_time": 1.32,
  "created_at": "2026-03-17T00:49:23.000Z",
  "completed_at": "2026-03-17T00:49:24.320Z"
}
```

### 2. List Completed Results

```bash
curl -X GET "http://localhost:8000/api/v1/counting/results?status=completed&limit=10"
```

**Response:**
```json
{
  "results": [
    {
      "job_id": "job_839203",
      "status": "completed",
      "shrimp_count": 488,
      "processing_time": 1.32,
      "created_at": "2026-03-17T00:49:23.000Z",
      "updated_at": "2026-03-17T00:49:24.320Z"
    }
  ],
  "total": 100,
  "limit": 10,
  "offset": 0,
  "has_more": true,
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

### 3. Delete Result

```bash
curl -X DELETE "http://localhost:8000/api/v1/counting/result/job_839203"
```

**Response:**
```json
{
  "message": "Job result job_839203 has been deleted",
  "job_id": "job_839203",
  "status": "deleted",
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

## Error Handling

### Common Error Scenarios

1. **Job Not Found (404):**
   - Job ID doesn't exist in database
   - Job was deleted
   - Invalid job ID format

2. **Database Connection Error (500):**
   - Database server unavailable
   - Connection timeout
   - Query execution failure

3. **Invalid Status Filter (400):**
   - Invalid status parameter value
   - Malformed query parameters

4. **Service Unavailable (503):**
   - Result service temporarily unavailable
   - High system load

### Error Response Format

```json
{
  "error": "Error type",
  "message": "Detailed error message",
  "job_id": "job_839203",  // Optional: included for job-specific errors
  "timestamp": "2026-03-17T00:49:23.000Z"
}
```

## Logging

### Result Retrieval Logging

```
INFO:shrimp_counting.services.result_service:Job result retrieved: job_839203 -> 488 shrimp
INFO:shrimp_counting.services.result_service:Listed 20 job results
INFO:shrimp_counting.services.result_service:Job result deleted: job_839203
```

### Error Logging

```
WARNING:shrimp_counting.services.result_service:Job not found for result retrieval: job_839203
ERROR:shrimp_counting.services.result_service:Error retrieving job result for job_839203: Database connection failed
ERROR:shrimp_counting.services.result_service:Error listing job results: Query execution timeout
```

## Integration with Other Services

### Job Repository Integration

The ResultService integrates with JobRepository to:
- Retrieve job data from database
- Handle job status updates
- Manage job lifecycle operations
- Support pagination and filtering

### Constants Integration

Uses JobStatus constants for:
- Status validation and conversion
- Consistent status handling
- Enum-based status checking

### Logging Integration

Comprehensive logging for:
- Result retrieval operations
- Error conditions and failures
- Performance monitoring
- Debugging and troubleshooting

## Performance Considerations

### Database Optimization

- Indexes on job_id, status, and timestamps
- Efficient query patterns for pagination
- Connection pooling for database operations
- Query optimization for large result sets

### Caching Strategy

- Consider implementing result caching for frequently accessed jobs
- Cache invalidation on job status updates
- Memory-efficient result storage

### Pagination

- Default limit of 20 results per request
- Offset-based pagination for large datasets
- Total count for pagination controls
- Has_more flag for frontend pagination logic

## Security Considerations

### Input Validation

- Job ID format validation
- Status parameter validation
- SQL injection prevention through ORM
- Input sanitization for all parameters

### Access Control

- Job ownership verification (if implemented)
- Rate limiting for API endpoints
- Authentication and authorization (if required)

### Data Protection

- Sensitive data sanitization in error messages
- Proper handling of file paths
- Secure database connection configuration

## Monitoring and Maintenance

### Health Monitoring

- Database connection health checks
- Service availability monitoring
- Performance metrics collection
- Error rate tracking

### Maintenance Tasks

- Regular cleanup of old job results
- Database optimization and maintenance
- Log rotation and archival
- Performance tuning based on usage patterns

This implementation provides a robust, scalable, and secure result retrieval system that supports comprehensive job result management with detailed error handling and logging.