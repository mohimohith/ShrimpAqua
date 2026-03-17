# SQLAlchemy Models Implementation Guide

This guide explains the implementation of SQLAlchemy models for the shrimp counting system database layer.

## Overview

The SQLAlchemy models provide a robust ORM layer for managing shrimp counting jobs, results, and logging data. The implementation includes comprehensive validation, automatic timestamp management, and flexible data storage capabilities.

## Model Architecture

```
CountingJob (Main job entity)
├── JobResult (Detailed results)
└── JobLog (Operation logs)
```

### Models Overview

1. **CountingJob**: Main job entity with status tracking and metadata
2. **JobResult**: Detailed results and quality metrics
3. **JobLog**: Operation logging and audit trail

## CountingJob Model

### Fields

```python
class CountingJob(Base):
    __tablename__ = "counting_jobs"
    
    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(50), unique=True, index=True, nullable=False)
    
    # Job metadata
    video_path = Column(String(500), nullable=False)
    original_filename = Column(String(255), nullable=True)
    file_size_mb = Column(Float, nullable=True)
    
    # Job status and tracking
    status = Column(String(20), default="uploaded", index=True, nullable=False)
    celery_task_id = Column(String(100), nullable=True)
    
    # Processing parameters
    confidence_threshold = Column(Float, default=0.5)
    enable_tracking = Column(Boolean, default=True)
    enable_temporal_averaging = Column(Boolean, default=True)
    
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

### Status Values

The `status` field supports these predefined values:
- `uploaded`: Job uploaded but not yet queued
- `queued`: Job queued for processing
- `processing`: Currently being processed
- `completed`: Processing finished successfully
- `failed`: Processing failed

### Validation

```python
@validates('status')
def validate_status(self, key, status):
    """Validate job status values."""
    valid_statuses = ['uploaded', 'queued', 'processing', 'completed', 'failed']
    if status not in valid_statuses:
        raise ValueError(f"Invalid status: {status}. Must be one of: {valid_statuses}")
    return status
```

## JobResult Model

### Fields

```python
class JobResult(Base):
    __tablename__ = "job_results"
    
    # Primary key
    result_id = Column(String(50), primary_key=True, index=True)
    job_id = Column(String(50), nullable=False, index=True)
    
    # Result data
    total_shrimp_count = Column(Integer, nullable=False)
    frame_analysis = Column(JSON, nullable=True)
    tracking_data = Column(JSON, nullable=True)
    confidence_scores = Column(JSON, nullable=True)
    
    # Processing metrics
    total_frames = Column(Integer, nullable=False)
    processed_frames = Column(Integer, nullable=False)
    skipped_frames = Column(Integer, nullable=False, default=0)
    processing_duration = Column(Float, nullable=False)
    
    # Quality metrics
    detection_accuracy = Column(Float, nullable=True)
    tracking_accuracy = Column(Float, nullable=True)
    temporal_consistency = Column(Float, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
```

## JobLog Model

### Fields

```python
class JobLog(Base):
    __tablename__ = "job_logs"
    
    # Primary key
    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String(50), nullable=False, index=True)
    
    # Log information
    log_level = Column(String(10), nullable=False)  # DEBUG, INFO, WARNING, ERROR
    message = Column(Text, nullable=False)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    # Additional context
    operation = Column(String(50), nullable=True)  # e.g., "upload", "processing", "result_storage"
    details = Column(JSON, nullable=True)  # Additional structured data
```

## CRUD Helper Functions

### 1. Job Creation

```python
def create_job(
    session,
    job_id: str,
    video_path: str,
    original_filename: Optional[str] = None,
    file_size_mb: Optional[float] = None,
    confidence_threshold: float = 0.5,
    enable_tracking: bool = True,
    enable_temporal_averaging: bool = True,
    metadata_json: Optional[Dict[str, Any]] = None
) -> CountingJob:
    """
    Create a new counting job.
    
    Args:
        session: Database session
        job_id: Unique job identifier
        video_path: Path to the video file
        original_filename: Original filename (optional)
        file_size_mb: File size in megabytes (optional)
        confidence_threshold: Detection confidence threshold
        enable_tracking: Whether to enable tracking
        enable_temporal_averaging: Whether to enable temporal averaging
        metadata_json: Additional metadata (optional)
    
    Returns:
        Created CountingJob instance
    """
```

### 2. Status Updates

```python
def update_job_status(
    session,
    job_id: str,
    status: str,
    celery_task_id: Optional[str] = None,
    error_message: Optional[str] = None,
    metadata_update: Optional[Dict[str, Any]] = None
) -> Optional[CountingJob]:
    """
    Update job status and related fields.
    
    Args:
        session: Database session
        job_id: Job identifier
        status: New status
        celery_task_id: Celery task ID (optional)
        error_message: Error message (optional)
        metadata_update: Additional metadata to update (optional)
    
    Returns:
        Updated CountingJob instance or None if not found
    """
```

### 3. Result Storage

```python
def store_count_result(
    session,
    job_id: str,
    shrimp_count: int,
    frames_processed: int,
    processing_time: float,
    frame_analysis: Optional[Dict[str, Any]] = None,
    tracking_data: Optional[Dict[str, Any]] = None,
    confidence_scores: Optional[Dict[str, Any]] = None,
    total_frames: Optional[int] = None,
    skipped_frames: Optional[int] = None,
    processing_duration: Optional[float] = None,
    detection_accuracy: Optional[float] = None,
    tracking_accuracy: Optional[float] = None,
    temporal_consistency: Optional[float] = None
) -> bool:
    """
    Store comprehensive counting results for a job.
    
    Args:
        session: Database session
        job_id: Job identifier
        shrimp_count: Total shrimp count
        frames_processed: Number of frames processed
        processing_time: Total processing time in seconds
        frame_analysis: Frame-by-frame analysis data
        tracking_data: Tracking information
        confidence_scores: Confidence score distribution
        total_frames: Total frames in video
        skipped_frames: Number of skipped frames
        processing_duration: Processing duration
        detection_accuracy: Detection accuracy score
        tracking_accuracy: Tracking accuracy score
        temporal_consistency: Temporal consistency score
    
    Returns:
        True if successful, False otherwise
    """
```

### 4. Job Retrieval

```python
def get_job_by_id(session, job_id: str) -> Optional[CountingJob]:
    """
    Get a job by its ID.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        CountingJob instance or None if not found
    """
```

### 5. Job with Results

```python
def get_job_with_results(session, job_id: str) -> Optional[Dict[str, Any]]:
    """
    Get a job with its detailed results.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        Combined job and result data or None if not found
    """
```

### 6. Job Listing

```python
def list_jobs(session, status: Optional[str] = None, limit: int = 20) -> list:
    """
    List jobs with optional status filter.
    
    Args:
        session: Database session
        status: Filter by status (optional)
        limit: Maximum number of jobs to return
    
    Returns:
        List of job dictionaries
    """
```

### 7. Job Deletion

```python
def delete_job(session, job_id: str) -> bool:
    """
    Delete a job and its associated data.
    
    Args:
        session: Database session
        job_id: Job identifier
    
    Returns:
        True if deleted, False if not found
    """
```

### 8. Operation Logging

```python
def log_job_operation(
    session,
    job_id: str,
    log_level: str,
    message: str,
    operation: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None
) -> bool:
    """
    Log a job operation.
    
    Args:
        session: Database session
        job_id: Job identifier
        log_level: Log level (DEBUG, INFO, WARNING, ERROR)
        message: Log message
        operation: Operation type (optional)
        details: Additional structured data (optional)
    
    Returns:
        True if logged successfully, False otherwise
    """
```

### 9. Database Initialization

```python
def init_database(engine):
    """
    Initialize database tables.
    
    Args:
        engine: SQLAlchemy engine
    """
```

## Usage Examples

### 1. Basic Job Operations

```python
from database.models import CountingJob, create_job, get_job_by_id, update_job_status

# Create a new job
job = create_job(
    session=session,
    job_id="job_123",
    video_path="/videos/test.mp4",
    original_filename="test_video.mp4",
    file_size_mb=15.2
)

# Update job status
update_job_status(
    session=session,
    job_id="job_123",
    status="processing",
    celery_task_id="celery_task_456"
)

# Get job by ID
job = get_job_by_id(session, "job_123")
if job:
    print(f"Job status: {job.status}")
    print(f"Video path: {job.video_path}")
```

### 2. Result Storage

```python
from database.models import store_count_result

# Store counting results
success = store_count_result(
    session=session,
    job_id="job_123",
    shrimp_count=42,
    frames_processed=100,
    processing_time=5.5,
    frame_analysis={"frame_1": 5, "frame_2": 7},
    tracking_data={"track_1": [1, 2, 3]},
    confidence_scores={"avg": 0.85},
    total_frames=100,
    skipped_frames=0,
    processing_duration=5.5,
    detection_accuracy=0.95,
    tracking_accuracy=0.90,
    temporal_consistency=0.88
)

if success:
    print("Results stored successfully")
```

### 3. Job Querying

```python
from database.models import list_jobs, get_job_with_results

# List all completed jobs
completed_jobs = list_jobs(session, status="completed", limit=10)

# Get job with detailed results
job_data = get_job_with_results(session, "job_123")
if job_data:
    print(f"Shrimp count: {job_data['shrimp_count']}")
    print(f"Processing time: {job_data['processing_time']} seconds")
    print(f"Frame analysis: {job_data.get('frame_analysis')}")
```

### 4. Logging Operations

```python
from database.models import log_job_operation

# Log job operations
log_job_operation(
    session=session,
    job_id="job_123",
    log_level="INFO",
    message="Job processing started",
    operation="processing",
    details={"start_time": "2023-01-01T10:00:00Z"}
)

log_job_operation(
    session=session,
    job_id="job_123",
    log_level="ERROR",
    message="Processing failed due to memory error",
    operation="processing",
    details={"error_type": "MemoryError", "memory_used_mb": 2048}
)
```

### 5. FastAPI Integration

```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database.models import (
    CountingJob, create_job, get_job_by_id, 
    update_job_status, store_count_result, list_jobs
)
from database.db_session import get_db_session

router = APIRouter()

@router.post("/jobs")
def create_new_job(
    job_data: JobCreateRequest,
    db: Session = Depends(get_db_session)
):
    """Create a new counting job."""
    try:
        job = create_job(
            session=db,
            job_id=job_data.job_id,
            video_path=job_data.video_path,
            original_filename=job_data.original_filename,
            file_size_mb=job_data.file_size_mb
        )
        return job.to_dict()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db_session)):
    """Get a specific job."""
    job = get_job_by_id(db, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()

@router.put("/jobs/{job_id}/status")
def update_job(
    job_id: str, 
    status_data: StatusUpdateRequest,
    db: Session = Depends(get_db_session)
):
    """Update job status."""
    job = update_job_status(
        session=db,
        job_id=job_id,
        status=status_data.status,
        error_message=status_data.error_message
    )
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job.to_dict()

@router.get("/jobs")
def list_all_jobs(
    status: Optional[str] = None,
    limit: int = 20,
    db: Session = Depends(get_db_session)
):
    """List jobs with optional filtering."""
    jobs = list_jobs(db, status=status, limit=limit)
    return jobs
```

## Database Schema

### counting_jobs Table

```sql
CREATE TABLE counting_jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id VARCHAR(50) UNIQUE NOT NULL,
    video_path VARCHAR(500) NOT NULL,
    original_filename VARCHAR(255),
    file_size_mb FLOAT,
    status VARCHAR(20) DEFAULT 'uploaded',
    celery_task_id VARCHAR(100),
    confidence_threshold FLOAT DEFAULT 0.5,
    enable_tracking BOOLEAN DEFAULT TRUE,
    enable_temporal_averaging BOOLEAN DEFAULT TRUE,
    shrimp_count INTEGER,
    frames_processed INTEGER,
    processing_time FLOAT,
    error_message TEXT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    queued_time DATETIME,
    processing_start_time DATETIME,
    completed_time DATETIME,
    metadata_json JSON,
    INDEX idx_job_id (job_id),
    INDEX idx_status (status)
);
```

### job_results Table

```sql
CREATE TABLE job_results (
    result_id VARCHAR(50) PRIMARY KEY,
    job_id VARCHAR(50) NOT NULL,
    total_shrimp_count INTEGER NOT NULL,
    frame_analysis JSON,
    tracking_data JSON,
    confidence_scores JSON,
    total_frames INTEGER NOT NULL,
    processed_frames INTEGER NOT NULL,
    skipped_frames INTEGER DEFAULT 0,
    processing_duration FLOAT NOT NULL,
    detection_accuracy FLOAT,
    tracking_accuracy FLOAT,
    temporal_consistency FLOAT,
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_job_id (job_id)
);
```

### job_logs Table

```sql
CREATE TABLE job_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id VARCHAR(50) NOT NULL,
    log_level VARCHAR(10) NOT NULL,
    message TEXT NOT NULL,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    operation VARCHAR(50),
    details JSON,
    INDEX idx_job_id (job_id)
);
```

## Performance Considerations

### 1. Indexing Strategy
- **Primary Keys**: All tables have primary key indexes
- **Unique Constraints**: `job_id` in `counting_jobs` is unique
- **Status Indexes**: `status` field is indexed for fast filtering
- **Job ID Indexes**: `job_id` fields are indexed for joins and lookups

### 2. Query Optimization
- Use `list_jobs()` with status filtering for efficient queries
- Use `get_job_with_results()` for single queries with joins
- Avoid N+1 queries by using proper eager loading when needed

### 3. Transaction Management
- All CRUD functions handle transactions automatically
- Rollback on exceptions to maintain data consistency
- Session refresh for updated objects

### 4. Memory Management
- Use pagination with `limit` parameter for large result sets
- Consider streaming for very large datasets
- Proper session cleanup after operations

## Error Handling

### 1. Database Errors
```python
try:
    job = create_job(session, job_id, video_path)
except SQLAlchemyError as e:
    logger.error(f"Database error: {e}")
    session.rollback()
    raise
```

### 2. Validation Errors
```python
try:
    job = CountingJob(job_id="test", status="invalid_status")
except ValueError as e:
    logger.error(f"Validation error: {e}")
```

### 3. Constraint Violations
```python
try:
    job = create_job(session, "existing_job_id", "/path/video.mp4")
except IntegrityError as e:
    logger.error(f"Constraint violation: {e}")
    session.rollback()
```

## Migration and Deployment

### 1. Database Initialization
```python
from database.models import init_database
from sqlalchemy import create_engine

# Initialize database
engine = create_engine("postgresql://user:pass@host:port/db")
init_database(engine)
```

### 2. Environment Setup
```bash
# Install dependencies
pip install sqlalchemy psycopg2-binary

# Set environment variables
export DATABASE_URL="postgresql://user:pass@host:port/db"
```

### 3. Docker Configuration
```yaml
version: '3.8'
services:
  postgres:
    image: postgres:13
    environment:
      POSTGRES_DB: shrimp_counting
      POSTGRES_USER: shrimp_user
      POSTGRES_PASSWORD: shrimp_password
    ports:
      - "5432:5432"
    volumes:
      - postgres_data:/var/lib/postgresql/data

  api:
    build: .
    environment:
      DATABASE_URL: postgresql://shrimp_user:shrimp_password@postgres:5432/shrimp_counting
    depends_on:
      - postgres

volumes:
  postgres_data:
```

This SQLAlchemy models implementation provides a robust, scalable, and maintainable foundation for the shrimp counting system's database layer, with comprehensive validation, automatic timestamp management, and flexible data storage capabilities.