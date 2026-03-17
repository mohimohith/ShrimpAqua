# PostgreSQL Database Implementation Guide

This guide explains the implementation of the PostgreSQL database layer for the shrimp counting backend using SQLAlchemy ORM.

## Overview

The database layer provides robust PostgreSQL connectivity with SQLAlchemy ORM, featuring connection pooling, automatic reconnection, and FastAPI integration. The implementation supports comprehensive job management, result storage, and monitoring capabilities.

## Architecture

```
FastAPI Application → Database Session → SQLAlchemy ORM → PostgreSQL Database
```

### Components

1. **Database Session Manager** (`database/db_session.py`)
   - PostgreSQL connection management
   - Connection pooling with SQLAlchemy
   - Automatic reconnection and validation
   - FastAPI dependency injection support

2. **Database Models** (`database/models.py`)
   - SQLAlchemy ORM models for job and result storage
   - Comprehensive field definitions
   - JSON field support for flexible data storage

3. **PostgreSQL Repository** (`database/postgres_job_repository.py`)
   - Full CRUD operations for job management
   - Result storage and retrieval
   - Health monitoring and cleanup operations

4. **Configuration** (`core/config.py`)
   - PostgreSQL-specific configuration settings
   - Connection pooling parameters
   - Environment variable support

## Database Session Management

### Core Features

#### 1. Connection Pooling
```python
# PostgreSQL connection settings
poolclass=QueuePool,
pool_size=10,                    # Base connection pool size
max_overflow=20,                 # Maximum overflow connections
pool_timeout=30,                 # Connection timeout in seconds
pool_recycle=3600,              # Pool recycle time (1 hour)
pool_pre_ping=True,             # Automatic connection validation
```

#### 2. Automatic Reconnection
```python
# Connection validation and reconnection
connect_args={
    "connect_timeout": 10,
    "application_name": "shrimp_counting_api",
    "options": "-c statement_timeout=30000"  # 30 second statement timeout
}
```

#### 3. FastAPI Integration
```python
def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency for database sessions."""
    try:
        with db_manager.get_session_context() as session:
            yield session
    except Exception as e:
        logger.error(f"Database session dependency error: {e}")
        raise
```

### Usage in FastAPI Endpoints

```python
from fastapi import Depends
from sqlalchemy.orm import Session
from database.db_session import get_db_session

@app.get("/jobs")
def get_jobs(db: Session = Depends(get_db_session)):
    # Use db session for database operations
    jobs = db.query(JobModel).all()
    return jobs
```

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

### JobResult Model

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

## PostgreSQL Repository

### Core Methods

#### 1. Job Management
```python
def create_job(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
    """Create a new job."""
    
def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
    """Get a job by ID."""
    
def update_job(self, job_id: str, updates: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Update a job."""
    
def delete_job(self, job_id: str) -> bool:
    """Delete a job."""
```

#### 2. Status Management
```python
def update_job_status(self, job_id: str, status: str, metadata: Optional[Dict[str, Any]] = None) -> bool:
    """Update job status with automatic timestamp management."""
```

#### 3. Result Management
```python
def store_job_results(self, job_id: str, results: Dict[str, Any]) -> bool:
    """Store comprehensive job results."""
    
def get_job_results(self, job_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve job results with detailed analysis."""
```

#### 4. Monitoring and Cleanup
```python
def get_old_jobs(self, max_age_days: int = 7) -> List[Dict[str, Any]]:
    """Get old jobs for cleanup."""
    
def health_check(self) -> Dict[str, Any]:
    """Perform database health check."""
```

## Configuration

### Environment Variables

```bash
# PostgreSQL Connection
DB_HOST=localhost
DB_PORT=5432
DB_USERNAME=shrimp_user
DB_PASSWORD=shrimp_password
DB_NAME=shrimp_counting

# Connection Pooling
DB_POOL_SIZE=10
DB_MAX_OVERFLOW=20
DB_POOL_TIMEOUT=30
DB_POOL_RECYCLE=3600
DB_CONNECT_TIMEOUT=10

# Logging
DB_ECHO=false
DB_ECHO_POOL=false
```

### Configuration Class

```python
class DatabaseConfig(BaseModel):
    """Database configuration settings for PostgreSQL."""
    
    # PostgreSQL connection settings
    host: str = Field(default="localhost", description="Database host")
    port: int = Field(default=5432, description="Database port")
    username: str = Field(default="shrimp_user", description="Database username")
    password: str = Field(default="shrimp_password", description="Database password")
    db_name: str = Field(default="shrimp_counting", description="Database name")
    
    # Connection pooling settings
    pool_size: int = Field(default=10, description="Connection pool size")
    max_overflow: int = Field(default=20, description="Maximum overflow connections")
    pool_timeout: int = Field(default=30, description="Pool connection timeout in seconds")
    pool_recycle: int = Field(default=3600, description="Pool recycle time in seconds")
    connect_timeout: int = Field(default=10, description="Connection timeout in seconds")
    
    # Logging settings
    echo: bool = Field(default=False, description="Enable SQL query logging")
    echo_pool: bool = Field(default=False, description="Enable pool logging")
```

## Usage Examples

### 1. Service Integration

```python
from database.postgres_job_repository import create_postgres_job_repository

class JobService:
    def __init__(self):
        self.repository = create_postgres_job_repository()
    
    def create_job(self, job_data: Dict[str, Any]) -> Dict[str, Any]:
        return self.repository.create_job(job_data)
    
    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        return self.repository.get_job(job_id)
```

### 2. FastAPI Endpoint Integration

```python
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from database.db_session import get_db_session
from database.postgres_job_repository import PostgresJobRepository

router = APIRouter()
repository = PostgresJobRepository()

@router.get("/jobs/{job_id}")
def get_job(job_id: str, db: Session = Depends(get_db_session)):
    job = repository.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job
```

### 3. Health Monitoring

```python
from database.db_session import health_check

@app.get("/health/database")
def database_health():
    return health_check()
```

### 4. Raw Query Execution

```python
from database.db_session import execute_raw_query

def get_job_statistics():
    query = """
        SELECT status, COUNT(*) as count
        FROM counting_jobs
        GROUP BY status
    """
    result = execute_raw_query(query)
    return result.fetchall()
```

## Performance Optimization

### 1. Connection Pooling
- **Pool Size**: 10 base connections
- **Max Overflow**: 20 additional connections
- **Pool Timeout**: 30 seconds
- **Pool Recycle**: 1 hour (3600 seconds)

### 2. Connection Validation
- **Pre-ping**: Enabled for automatic connection validation
- **Statement Timeout**: 30 seconds to prevent long-running queries
- **Connection Timeout**: 10 seconds for new connections

### 3. Indexing Strategy
- **Primary Keys**: All tables have primary key indexes
- **Status Indexes**: Job status fields are indexed for fast filtering
- **Timestamp Indexes**: Created/updated timestamps are indexed for sorting

### 4. Query Optimization
- **Session Context**: Automatic session management with context managers
- **Transaction Handling**: Automatic commit/rollback on exceptions
- **Lazy Loading**: Efficient loading of related data

## Error Handling

### 1. Database Errors
```python
try:
    job = repository.get_job(job_id)
except SQLAlchemyError as e:
    logger.error(f"Database error: {e}")
    raise HTTPException(status_code=500, detail="Database error")
```

### 2. Connection Errors
```python
try:
    with db_manager.get_session_context() as session:
        # Database operations
        pass
except DisconnectionError:
    logger.warning("Database connection lost, attempting reconnection")
    # Automatic reconnection handled by SQLAlchemy
```

### 3. Validation Errors
```python
try:
    job_data = JobCreateSchema(**request_data)
    job = repository.create_job(job_data.dict())
except ValidationError as e:
    logger.error(f"Validation error: {e}")
    raise HTTPException(status_code=400, detail="Invalid job data")
```

## Monitoring and Logging

### 1. Connection Events
```python
@event.listens_for(engine, "connect")
def receive_connect(dbapi_connection, connection_record):
    logger.debug("New database connection established")

@event.listens_for(engine, "close")
def receive_close(dbapi_connection, connection_record):
    logger.debug("Database connection closed")
```

### 2. Health Check
```python
def health_check() -> dict:
    """Perform database health check."""
    try:
        # Test connection
        with db_manager.engine.connect() as connection:
            result = connection.execute(text("SELECT version()"))
            postgres_version = result.scalar()
            
            # Get pool status
            pool_status = {
                "pool_size": db_manager.engine.pool.size(),
                "checked_in": db_manager.engine.pool.checkedin(),
                "checked_out": db_manager.engine.pool.checkedout(),
                "overflow": db_manager.engine.pool.overflow()
            }
            
            return {
                "status": "healthy",
                "database": "PostgreSQL",
                "version": postgres_version,
                "pool_status": pool_status,
                "timestamp": time.time()
            }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": time.time()
        }
```

### 3. Performance Metrics
```python
# Connection pool metrics
pool_size = db_manager.engine.pool.size()
checked_in = db_manager.engine.pool.checkedin()
checked_out = db_manager.engine.pool.checkedout()
overflow = db_manager.engine.pool.overflow()

# Query performance
start_time = time.time()
result = session.query(CountingJob).filter(CountingJob.status == "completed").all()
query_time = time.time() - start_time
logger.info(f"Query completed in {query_time:.2f} seconds")
```

## Migration and Deployment

### 1. Database Initialization
```python
from database.db_session import init_database
from database.models import init_database as init_models

# Initialize database connection
init_database()

# Create tables
init_models(db_manager.engine)
```

### 2. Environment Setup
```bash
# Set environment variables
export DB_HOST=localhost
export DB_PORT=5432
export DB_USERNAME=shrimp_user
export DB_PASSWORD=shrimp_password
export DB_NAME=shrimp_counting
export DB_POOL_SIZE=10
export DB_MAX_OVERFLOW=20
```

### 3. Docker Configuration
```yaml
# docker-compose.yml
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
      DB_HOST: postgres
      DB_PORT: 5432
      DB_USERNAME: shrimp_user
      DB_PASSWORD: shrimp_password
      DB_NAME: shrimp_counting
    depends_on:
      - postgres

volumes:
  postgres_data:
```

This implementation provides a robust, scalable, and maintainable PostgreSQL database layer that integrates seamlessly with the shrimp counting system architecture.