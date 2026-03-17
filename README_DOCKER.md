# Shrimp Counting System - Docker Deployment

This document provides instructions for deploying the shrimp counting system using Docker Compose.

## Overview

The docker-compose configuration includes all necessary services for a complete shrimp counting system:

- **FastAPI Backend** (`api`): Main application server on port 8000
- **Celery Worker** (`worker`): Background task processing
- **Redis** (`redis`): Message broker and caching on port 6379
- **PostgreSQL** (`postgres`): Database on port 5432

## Quick Start

### 1. Prerequisites

- Docker and Docker Compose installed
- At least 4GB RAM available
- Port 8000, 5432, and 6379 available on host

### 2. Environment Setup

Create an environment file for sensitive configuration:

```bash
cat > .env << EOF
# Database Configuration
DATABASE_PASSWORD=your_secure_password_here

# Optional: Custom model path
# MODEL_PATH=/app/models/custom_model.pt

# Optional: Performance tuning
# MAX_WORKERS=4
# BATCH_SIZE=32
EOF
```

### 3. Directory Structure

Create required directories:

```bash
mkdir -p data/postgres data/redis uploads results logs storage models
```

### 4. Start the System

```bash
# Build and start all services
docker-compose up --build -d

# View logs
docker-compose logs -f

# Check service status
docker-compose ps
```

## Service Configuration

### FastAPI Backend (`api`)

- **Port**: 8000
- **Purpose**: Main API server for video upload and result retrieval
- **Environment Variables**:
  - `DATABASE_HOST=postgres`
  - `REDIS_HOST=redis`
  - `CELERY_BROKER_URL=redis://redis:6379/0`
  - `MODEL_PATH=/app/models/yolov8n.pt`

### Celery Worker (`worker`)

- **Purpose**: Processes background tasks (video analysis, shrimp counting)
- **Command**: `celery -A workers.async_tasks worker --loglevel=info --concurrency=2`
- **Concurrency**: 2 worker processes by default
- **Environment**: Same as API service

### Redis (`redis`)

- **Port**: 6379
- **Purpose**: Celery broker and caching
- **Memory Limit**: 256MB with LRU eviction
- **Persistence**: AOF enabled

### PostgreSQL (`postgres`)

- **Port**: 5432
- **Purpose**: Primary database for job tracking and results
- **Database**: `shrimp_counting`
- **User**: `shrimp_user`
- **Password**: `shrimp_password` (configurable via `.env`)

## Environment Variables

### Required Variables

```bash
# Application
ENVIRONMENT=production
LOG_LEVEL=INFO

# Database
DATABASE_HOST=postgres
DATABASE_PORT=5432
DATABASE_USERNAME=shrimp_user
DATABASE_PASSWORD=shrimp_password
DATABASE_NAME=shrimp_counting

# Redis
REDIS_HOST=redis
REDIS_PORT=6379

# Celery
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/1
```

### Optional Variables

```bash
# Model Configuration
MODEL_PATH=/app/models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.5
IOU_THRESHOLD=0.5

# Storage Configuration
UPLOAD_DIR=/app/uploads
RESULTS_DIR=/app/results
TEMP_DIR=/app/temp
STORAGE_DIR=/app/storage

# Performance Configuration
MAX_WORKERS=4
BATCH_SIZE=32
FRAME_SKIP=1
```

## Persistent Volumes

The system uses persistent volumes for data storage:

- **Database**: `data/postgres` - PostgreSQL data files
- **Redis**: `data/redis` - Redis data files
- **Uploads**: `uploads` - User uploaded videos
- **Results**: `results` - Processing results
- **Logs**: `logs` - Application logs
- **Storage**: `storage` - Temporary processing files
- **Models**: `models` - ML model files

## Scaling Celery Workers

To scale the number of Celery workers:

```bash
# Scale to 4 workers
docker-compose up --scale worker=4 -d

# Scale to 1 worker
docker-compose up --scale worker=1 -d

# Check worker status
docker-compose ps worker
```

## Health Checks

Each service includes health checks:

- **API**: HTTP health endpoint at `/health`
- **Redis**: Redis ping command
- **PostgreSQL**: Database connection check
- **Worker**: Depends on API and Redis health

## Monitoring

### Service Status

```bash
# View all services
docker-compose ps

# View specific service
docker-compose ps api
```

### Logs

```bash
# View all logs
docker-compose logs -f

# View specific service logs
docker-compose logs -f api

# View last 100 lines
docker-compose logs --tail=100 api
```

### Resource Usage

```bash
# View resource usage
docker stats

# View specific container
docker stats shrimp-counting_api_1
```

## API Usage

### Health Check

```bash
curl http://localhost:8000/health
```

### Upload Video

```bash
curl -X POST "http://localhost:8000/api/v1/counting/start-counting" \
  -H "accept: application/json" \
  -F "video_file=@your_video.mp4"
```

### Get Results

```bash
curl "http://localhost:8000/api/v1/counting/result/{job_id}"
```

## Troubleshooting

### Common Issues

1. **Port Already in Use**
   ```bash
   # Check port usage
   sudo lsof -i :8000
   
   # Stop conflicting services
   sudo systemctl stop apache2
   ```

2. **Permission Denied**
   ```bash
   # Fix volume permissions
   sudo chown -R 1000:1000 data uploads results logs storage
   ```

3. **Database Connection Failed**
   ```bash
   # Check database status
   docker-compose logs postgres
   
   # Verify environment variables
   docker-compose exec api env | grep DATABASE
   ```

4. **Worker Not Processing**
   ```bash
   # Check worker logs
   docker-compose logs worker
   
   # Restart worker
   docker-compose restart worker
   ```

### Debug Commands

```bash
# Enter API container
docker-compose exec api bash

# Enter worker container
docker-compose exec worker bash

# Check Redis status
docker-compose exec redis redis-cli ping

# Check PostgreSQL status
docker-compose exec postgres pg_isready -U shrimp_user -d shrimp_counting

# View container configuration
docker inspect shrimp-counting_api_1
```

## Production Deployment

### Security Considerations

1. **Change Default Passwords**
   ```bash
   # Update in .env file
   DATABASE_PASSWORD=your_secure_password
   ```

2. **Enable SSL/TLS**
   - Configure reverse proxy (nginx) with SSL
   - Update API to use HTTPS

3. **Firewall Configuration**
   ```bash
   # Allow only necessary ports
   sudo ufw allow 8000/tcp
   sudo ufw deny 5432/tcp  # Block direct database access
   sudo ufw deny 6379/tcp  # Block direct Redis access
   ```

### Performance Tuning

1. **Adjust Worker Concurrency**
   ```bash
   # Scale workers based on CPU cores
   docker-compose up --scale worker=4 -d
   ```

2. **Memory Optimization**
   - Monitor memory usage with `docker stats`
   - Adjust worker concurrency if memory is limited

3. **Database Optimization**
   - Monitor database performance
   - Consider connection pooling for high load

### Backup Strategy

1. **Database Backup**
   ```bash
   # Backup database
   docker-compose exec postgres pg_dump -U shrimp_user shrimp_counting > backup.sql
   
   # Restore database
   docker-compose exec postgres psql -U shrimp_user -d shrimp_counting < backup.sql
   ```

2. **Data Backup**
   ```bash
   # Backup uploads and results
   tar -czf backup_data.tar.gz uploads results logs storage
   ```

## Development

### Local Development

```bash
# Build development images
docker-compose build --no-cache

# Run with volume mounts for development
docker-compose up -d

# View logs during development
docker-compose logs -f
```

### Testing

```bash
# Run tests in containers
docker-compose exec api python -m pytest

# Run specific test
docker-compose exec api python -m pytest tests/test_api.py
```

## Commands Reference

### Docker Compose Commands

```bash
# Build all services
docker-compose build

# Start all services
docker-compose up -d

# Start with build
docker-compose up --build -d

# Stop all services
docker-compose down

# Stop and remove volumes
docker-compose down -v

# View logs
docker-compose logs -f

# View service status
docker-compose ps

# Restart services
docker-compose restart

# Scale workers
docker-compose up --scale worker=4 -d
```

### Docker Commands

```bash
# View container logs
docker logs container_name

# Execute command in container
docker exec -it container_name command

# View resource usage
docker stats

# View container details
docker inspect container_name

# Remove unused images
docker image prune

# Remove unused volumes
docker volume prune
```

This docker-compose setup provides a complete, production-ready deployment of the shrimp counting system with proper service isolation, persistent storage, and scalability options.