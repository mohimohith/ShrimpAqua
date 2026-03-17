# Docker Deployment Guide for Shrimp Counting Backend

This guide provides comprehensive instructions for containerizing and deploying the shrimp counting backend using Docker.

## Overview

The Docker setup includes:
- **Multi-stage Dockerfile** for optimized image size
- **GPU support** with CUDA-compatible PyTorch
- **Production-ready** configuration with health checks
- **Complete docker-compose** setup with all dependencies
- **Security best practices** with non-root user

## Quick Start

### 1. Build and Run with Docker Compose

```bash
# Build all services
docker-compose build

# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### 2. Build and Run Individual Services

```bash
# Build the main application
docker build -t shrimp-counting:latest .

# Run API server
docker run -d \
  --name shrimp-api \
  -p 8000:8000 \
  -v ./uploads:/app/uploads \
  -v ./results:/app/results \
  -v ./logs:/app/logs \
  shrimp-counting:latest

# Run with GPU support
docker run -d \
  --name shrimp-api-gpu \
  --gpus all \
  -p 8000:8000 \
  -v ./uploads:/app/uploads \
  -v ./results:/app/results \
  -v ./logs:/app/logs \
  shrimp-counting:latest
```

## Dockerfile Architecture

### Multi-Stage Build

The Dockerfile uses a multi-stage approach for optimization:

1. **Base Stage**: System dependencies and user setup
2. **Dependencies Stage**: Python package installation
3. **GPU Stage**: CUDA-compatible PyTorch (optional)
4. **CPU Stage**: CPU-only PyTorch (default)
5. **App Stage**: Application code and final configuration

### GPU Support

The Dockerfile supports both CPU and GPU inference:

```bash
# Build with GPU support
docker build --target gpu -t shrimp-counting:gpu .

# Build with CPU-only (default)
docker build --target cpu -t shrimp-counting:cpu .
```

### Image Optimization

- **Slim base image**: `python:3.11-slim`
- **Multi-stage builds**: Separate dependency and application stages
- **Layer caching**: Requirements copied before source code
- **Clean installation**: Remove cache and temporary files
- **Non-root user**: Security best practices

## Docker Compose Services

### Core Services

1. **API Server** (`api`)
   - FastAPI application server
   - Port 8000 exposed
   - Health check enabled
   - Volume mounts for data persistence

2. **Celery Worker** (`worker`)
   - Background task processing
   - 2 worker processes by default
   - Same environment as API server

3. **Redis** (`redis`)
   - Celery broker and caching
   - Data persistence with volumes
   - Memory optimization (256MB limit)

4. **PostgreSQL** (`postgres`)
   - Primary database
   - Data persistence with volumes
   - UTF-8 encoding support

### Optional Services

5. **Nginx** (`nginx`)
   - Reverse proxy and load balancing
   - SSL/TLS termination
   - Static file serving

6. **Prometheus** (`prometheus`)
   - Metrics collection and monitoring
   - 200-hour data retention
   - Health check monitoring

7. **Grafana** (`grafana`)
   - Visualization and dashboards
   - Pre-configured data sources
   - Admin password: `admin`

## Environment Configuration

### Required Environment Variables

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

### Optional Configuration

```bash
# Model Configuration
MODEL_PATH=/app/models/yolov8n.pt
CONFIDENCE_THRESHOLD=0.5
IOU_THRESHOLD=0.5

# Storage Configuration
UPLOAD_DIR=/app/uploads
RESULTS_DIR=/app/results
TEMP_DIR=/app/temp

# Performance Configuration
MAX_WORKERS=4
BATCH_SIZE=32
FRAME_SKIP=1
```

## Production Deployment

### 1. Environment Setup

```bash
# Create environment file
cat > .env << EOF
ENVIRONMENT=production
LOG_LEVEL=INFO
DATABASE_PASSWORD=your_secure_password
EOF
```

### 2. SSL/TLS Configuration

```bash
# Generate SSL certificates
mkdir -p ssl
openssl req -x509 -nodes -days 365 -newkey rsa:2048 \
  -keyout ssl/nginx.key -out ssl/nginx.crt

# Update docker-compose.yml with SSL configuration
```

### 3. Database Initialization

```bash
# Create database initialization script
cat > scripts/init-db.sql << 'EOF'
-- Create extensions
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Create tables (if not using migrations)
-- This will be handled by SQLAlchemy migrations
EOF
```

### 4. Monitoring Setup

```bash
# Create Prometheus configuration
mkdir -p monitoring/prometheus
cat > monitoring/prometheus.yml << 'EOF'
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'shrimp-api'
    static_configs:
      - targets: ['api:8000']
    metrics_path: '/metrics'
    scrape_interval: 30s

  - job_name: 'redis'
    static_configs:
      - targets: ['redis:6379']

  - job_name: 'postgres'
    static_configs:
      - targets: ['postgres:5432']
EOF
```

## GPU Deployment

### NVIDIA Docker Setup

```bash
# Install NVIDIA Docker runtime
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update
sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### GPU-Enabled Docker Compose

```yaml
# Add to docker-compose.yml
services:
  api:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6"

  worker:
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - TORCH_CUDA_ARCH_LIST="6.0;6.1;7.0;7.5;8.0;8.6"
```

### GPU Performance Optimization

```bash
# Build GPU-optimized image
docker build --target gpu -t shrimp-counting:gpu .

# Run with GPU
docker run --gpus all shrimp-counting:gpu

# Monitor GPU usage
docker run --gpus all nvidia/cuda:11.0-base nvidia-smi
```

## Development Workflow

### 1. Local Development

```bash
# Build development image
docker build -t shrimp-counting:dev .

# Run with volume mounts for development
docker run -it --rm \
  -v $(pwd):/app \
  -v /app/node_modules \
  -p 8000:8000 \
  shrimp-counting:dev
```

### 2. Testing

```bash
# Run tests in container
docker run --rm shrimp-counting:latest python -m pytest

# Run specific test
docker run --rm shrimp-counting:latest python -m pytest tests/test_api.py

# Run with coverage
docker run --rm -v $(pwd)/coverage:/app/coverage shrimp-counting:latest \
  python -m pytest --cov=api --cov-report=html
```

### 3. Debugging

```bash
# Interactive debugging
docker exec -it shrimp-api /bin/bash

# View logs
docker logs shrimp-api

# Monitor resource usage
docker stats shrimp-api

# Check health status
docker inspect --format='{{.State.Health}}' shrimp-api
```

## Performance Optimization

### 1. Image Size Optimization

```dockerfile
# Use multi-stage builds
FROM python:3.11-slim as builder
# Install dependencies
FROM python:3.11-slim as runtime
# Copy only required files
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
```

### 2. Runtime Optimization

```yaml
# docker-compose.yml optimizations
services:
  api:
    deploy:
      resources:
        limits:
          cpus: '2.0'
          memory: 2G
        reservations:
          cpus: '1.0'
          memory: 1G
    environment:
      - PYTHONOPTIMIZE=1
      - PYTHONDONTWRITEBYTECODE=1
```

### 3. Database Optimization

```yaml
# PostgreSQL optimizations
postgres:
  environment:
    - POSTGRES_SHARED_BUFFERS=256MB
    - POSTGRES_EFFECTIVE_CACHE_SIZE=1GB
    - POSTGRES_MAINTENANCE_WORK_MEM=64MB
    - POSTGRES_CHECKPOINT_COMPLETION_TARGET=0.9
    - POSTGRES_WAL_BUFFERS=16MB
    - POSTGRES_DEFAULT_STATISTICS_TARGET=100
```

## Security Best Practices

### 1. Non-Root User

```dockerfile
# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser
USER appuser
```

### 2. Secrets Management

```bash
# Use Docker secrets or external secret management
docker secret create db_password /path/to/password/file
docker secret create api_key /path/to/api_key/file
```

### 3. Network Security

```yaml
# Restrict network access
networks:
  shrimp-network:
    driver: bridge
    driver_opts:
      com.docker.network.bridge.name: shrimp0
      com.docker.network.bridge.enable_icc: false
      com.docker.network.bridge.enable_ip_masquerade: true
```

### 4. Image Security

```bash
# Scan for vulnerabilities
docker scan shrimp-counting:latest

# Use trusted base images
FROM python:3.11-slim@sha256:abc123...

# Regular updates
docker pull python:3.11-slim
docker build --no-cache -t shrimp-counting:latest .
```

## Monitoring and Logging

### 1. Application Metrics

```python
# Add to FastAPI application
from prometheus_fastapi_instrumentator import Instrumentator

instrumentator = Instrumentator().instrument(app)
instrumentator.expose(app)
```

### 2. Log Aggregation

```yaml
# Configure log drivers
services:
  api:
    logging:
      driver: "json-file"
      options:
        max-size: "10m"
        max-file: "3"
```

### 3. Health Checks

```yaml
# Docker health checks
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
  interval: 30s
  timeout: 10s
  retries: 3
  start_period: 40s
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
   sudo chown -R 1000:1000 ./uploads
   sudo chown -R 1000:1000 ./results
   ```

3. **Database Connection Failed**
   ```bash
   # Check database status
   docker-compose logs postgres
   
   # Verify environment variables
   docker-compose exec api env | grep DATABASE
   ```

4. **GPU Not Detected**
   ```bash
   # Check NVIDIA Docker
   docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi
   
   # Verify CUDA installation
   docker run --rm --gpus all shrimp-counting:gpu python -c "import torch; print(torch.cuda.is_available())"
   ```

### Debug Commands

```bash
# View container logs
docker-compose logs --tail=100 api

# Execute commands in running container
docker-compose exec api bash

# Check container status
docker-compose ps

# View resource usage
docker stats

# Inspect container configuration
docker inspect shrimp-api
```

## Deployment Checklist

- [ ] Build optimized Docker images
- [ ] Configure environment variables
- [ ] Set up SSL/TLS certificates
- [ ] Configure database and Redis
- [ ] Set up monitoring and logging
- [ ] Configure backup strategies
- [ ] Test health checks and restart policies
- [ ] Verify security configurations
- [ ] Set up CI/CD pipeline
- [ ] Document deployment procedures

This Docker deployment setup provides a production-ready, scalable, and maintainable infrastructure for the shrimp counting backend system.