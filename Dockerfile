# Multi-stage Dockerfile for Shrimp Counting Backend
# Stage 1: Base image with system dependencies
FROM python:3.11-slim as base

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive

# Install system dependencies
RUN apt-get update && apt-get install -y \
    # Core system utilities
    curl \
    wget \
    git \
    # Image processing dependencies
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    # Video processing dependencies
    libavcodec-dev \
    libavformat-dev \
    libswscale-dev \
    libv4l-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    # Build tools
    build-essential \
    cmake \
    pkg-config \
    # Clean up
    && rm -rf /var/lib/apt/lists/*

# Create non-root user for security
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set working directory
WORKDIR /app

# Stage 2: Dependencies installation
FROM base as dependencies

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
# Note: torch and torchvision will be installed conditionally based on CUDA availability
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir \
    fastapi==0.104.1 \
    uvicorn[standard]==0.24.0 \
    celery==5.3.4 \
    redis==5.0.1 \
    sqlalchemy==2.0.23 \
    pydantic==2.5.0 \
    pydantic-settings==2.1.0 \
    python-multipart==0.0.6 \
    python-dotenv==1.0.0 \
    opencv-python-headless==4.8.1.78 \
    numpy==1.24.4 \
    Pillow==10.1.0 \
    psutil==5.9.6 \
    requests==2.31.0 \
    aiofiles==22.1.0 \
    python-jose[cryptography]==3.3.0 \
    passlib[bcrypt]==1.7.4 \
    python-multipart==0.0.6 \
    email-validator==2.1.0 \
    && rm -rf /root/.cache/pip

# Stage 3: GPU-enabled build (optional)
FROM dependencies as gpu

# Install CUDA-compatible PyTorch and torchvision
# This will be used when running with NVIDIA Docker runtime
RUN pip install --no-cache-dir \
    torch==2.1.0+cu118 \
    torchvision==0.16.0+cu118 \
    --extra-index-url https://download.pytorch.org/whl/cu118

# Install additional GPU-accelerated dependencies
RUN pip install --no-cache-dir \
    nvidia-ml-py==12.4.0 \
    && rm -rf /root/.cache/pip

# Stage 4: CPU-only build (default)
FROM dependencies as cpu

# Install CPU-only PyTorch and torchvision
RUN pip install --no-cache-dir \
    torch==2.1.0 \
    torchvision==0.16.0 \
    --extra-index-url https://download.pytorch.org/whl/cpu

# Stage 5: Application build
FROM cpu as app

# Copy project files
COPY . .

# Create necessary directories
RUN mkdir -p /app/logs /app/uploads /app/results /app/temp /app/storage/videos

# Set proper permissions
RUN chown -R appuser:appuser /app

# Switch to non-root user
USER appuser

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command for API server
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port 8000"]

# Alternative commands can be overridden at runtime:
# For Celery worker: celery -A workers.async_tasks worker --loglevel=info
# For Redis server: redis-server
# For database migrations: python scripts/migrate.py