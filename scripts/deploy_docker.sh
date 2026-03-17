#!/bin/bash

# Shrimp Counting Backend Docker Deployment Script
# This script provides automated deployment options for Docker containers

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
IMAGE_NAME="shrimp-counting"
CONTAINER_PREFIX="shrimp"
COMPOSE_FILE="docker-compose.yml"
ENV_FILE=".env"

# Functions
log_info() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

log_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

log_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install Docker first."
        exit 1
    fi
    
    # Check Docker Compose
    if ! command -v docker-compose &> /dev/null; then
        log_error "Docker Compose is not installed. Please install Docker Compose first."
        exit 1
    fi
    
    # Check if Docker daemon is running
    if ! docker info &> /dev/null; then
        log_error "Docker daemon is not running. Please start Docker."
        exit 1
    fi
    
    log_success "Prerequisites check passed"
}

create_directories() {
    log_info "Creating necessary directories..."
    
    mkdir -p uploads results logs storage/videos temp
    
    # Set proper permissions
    sudo chown -R 1000:1000 uploads results logs storage temp 2>/dev/null || true
    
    log_success "Directories created"
}

create_env_file() {
    if [ ! -f "$ENV_FILE" ]; then
        log_info "Creating environment file..."
        
        cat > "$ENV_FILE" << EOF
# Application Configuration
ENVIRONMENT=production
LOG_LEVEL=INFO

# Database Configuration
DATABASE_HOST=postgres
DATABASE_PORT=5432
DATABASE_USERNAME=shrimp_user
DATABASE_PASSWORD=your_secure_password_here
DATABASE_NAME=shrimp_counting

# Redis Configuration
REDIS_HOST=redis
REDIS_PORT=6379

# Celery Configuration
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/1

# Model Configuration (Optional)
# MODEL_PATH=/app/models/yolov8n.pt
# CONFIDENCE_THRESHOLD=0.5
# IOU_THRESHOLD=0.5

# Storage Configuration (Optional)
# UPLOAD_DIR=/app/uploads
# RESULTS_DIR=/app/results
# TEMP_DIR=/app/temp

# Performance Configuration (Optional)
# MAX_WORKERS=4
# BATCH_SIZE=32
# FRAME_SKIP=1
EOF
        
        log_success "Environment file created: $ENV_FILE"
        log_warning "Please update the database password in $ENV_FILE"
    else
        log_info "Environment file already exists"
    fi
}

build_images() {
    log_info "Building Docker images..."
    
    # Build with cache
    docker-compose build --no-cache
    
    log_success "Docker images built successfully"
}

build_gpu_images() {
    log_info "Building GPU-enabled Docker images..."
    
    # Check if NVIDIA Docker is available
    if ! docker run --rm --gpus all nvidia/cuda:11.0-base nvidia-smi &> /dev/null; then
        log_error "NVIDIA Docker is not available. Please install NVIDIA Docker runtime."
        exit 1
    fi
    
    # Build GPU images
    docker build --target gpu -t "${IMAGE_NAME}:gpu" .
    
    log_success "GPU-enabled Docker images built successfully"
}

start_services() {
    log_info "Starting services..."
    
    docker-compose up -d
    
    # Wait for services to be ready
    log_info "Waiting for services to be ready..."
    sleep 10
    
    # Check service health
    check_service_health
    
    log_success "Services started successfully"
}

stop_services() {
    log_info "Stopping services..."
    
    docker-compose down
    
    log_success "Services stopped"
}

restart_services() {
    log_info "Restarting services..."
    
    docker-compose restart
    
    log_success "Services restarted"
}

check_service_health() {
    log_info "Checking service health..."
    
    # Check API health
    if curl -f http://localhost:8000/health &> /dev/null; then
        log_success "API service is healthy"
    else
        log_warning "API service health check failed"
    fi
    
    # Check Redis
    if docker-compose exec redis redis-cli ping &> /dev/null; then
        log_success "Redis service is healthy"
    else
        log_warning "Redis service health check failed"
    fi
    
    # Check PostgreSQL
    if docker-compose exec postgres pg_isready -U shrimp_user -d shrimp_counting &> /dev/null; then
        log_success "PostgreSQL service is healthy"
    else
        log_warning "PostgreSQL service health check failed"
    fi
}

show_logs() {
    log_info "Showing service logs..."
    
    docker-compose logs -f --tail=100
}

show_status() {
    log_info "Service status:"
    docker-compose ps
    
    log_info "Resource usage:"
    docker stats --no-stream
}

clean_up() {
    log_info "Cleaning up..."
    
    # Stop and remove containers
    docker-compose down
    
    # Remove images
    docker-compose down --rmi all
    
    # Remove volumes (optional)
    read -p "Remove data volumes? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        docker-compose down -v
        log_info "Data volumes removed"
    fi
    
    log_success "Cleanup completed"
}

show_help() {
    echo "Shrimp Counting Backend Docker Deployment Script"
    echo ""
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo "Commands:"
    echo "  build              Build Docker images"
    echo "  build-gpu          Build GPU-enabled Docker images"
    echo "  start              Start all services"
    echo "  stop               Stop all services"
    echo "  restart            Restart all services"
    echo "  deploy             Full deployment (build + start)"
    echo "  deploy-gpu         Full GPU deployment (build-gpu + start)"
    echo "  logs               Show service logs"
    echo "  status             Show service status"
    echo "  health             Check service health"
    echo "  clean              Clean up containers and images"
    echo "  clean-all          Clean up everything including volumes"
    echo "  help               Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 deploy          # Full deployment"
    echo "  $0 deploy-gpu      # GPU deployment"
    echo "  $0 logs            # View logs"
    echo "  $0 status          # Check status"
    echo ""
}

# Main execution
main() {
    case "${1:-help}" in
        "build")
            check_prerequisites
            create_directories
            create_env_file
            build_images
            ;;
        "build-gpu")
            check_prerequisites
            create_directories
            create_env_file
            build_gpu_images
            ;;
        "start")
            check_prerequisites
            create_directories
            create_env_file
            start_services
            ;;
        "stop")
            check_prerequisites
            stop_services
            ;;
        "restart")
            check_prerequisites
            restart_services
            ;;
        "deploy")
            check_prerequisites
            create_directories
            create_env_file
            build_images
            start_services
            ;;
        "deploy-gpu")
            check_prerequisites
            create_directories
            create_env_file
            build_gpu_images
            start_services
            ;;
        "logs")
            check_prerequisites
            show_logs
            ;;
        "status")
            check_prerequisites
            show_status
            ;;
        "health")
            check_prerequisites
            check_service_health
            ;;
        "clean")
            check_prerequisites
            clean_up
            ;;
        "clean-all")
            check_prerequisites
            clean_up
            ;;
        "help"|*)
            show_help
            ;;
    esac
}

# Run main function with all arguments
main "$@"