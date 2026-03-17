#!/bin/bash

# Shrimp Counting System Startup Script
# This script provides easy deployment and management of the docker-compose system

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Configuration
COMPOSE_FILE="docker-compose.yml"
ENV_FILE=".env"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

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
    
    mkdir -p data/postgres data/redis uploads results logs storage models
    
    # Set proper permissions
    sudo chown -R 1000:1000 data uploads results logs storage models 2>/dev/null || true
    
    log_success "Directories created"
}

create_env_file() {
    if [ ! -f "$ENV_FILE" ]; then
        log_info "Creating environment file..."
        
        cat > "$ENV_FILE" << EOF
# Database Configuration
DATABASE_PASSWORD=shrimp_password

# Optional: Custom model path
# MODEL_PATH=/app/models/custom_model.pt

# Optional: Performance tuning
# MAX_WORKERS=4
# BATCH_SIZE=32
EOF
        
        log_success "Environment file created: $ENV_FILE"
    else
        log_info "Environment file already exists"
    fi
}

start_system() {
    log_info "Starting shrimp counting system..."
    
    # Build and start all services
    docker-compose up --build -d
    
    # Wait for services to be ready
    log_info "Waiting for services to be ready..."
    sleep 15
    
    # Check service health
    check_health
    
    log_success "System started successfully"
    log_info "API available at: http://localhost:8000"
    log_info "Use 'docker-compose logs -f' to view logs"
}

stop_system() {
    log_info "Stopping shrimp counting system..."
    
    docker-compose down
    
    log_success "System stopped"
}

restart_system() {
    log_info "Restarting shrimp counting system..."
    
    docker-compose restart
    
    log_success "System restarted"
}

check_health() {
    log_info "Checking service health..."
    
    # Check API health
    if curl -f http://localhost:8000/health &> /dev/null; then
        log_success "API service is healthy"
    else
        log_warning "API service health check failed"
    fi
    
    # Check if containers are running
    running_containers=$(docker-compose ps -q | wc -l)
    total_containers=$(docker-compose config --services | wc -l)
    
    if [ "$running_containers" -eq "$total_containers" ]; then
        log_success "All containers are running"
    else
        log_warning "Some containers may not be running"
    fi
}

show_status() {
    log_info "System status:"
    docker-compose ps
    
    log_info "Resource usage:"
    docker stats --no-stream
}

show_logs() {
    log_info "Showing system logs..."
    docker-compose logs -f --tail=100
}

scale_workers() {
    local count=$1
    
    if [ -z "$count" ]; then
        log_error "Please specify number of workers to scale to"
        echo "Usage: $0 scale-workers <count>"
        exit 1
    fi
    
    log_info "Scaling workers to $count..."
    docker-compose up --scale worker="$count" -d
    
    log_success "Workers scaled to $count"
}

backup_data() {
    log_info "Creating backup..."
    
    # Create backup directory
    BACKUP_DIR="backup_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$BACKUP_DIR"
    
    # Backup database
    log_info "Backing up database..."
    docker-compose exec -T postgres pg_dump -U shrimp_user shrimp_counting > "$BACKUP_DIR/database_backup.sql"
    
    # Backup data volumes
    log_info "Backing up data volumes..."
    tar -czf "$BACKUP_DIR/data_backup.tar.gz" uploads results logs storage
    
    log_success "Backup created in: $BACKUP_DIR"
}

restore_data() {
    local backup_dir=$1
    
    if [ -z "$backup_dir" ]; then
        log_error "Please specify backup directory"
        echo "Usage: $0 restore-data <backup_directory>"
        exit 1
    fi
    
    if [ ! -d "$backup_dir" ]; then
        log_error "Backup directory not found: $backup_dir"
        exit 1
    fi
    
    log_warning "This will overwrite existing data. Continue? (y/N)"
    read -r response
    if [[ ! "$response" =~ ^[Yy]$ ]]; then
        log_info "Restore cancelled"
        return
    fi
    
    log_info "Restoring data from: $backup_dir"
    
    # Restore database
    if [ -f "$backup_dir/database_backup.sql" ]; then
        log_info "Restoring database..."
        docker-compose exec -T postgres psql -U shrimp_user -d shrimp_counting < "$backup_dir/database_backup.sql"
    fi
    
    # Restore data volumes
    if [ -f "$backup_dir/data_backup.tar.gz" ]; then
        log_info "Restoring data volumes..."
        tar -xzf "$backup_dir/data_backup.tar.gz"
    fi
    
    log_success "Data restored"
}

clean_system() {
    log_warning "This will remove all containers, images, and volumes. Continue? (y/N)"
    read -r response
    if [[ ! "$response" =~ ^[Yy]$ ]]; then
        log_info "Clean cancelled"
        return
    fi
    
    log_info "Cleaning system..."
    
    # Stop and remove containers
    docker-compose down
    
    # Remove images
    docker-compose down --rmi all
    
    # Remove volumes
    docker-compose down -v
    
    # Remove unused Docker objects
    docker system prune -f
    
    log_success "System cleaned"
}

show_help() {
    echo "Shrimp Counting System Management Script"
    echo ""
    echo "Usage: $0 [COMMAND] [OPTIONS]"
    echo ""
    echo "Commands:"
    echo "  start              Start the system (build and run)"
    echo "  stop               Stop the system"
    echo "  restart            Restart the system"
    echo "  status             Show system status"
    echo "  logs               Show system logs"
    echo "  health             Check service health"
    echo "  scale-workers N    Scale Celery workers to N"
    echo "  backup             Create backup of data"
    echo "  restore BACKUP_DIR Restore from backup directory"
    echo "  clean              Clean system (remove all data)"
    echo "  help               Show this help message"
    echo ""
    echo "Examples:"
    echo "  $0 start           # Start the system"
    echo "  $0 scale-workers 4 # Scale to 4 workers"
    echo "  $0 backup          # Create backup"
    echo "  $0 restore backup_20231201_100000  # Restore from backup"
    echo ""
}

# Main execution
main() {
    case "${1:-help}" in
        "start")
            check_prerequisites
            create_directories
            create_env_file
            start_system
            ;;
        "stop")
            check_prerequisites
            stop_system
            ;;
        "restart")
            check_prerequisites
            restart_system
            ;;
        "status")
            check_prerequisites
            show_status
            ;;
        "logs")
            check_prerequisites
            show_logs
            ;;
        "health")
            check_prerequisites
            check_health
            ;;
        "scale-workers")
            check_prerequisites
            scale_workers "$2"
            ;;
        "backup")
            check_prerequisites
            backup_data
            ;;
        "restore")
            check_prerequisites
            restore_data "$2"
            ;;
        "clean")
            check_prerequisites
            clean_system
            ;;
        "help"|*)
            show_help
            ;;
    esac
}

# Run main function with all arguments
main "$@"