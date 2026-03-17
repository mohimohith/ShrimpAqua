#!/bin/bash

# Shrimp Counting System Kubernetes Deployment Script
# This script deploys the complete shrimp counting system to Kubernetes

set -euo pipefail

# Configuration
NAMESPACE="shrimp-counting"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="/tmp/shrimp-deployment-$(date +%Y%m%d-%H%M%S).log"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Logging function
log() {
    echo -e "${GREEN}[$(date +'%Y-%m-%d %H:%M:%S')]${NC} $1" | tee -a "$LOG_FILE"
}

warn() {
    echo -e "${YELLOW}[$(date +'%Y-%m-%d %H:%M:%S')] WARNING:${NC} $1" | tee -a "$LOG_FILE"
}

error() {
    echo -e "${RED}[$(date +'%Y-%m-%d %H:%M:%S')] ERROR:${NC} $1" | tee -a "$LOG_FILE"
}

info() {
    echo -e "${BLUE}[$(date +'%Y-%m-%d %H:%M:%S')] INFO:${NC} $1" | tee -a "$LOG_FILE"
}

# Check prerequisites
check_prerequisites() {
    log "Checking prerequisites..."
    
    # Check kubectl
    if ! command -v kubectl &> /dev/null; then
        error "kubectl is not installed or not in PATH"
        exit 1
    fi
    
    # Check kubectl connection
    if ! kubectl cluster-info &> /dev/null; then
        error "Cannot connect to Kubernetes cluster"
        exit 1
    fi
    
    # Check if namespace exists, create if not
    if ! kubectl get namespace "$NAMESPACE" &> /dev/null; then
        log "Creating namespace: $NAMESPACE"
        kubectl create namespace "$NAMESPACE"
    else
        log "Namespace $NAMESPACE already exists"
    fi
    
    log "Prerequisites check completed"
}

# Deploy storage and networking
deploy_storage() {
    log "Deploying storage and networking components..."
    
    kubectl apply -f "$SCRIPT_DIR/storage.yaml" -n "$NAMESPACE"
    
    # Wait for storage to be ready
    log "Waiting for storage components to be ready..."
    sleep 10
    
    log "Storage deployment completed"
}

# Deploy secrets
deploy_secrets() {
    log "Deploying secrets..."
    
    # Check if secrets file exists
    if [ ! -f "$SCRIPT_DIR/secrets.yaml" ]; then
        error "secrets.yaml not found. Please create it with your secure values."
        exit 1
    fi
    
    kubectl apply -f "$SCRIPT_DIR/secrets.yaml" -n "$NAMESPACE"
    
    log "Secrets deployment completed"
}

# Deploy configuration
deploy_config() {
    log "Deploying configuration..."
    
    kubectl apply -f "$SCRIPT_DIR/configmap.yaml" -n "$NAMESPACE"
    
    log "Configuration deployment completed"
}

# Deploy PostgreSQL
deploy_postgres() {
    log "Deploying PostgreSQL..."
    
    kubectl apply -f "$SCRIPT_DIR/postgres-deployment.yaml" -n "$NAMESPACE"
    
    # Wait for PostgreSQL to be ready
    log "Waiting for PostgreSQL to be ready..."
    kubectl wait --for=condition=ready pod -l app=postgres -n "$NAMESPACE" --timeout=300s
    
    log "PostgreSQL deployment completed"
}

# Deploy Redis
deploy_redis() {
    log "Deploying Redis..."
    
    kubectl apply -f "$SCRIPT_DIR/redis-deployment.yaml" -n "$NAMESPACE"
    
    # Wait for Redis to be ready
    log "Waiting for Redis to be ready..."
    kubectl wait --for=condition=ready pod -l app=redis -n "$NAMESPACE" --timeout=180s
    
    log "Redis deployment completed"
}

# Deploy workers
deploy_workers() {
    log "Deploying Celery workers..."
    
    kubectl apply -f "$SCRIPT_DIR/worker-deployment.yaml" -n "$NAMESPACE"
    
    # Wait for workers to be ready
    log "Waiting for workers to be ready..."
    kubectl wait --for=condition=ready pod -l app=shrimp-worker -n "$NAMESPACE" --timeout=180s
    
    log "Worker deployment completed"
}

# Deploy API
deploy_api() {
    log "Deploying FastAPI backend..."
    
    kubectl apply -f "$SCRIPT_DIR/api-deployment.yaml" -n "$NAMESPACE"
    
    # Wait for API to be ready
    log "Waiting for API to be ready..."
    kubectl wait --for=condition=ready pod -l app=shrimp-api -n "$NAMESPACE" --timeout=180s
    
    log "API deployment completed"
}

# Verify deployment
verify_deployment() {
    log "Verifying deployment..."
    
    # Check all pods
    log "Checking pod status..."
    kubectl get pods -n "$NAMESPACE" -o wide
    
    # Check services
    log "Checking services..."
    kubectl get services -n "$NAMESPACE"
    
    # Check persistent volume claims
    log "Checking persistent volume claims..."
    kubectl get pvc -n "$NAMESPACE"
    
    # Check horizontal pod autoscalers
    log "Checking autoscalers..."
    kubectl get hpa -n "$NAMESPACE"
    
    # Check if API is accessible
    log "Testing API accessibility..."
    API_POD=$(kubectl get pods -n "$NAMESPACE" -l app=shrimp-api -o jsonpath='{.items[0].metadata.name}')
    if [ -n "$API_POD" ]; then
        kubectl exec "$API_POD" -n "$NAMESPACE" -- curl -s http://localhost:8000/api/v1/health/liveness || warn "API health check failed"
    fi
    
    log "Deployment verification completed"
}

# Display access information
display_access_info() {
    log "Deployment completed successfully!"
    echo ""
    echo "========================================"
    echo "Shrimp Counting System Deployment Info"
    echo "========================================"
    echo ""
    echo "Namespace: $NAMESPACE"
    echo ""
    echo "Services:"
    kubectl get services -n "$NAMESPACE" -o custom-columns=NAME:.metadata.name,TYPE:.spec.type,PORTS:.spec.ports[*].port
    echo ""
    echo "To access the API:"
    echo "1. Port forward: kubectl port-forward -n $NAMESPACE service/shrimp-api-service 8000:8000"
    echo "2. Access: http://localhost:8000/api/v1/docs"
    echo ""
    echo "To monitor the system:"
    echo "1. Check pods: kubectl get pods -n $NAMESPACE"
    echo "2. Check logs: kubectl logs -f <pod-name> -n $NAMESPACE"
    echo "3. Check metrics: kubectl port-forward -n $NAMESPACE service/shrimp-api-service 8001:8001"
    echo ""
    echo "Deployment log saved to: $LOG_FILE"
    echo "========================================"
}

# Rollback function
rollback() {
    warn "Rolling back deployment..."
    
    # Delete all resources in the namespace
    kubectl delete namespace "$NAMESPACE" --ignore-not-found=true
    
    # Recreate namespace
    kubectl create namespace "$NAMESPACE"
    
    error "Rollback completed. Please check the logs and fix any issues before redeploying."
    exit 1
}

# Main deployment function
main() {
    log "Starting Shrimp Counting System deployment..."
    
    # Set trap for cleanup on error
    trap rollback ERR
    
    # Run deployment steps
    check_prerequisites
    deploy_storage
    deploy_secrets
    deploy_config
    deploy_postgres
    deploy_redis
    deploy_workers
    deploy_api
    verify_deployment
    display_access_info
    
    log "Deployment completed successfully!"
}

# Handle command line arguments
case "${1:-deploy}" in
    "deploy")
        main
        ;;
    "rollback")
        rollback
        ;;
    "verify")
        verify_deployment
        ;;
    "clean")
        log "Cleaning up deployment..."
        kubectl delete namespace "$NAMESPACE" --ignore-not-found=true
        log "Cleanup completed"
        ;;
    *)
        echo "Usage: $0 {deploy|rollback|verify|clean}"
        echo ""
        echo "Commands:"
        echo "  deploy   - Deploy the complete system (default)"
        echo "  rollback - Rollback the deployment"
        echo "  verify   - Verify the current deployment"
        echo "  clean    - Clean up all resources"
        exit 1
        ;;
esac