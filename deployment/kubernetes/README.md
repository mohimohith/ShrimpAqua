# Kubernetes Deployment Guide

This guide provides instructions for deploying the Shrimp Counting System on Kubernetes at scale.

## Architecture Overview

The deployment consists of the following components:

- **FastAPI Backend**: REST API service with auto-scaling
- **Celery Workers**: GPU-enabled workers for video processing
- **Redis**: Message broker and caching
- **PostgreSQL**: Primary database with replication
- **Monitoring**: Prometheus metrics and alerting
- **Storage**: Persistent volumes for data, models, and logs

## Prerequisites

- Kubernetes cluster (v1.20+)
- kubectl configured
- Container registry access
- Storage class for persistent volumes
- Ingress controller (nginx-ingress recommended)
- Cert-Manager for TLS certificates (optional)

## Quick Start

### 1. Create Namespace

```bash
kubectl create namespace shrimp-counting
```

### 2. Deploy Infrastructure

```bash
# Deploy storage and networking
kubectl apply -f storage.yaml

# Deploy secrets (update with your values)
kubectl apply -f secrets.yaml

# Deploy configuration
kubectl apply -f configmap.yaml
```

### 3. Deploy Services

```bash
# Deploy PostgreSQL
kubectl apply -f postgres-deployment.yaml

# Deploy Redis
kubectl apply -f redis-deployment.yaml

# Deploy Workers
kubectl apply -f worker-deployment.yaml

# Deploy API
kubectl apply -f api-deployment.yaml
```

### 4. Verify Deployment

```bash
# Check all pods are running
kubectl get pods -n shrimp-counting

# Check services
kubectl get services -n shrimp-counting

# Check persistent volume claims
kubectl get pvc -n shrimp-counting
```

## Configuration

### Environment Variables

Update the ConfigMap in `configmap.yaml` with your specific configuration:

- Database connection strings
- Model paths
- Processing parameters
- API settings

### Secrets

Update `secrets.yaml` with secure values:

```yaml
stringData:
  postgres-password: "your-secure-postgres-password"
  redis-password: "your-secure-redis-password"
  jwt-secret: "your-jwt-secret-key"
  secret-key: "your-flask-secret-key"
```

### Storage Classes

Modify `storage.yaml` to use your cloud provider's storage classes:

- AWS: `kubernetes.io/aws-ebs`
- GCP: `kubernetes.io/gce-pd`
- Azure: `kubernetes.io/azure-disk`

## Autoscaling Configuration

### API Autoscaling

The API deployment includes Horizontal Pod Autoscaler (HPA) that scales based on:

- CPU utilization (target: 70%)
- Memory utilization (target: 80%)
- Custom metrics (request rate)

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: shrimp-api-hpa
spec:
  minReplicas: 2
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
```

### Worker Autoscaling

Workers scale based on:

- CPU utilization (target: 60%)
- Memory utilization (target: 70%)
- Redis queue length (target: 10 items per pod)

```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: shrimp-worker-hpa
spec:
  minReplicas: 1
  maxReplicas: 50
  metrics:
  - type: Pods
    pods:
      metric:
        name: redis_queue_length
      target:
        type: AverageValue
        averageValue: "10"
```

## GPU Configuration

### Node Requirements

Workers require GPU nodes with:

- NVIDIA drivers installed
- NVIDIA Container Runtime
- GPU operator (recommended)

### Node Labels

Label GPU nodes:

```bash
kubectl label nodes <gpu-node-name> accelerator=nvidia-tesla-v100
```

### Tolerations

The worker deployment includes tolerations for GPU nodes:

```yaml
tolerations:
- key: "nvidia.com/gpu"
  operator: "Equal"
  value: "present"
  effect: "NoSchedule"
```

## Monitoring

### Prometheus Metrics

The deployment includes ServiceMonitors for:

- API metrics (response time, request rate)
- Worker metrics (task processing, queue length)
- Redis metrics (connections, memory usage)
- PostgreSQL metrics (connections, query performance)

### Grafana Dashboards

Import the following dashboard IDs:

- API Performance: `1860`
- Worker Performance: `179`
- PostgreSQL: `9628`
- Redis: `763`

### Alerts

Configure alerts for:

- High API response time (> 2s)
- Worker queue length (> 100 items)
- Database connection failures
- GPU memory exhaustion

## Security

### Network Policies

Network policies restrict traffic to only necessary connections:

- API accepts traffic from ingress and workers
- Workers can connect to Redis and PostgreSQL
- External egress allowed for updates and monitoring

### Pod Security Standards

All pods follow restricted security standards:

- Non-root user execution
- Read-only root filesystem where possible
- Capability dropping
- Security context enforcement

## Backup and Recovery

### PostgreSQL Backup

Use Velero or similar for volume backups:

```bash
# Backup PVC
velero backup create shrimp-postgres-backup --include-namespaces shrimp-counting
```

### Redis Backup

Enable AOF persistence and schedule backups:

```bash
# Backup Redis data
kubectl exec redis-0 -n shrimp-counting -- redis-cli BGSAVE
```

## Troubleshooting

### Common Issues

1. **Pods not starting**
   - Check resource quotas
   - Verify storage class availability
   - Check image pull secrets

2. **Workers not processing**
   - Verify Redis connection
   - Check GPU node availability
   - Review worker logs

3. **API timeouts**
   - Check database connectivity
   - Verify load balancer configuration
   - Review autoscaling metrics

### Debug Commands

```bash
# Check pod logs
kubectl logs -f <pod-name> -n shrimp-counting

# Describe pod for events
kubectl describe pod <pod-name> -n shrimp-counting

# Check resource usage
kubectl top pods -n shrimp-counting

# Check HPA status
kubectl get hpa -n shrimp-counting
```

## Scaling Considerations

### Horizontal Scaling

- API: Scale based on request volume
- Workers: Scale based on queue length
- Database: Consider read replicas for high read load

### Vertical Scaling

- Increase CPU/memory for processing nodes
- Add more GPU nodes for inference scaling
- Upgrade storage performance for I/O intensive workloads

### Cost Optimization

- Use spot instances for workers
- Implement pod disruption budgets for maintenance
- Configure resource limits and requests appropriately

## Production Checklist

- [ ] Update all secrets with secure values
- [ ] Configure proper storage classes
- [ ] Set up monitoring and alerting
- [ ] Configure backup strategies
- [ ] Test autoscaling behavior
- [ ] Validate security policies
- [ ] Set up log aggregation
- [ ] Configure SSL/TLS certificates
- [ ] Test disaster recovery procedures
- [ ] Implement CI/CD pipeline

## Support

For issues and questions:

1. Check the troubleshooting section
2. Review Kubernetes events and logs
3. Monitor resource usage and metrics
4. Verify configuration files
5. Test individual components in isolation