# Load Testing Guide for Shrimp Counting API

This guide provides comprehensive documentation for the load testing tools designed to test the Shrimp Larvae Counting System under various load conditions.

## Overview

The load testing system simulates multiple users uploading shrimp videos simultaneously to measure system performance, identify bottlenecks, and ensure the system can handle production workloads.

## Architecture

The load testing system consists of several key components:

### Core Components

1. **LoadTestConfig** - Configuration for test scenarios
2. **VideoGenerator** - Creates synthetic test videos
3. **LoadTestUser** - Simulates individual users
4. **LoadTestRunner** - Orchestrates the load test
5. **LoadTestReporter** - Generates comprehensive reports

### Test Scenarios

- **10 Concurrent Users** - Baseline performance testing
- **50 Concurrent Users** - Medium load testing
- **100 Concurrent Users** - High load and stress testing

## Quick Start

### Basic Usage

```python
from tools.load_testing import run_quick_load_test, create_default_config

# Run a quick test with 25 concurrent users
metrics = run_quick_load_test(concurrent_users=25)
print(f"Success rate: {(metrics.successful_requests/metrics.total_requests)*100:.1f}%")
print(f"Requests per second: {metrics.requests_per_second:.2f}")
```

### Running Full Test Suite

```bash
# Run all test scenarios
python tools/load_testing/load_test_runner.py
```

### Custom Configuration

```python
from tools.load_testing import LoadTestConfig, LoadTestRunner

# Create custom configuration
config = LoadTestConfig(
    concurrent_users=100,
    test_duration_seconds=300,  # 5 minutes
    ramp_up_time_seconds=30,
    video_duration_seconds=10,
    api_base_url="http://your-api-server:8000"
)

# Run the test
runner = LoadTestRunner(config)
metrics = await runner.run_load_test()
```

## Configuration Options

### LoadTestConfig Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `concurrent_users` | int | 10 | Number of simultaneous users |
| `test_duration_seconds` | int | 60 | Duration of the test |
| `ramp_up_time_seconds` | int | 10 | Time to ramp up users |
| `video_duration_seconds` | int | 5 | Duration of generated test videos |
| `video_fps` | int | 30 | Frames per second for test videos |
| `video_resolution` | tuple | (640, 480) | Resolution of test videos |
| `api_base_url` | str | "http://localhost:8000" | Base URL of the API |
| `upload_endpoint` | str | "/api/v1/counting/count" | Upload endpoint path |
| `status_endpoint` | str | "/api/v1/counting/status" | Status check endpoint path |
| `cleanup_after_test` | bool | True | Clean up temporary files |
| `max_retries` | int | 3 | Maximum retry attempts for failed requests |
| `retry_delay_seconds` | float | 1.0 | Delay between retry attempts |

## Metrics Collected

### API Performance Metrics

- **Response Times**: API upload response times
- **Success/Failure Rates**: Upload success and failure counts
- **Error Rate**: Percentage of failed requests
- **Requests per Second**: API throughput

### Job Processing Metrics

- **Job Processing Times**: Time from upload to completion
- **Job Queue Times**: Time jobs spend waiting in queue
- **Job Completion Status**: Success/failure of processing jobs

### System Performance Metrics

- **Worker Utilization**: Percentage of worker capacity used
- **Concurrent Users Peak**: Maximum number of active users
- **Resource Usage**: System resource consumption during tests

### Statistical Analysis

- **P50/P95/P99 Response Times**: Response time percentiles
- **Average/Median/Min/Max**: Statistical measures of performance
- **Trend Analysis**: Performance changes over time

## Test Scenarios

### Scenario 1: 10 Concurrent Users

**Purpose**: Baseline performance testing
**Duration**: 60 seconds
**Ramp-up**: 5 seconds

**Expected Results**:
- High success rate (>95%)
- Low response times (<2 seconds)
- Minimal worker utilization

**Use Case**: Verify system works correctly under normal load

### Scenario 2: 50 Concurrent Users

**Purpose**: Medium load testing
**Duration**: 120 seconds
**Ramp-up**: 10 seconds

**Expected Results**:
- Success rate >90%
- Response times <5 seconds
- Worker utilization 50-80%

**Use Case**: Identify performance bottlenecks under moderate load

### Scenario 3: 100 Concurrent Users

**Purpose**: High load and stress testing
**Duration**: 180 seconds
**Ramp-up**: 15 seconds

**Expected Results**:
- Success rate >80%
- Response times <10 seconds
- Worker utilization 70-95%

**Use Case**: Determine system limits and breaking points

## Synthetic Video Generation

### Video Characteristics

The load testing system generates synthetic videos with the following characteristics:

- **Background**: Dark blue (simulating underwater environment)
- **Objects**: 8 shrimp-like objects per frame
- **Motion**: Sine wave patterns with random jitter
- **Format**: MP4 with H.264 encoding
- **Resolution**: Configurable (default 640x480)
- **Frame Rate**: Configurable (default 30 FPS)

### Video Generation Process

```python
from tools.load_testing import VideoGenerator, LoadTestConfig

config = LoadTestConfig(video_duration_seconds=10, video_fps=30)
generator = VideoGenerator(config)

# Generate a test video
video_path = generator.create_test_video(video_id=1)
print(f"Generated video: {video_path}")

# Clean up
generator.cleanup()
```

## Advanced Usage

### Custom User Behavior

```python
from tools.load_testing import LoadTestUser, LoadTestConfig, VideoGenerator, TestMetrics

# Create custom user behavior
config = LoadTestConfig(concurrent_users=1, test_duration_seconds=30)
generator = VideoGenerator(config)
metrics = TestMetrics()

# Create a single user
user = LoadTestUser(user_id=1, config=config, video_generator=generator, metrics=metrics)

# Start the user
await user.start()
```

### Monitoring System Metrics

The load testing system can monitor system metrics during tests:

```python
# The system automatically monitors:
# - Worker utilization via API health endpoint
# - Concurrent user count
# - System resource usage (if available)

# Custom monitoring can be added by extending LoadTestRunner
class CustomLoadTestRunner(LoadTestRunner):
    async def monitor_system_metrics(self):
        # Add custom monitoring logic
        await super().monitor_system_metrics()
```

### Integration with CI/CD

```yaml
# Example GitHub Actions workflow
name: Load Testing
on:
  push:
    branches: [ main ]
  pull_request:
    branches: [ main ]

jobs:
  load-test:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v2
    - name: Setup Python
      uses: actions/setup-python@v2
      with:
        python-version: 3.9
    - name: Install dependencies
      run: pip install -r requirements.txt
    - name: Start API server
      run: python scripts/run_api.py &
    - name: Wait for API
      run: sleep 10
    - name: Run load tests
      run: python tools/load_testing/load_test_runner.py
    - name: Upload reports
      uses: actions/upload-artifact@v2
      with:
        name: load-test-reports
        path: load_test_report_*.md
```

## Report Generation

### Report Contents

The load testing system generates comprehensive reports including:

1. **Test Configuration**: All test parameters and settings
2. **Summary Metrics**: High-level performance indicators
3. **Response Time Analysis**: Detailed latency statistics
4. **Job Processing Analysis**: Processing time breakdown
5. **System Performance**: Resource utilization metrics
6. **Recommendations**: Performance optimization suggestions

### Report Format

Reports are generated in Markdown format and include:

- **Tables**: Structured performance data
- **Statistics**: Mean, median, percentiles
- **Trends**: Performance over time
- **Visualizations**: ASCII charts and graphs
- **Recommendations**: Actionable performance insights

### Example Report

```markdown
# Shrimp Counting API Load Test Report

## Test Configuration
- **Concurrent Users**: 50
- **Test Duration**: 120 seconds
- **Ramp-up Time**: 10 seconds
- **Video Duration**: 5 seconds
- **API Base URL**: http://localhost:8000

## Summary Metrics
- **Total Requests**: 245
- **Successful Requests**: 238
- **Failed Requests**: 7
- **Error Rate**: 2.86%
- **Requests per Second**: 1.98
- **Peak Concurrent Users**: 50

## API Response Time Analysis
- **Average Response Time**: 1.245s
- **P50 Response Time**: 1.100s
- **P95 Response Time**: 2.800s
- **P99 Response Time**: 4.500s
- **Min Response Time**: 0.800s
- **Max Response Time**: 6.200s

## Recommendations
- System performance is within acceptable ranges
- Consider adding more workers if error rate increases under higher load
```

## Troubleshooting

### Common Issues

#### High Error Rate
**Symptoms**: Error rate >5%
**Causes**:
- API server overload
- Database connection limits
- Worker queue backing up
**Solutions**:
- Increase worker count
- Optimize database queries
- Add request rate limiting

#### High Response Times
**Symptoms**: P95 response time >5 seconds
**Causes**:
- CPU bottlenecks
- Memory constraints
- Network latency
**Solutions**:
- Scale horizontally
- Optimize video processing
- Use faster storage

#### Worker Utilization at 100%
**Symptoms**: Workers consistently at maximum capacity
**Causes**:
- Insufficient worker count
- Long-running jobs
- Resource contention
**Solutions**:
- Add more workers
- Optimize job processing time
- Use more powerful hardware

### Debug Mode

Enable debug logging for detailed troubleshooting:

```python
import logging
logging.basicConfig(level=logging.DEBUG)

# Run load test with debug output
metrics = run_quick_load_test(concurrent_users=10)
```

### Performance Profiling

Add performance profiling to identify bottlenecks:

```python
import cProfile
import pstats

# Profile the load test
profiler = cProfile.Profile()
profiler.enable()

metrics = run_quick_load_test(concurrent_users=10)

profiler.disable()
stats = pstats.Stats(profiler)
stats.sort_stats('cumulative')
stats.print_stats(20)  # Print top 20 functions
```

## Best Practices

### Test Environment

1. **Isolated Environment**: Run tests in a dedicated environment
2. **Realistic Data**: Use realistic video sizes and formats
3. **Network Conditions**: Test under various network conditions
4. **Resource Monitoring**: Monitor system resources during tests

### Test Design

1. **Gradual Ramp-up**: Use ramp-up periods to avoid sudden load spikes
2. **Multiple Scenarios**: Test various load levels
3. **Realistic Workloads**: Simulate real user behavior
4. **Error Handling**: Test error conditions and recovery

### Performance Optimization

1. **Baseline First**: Establish baseline performance before optimization
2. **Incremental Changes**: Make small changes and retest
3. **Monitor Impact**: Track performance impact of changes
4. **Production Parity**: Ensure test environment matches production

## Integration Examples

### With Prometheus Monitoring

```python
# Export load test metrics to Prometheus
from prometheus_client import Gauge, Counter, Histogram

# Custom metrics
load_test_requests = Counter('load_test_requests_total', 'Total load test requests')
load_test_response_time = Histogram('load_test_response_time_seconds', 'Load test response times')

# In LoadTestUser.upload_video
start_time = time.time()
# ... upload logic ...
response_time = time.time() - start_time

load_test_requests.inc()
load_test_response_time.observe(response_time)
```

### With Grafana Dashboards

Create Grafana dashboards to visualize load test results:

1. **Real-time Metrics**: Live performance monitoring
2. **Historical Trends**: Performance over time
3. **Alert Thresholds**: Automated alerts for performance issues
4. **Comparative Analysis**: Compare different test runs

### With Alerting Systems

Set up alerts based on load test results:

```python
def check_performance_thresholds(metrics):
    """Check if performance meets thresholds."""
    thresholds = {
        'error_rate': 5.0,  # Max 5% error rate
        'p95_response_time': 5.0,  # Max 5s P95 response time
        'requests_per_second': 1.0  # Min 1 RPS
    }
    
    alerts = []
    
    if metrics.error_rate > thresholds['error_rate']:
        alerts.append(f"High error rate: {metrics.error_rate:.1f}%")
    
    if metrics.p95_response_time > thresholds['p95_response_time']:
        alerts.append(f"High P95 latency: {metrics.p95_response_time:.1f}s")
    
    if metrics.requests_per_second < thresholds['requests_per_second']:
        alerts.append(f"Low throughput: {metrics.requests_per_second:.1f} RPS")
    
    return alerts
```

## Conclusion

The load testing system provides comprehensive tools for testing the Shrimp Counting API under various load conditions. By following this guide, you can:

1. **Identify Performance Bottlenecks**: Find system limitations before production
2. **Validate Scalability**: Ensure the system scales with user demand
3. **Optimize Performance**: Make data-driven performance improvements
4. **Ensure Reliability**: Verify system stability under stress

Regular load testing should be part of your development and deployment process to maintain high performance and reliability as your system grows.