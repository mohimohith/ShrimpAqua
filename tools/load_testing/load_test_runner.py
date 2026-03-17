#!/usr/bin/env python3
"""
Load testing tool for the Shrimp Larvae Counting API.

This module provides comprehensive load testing capabilities to simulate
multiple users uploading shrimp videos simultaneously and measure system
performance under various load conditions.
"""

import asyncio
import aiohttp
import time
import json
import logging
import tempfile
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from concurrent.futures import ThreadPoolExecutor
import statistics
import threading
from datetime import datetime, timedelta

from core.logging import setup_logging
from core.config import config

logger = setup_logging()
logger = logging.getLogger(__name__)


@dataclass
class LoadTestConfig:
    """Configuration for load testing scenarios."""
    concurrent_users: int = 10
    test_duration_seconds: int = 60
    ramp_up_time_seconds: int = 10
    video_duration_seconds: int = 5
    video_fps: int = 30
    video_resolution: Tuple[int, int] = (640, 480)
    api_base_url: str = "http://localhost:8000"
    upload_endpoint: str = "/api/v1/counting/count"
    status_endpoint: str = "/api/v1/counting/status"
    cleanup_after_test: bool = True
    max_retries: int = 3
    retry_delay_seconds: float = 1.0


@dataclass
class TestMetrics:
    """Metrics collected during load testing."""
    total_requests: int = 0
    successful_requests: int = 0
    failed_requests: int = 0
    api_response_times: List[float] = None
    job_processing_times: List[float] = None
    job_queue_times: List[float] = None
    worker_utilization: List[float] = None
    concurrent_users_peak: int = 0
    requests_per_second: float = 0.0
    error_rate: float = 0.0
    p50_response_time: float = 0.0
    p95_response_time: float = 0.0
    p99_response_time: float = 0.0
    
    def __post_init__(self):
        if self.api_response_times is None:
            self.api_response_times = []
        if self.job_processing_times is None:
            self.job_processing_times = []
        if self.job_queue_times is None:
            self.job_queue_times = []
        if self.worker_utilization is None:
            self.worker_utilization = []


class VideoGenerator:
    """Generates synthetic test videos for load testing."""
    
    def __init__(self, config: LoadTestConfig):
        self.config = config
        self.temp_dir = Path(tempfile.mkdtemp(prefix="shrimp_load_test_"))
        logger.info(f"Created temporary directory for test videos: {self.temp_dir}")
    
    def create_test_video(self, video_id: int) -> Path:
        """Create a synthetic test video with shrimp-like objects."""
        video_path = self.temp_dir / f"test_video_{video_id}.mp4"
        
        # Create video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(video_path), fourcc, self.config.video_fps, self.config.video_resolution)
        
        # Generate frames with moving circles (simulating shrimp)
        total_frames = self.config.video_duration_seconds * self.config.video_fps
        
        for frame_num in range(total_frames):
            # Create blank frame with dark background (simulating water)
            frame = np.zeros((self.config.video_resolution[1], self.config.video_resolution[0], 3), dtype=np.uint8)
            frame.fill(30)  # Dark blue background
            
            # Add moving shrimp-like objects
            for shrimp_id in range(8):  # 8 shrimp per frame
                # Calculate shrimp position with sine wave motion
                base_x = (frame_num * 2 + shrimp_id * 50) % (self.config.video_resolution[0] + 200) - 100
                base_y = int(self.config.video_resolution[1] / 2 + 100 * np.sin(frame_num * 0.05 + shrimp_id))
                
                # Add some randomness to movement
                jitter_x = np.random.normal(0, 5)
                jitter_y = np.random.normal(0, 3)
                
                shrimp_x = int(base_x + jitter_x)
                shrimp_y = int(base_y + jitter_y)
                
                # Only draw if within frame bounds
                if 0 <= shrimp_x < self.config.video_resolution[0] and 0 <= shrimp_y < self.config.video_resolution[1]:
                    # Draw shrimp as elongated ellipse
                    shrimp_length = np.random.randint(15, 25)
                    shrimp_width = np.random.randint(5, 8)
                    angle = np.random.uniform(0, 360)
                    
                    cv2.ellipse(frame, (shrimp_x, shrimp_y), (shrimp_length, shrimp_width), 
                               angle, 0, 360, (200, 200, 200), -1)  # Gray shrimp
            
            out.write(frame)
        
        out.release()
        logger.debug(f"Created test video: {video_path}")
        return video_path
    
    def cleanup(self):
        """Clean up generated test videos."""
        import shutil
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            logger.info(f"Cleaned up temporary directory: {self.temp_dir}")


class LoadTestUser:
    """Simulates a single user uploading videos to the API."""
    
    def __init__(self, user_id: int, config: LoadTestConfig, video_generator: VideoGenerator, metrics: TestMetrics):
        self.user_id = user_id
        self.config = config
        self.video_generator = video_generator
        self.metrics = metrics
        self.session = None
        self.running = False
        self.upload_count = 0
    
    async def start(self):
        """Start the user simulation."""
        self.running = True
        self.session = aiohttp.ClientSession()
        
        try:
            while self.running:
                await self.upload_video_cycle()
                await asyncio.sleep(1)  # Wait between uploads
        except Exception as e:
            logger.error(f"User {self.user_id} encountered error: {e}")
        finally:
            await self.session.close()
    
    async def upload_video_cycle(self):
        """Complete cycle of uploading a video and checking status."""
        video_path = self.video_generator.create_test_video(self.upload_count)
        job_id = None
        
        try:
            # Measure API response time for upload
            start_time = time.time()
            job_id = await self.upload_video(video_path)
            upload_time = time.time() - start_time
            
            if job_id:
                self.metrics.api_response_times.append(upload_time)
                self.metrics.successful_requests += 1
                self.upload_count += 1
                
                # Poll for job completion
                processing_time = await self.poll_job_status(job_id)
                if processing_time > 0:
                    self.metrics.job_processing_times.append(processing_time)
                    self.metrics.job_queue_times.append(upload_time)  # Simplified queue time
            else:
                self.metrics.failed_requests += 1
                
        except Exception as e:
            logger.error(f"User {self.user_id} upload failed: {e}")
            self.metrics.failed_requests += 1
        finally:
            # Clean up video file
            if video_path.exists():
                video_path.unlink()
    
    async def upload_video(self, video_path: Path) -> Optional[str]:
        """Upload a video to the API and return job ID."""
        url = f"{self.config.api_base_url}{self.config.upload_endpoint}"
        
        for attempt in range(self.config.max_retries):
            try:
                with open(video_path, 'rb') as f:
                    files = {'video': f}
                    data = {
                        'model_name': 'yolov8_shrimp.pt',
                        'confidence_threshold': '0.5'
                    }
                    
                    async with self.session.post(url, data=data, files=files) as response:
                        if response.status == 200:
                            result = await response.json()
                            return result.get('job_id')
                        else:
                            logger.warning(f"Upload failed with status {response.status}: {await response.text()}")
                            return None
                            
            except Exception as e:
                if attempt < self.config.max_retries - 1:
                    await asyncio.sleep(self.config.retry_delay_seconds * (attempt + 1))
                    continue
                else:
                    logger.error(f"Upload attempt {attempt + 1} failed: {e}")
                    return None
        
        return None
    
    async def poll_job_status(self, job_id: str) -> float:
        """Poll job status until completion and return processing time."""
        start_time = time.time()
        max_poll_time = 300  # 5 minutes max
        
        while time.time() - start_time < max_poll_time:
            try:
                url = f"{self.config.api_base_url}{self.config.status_endpoint}/{job_id}"
                
                async with self.session.get(url) as response:
                    if response.status == 200:
                        result = await response.json()
                        status = result.get('status', 'unknown')
                        
                        if status == 'completed':
                            return time.time() - start_time
                        elif status in ['failed', 'error']:
                            logger.warning(f"Job {job_id} failed with status: {status}")
                            return -1
                        elif status == 'queued':
                            await asyncio.sleep(0.5)  # Wait before next poll
                        else:
                            await asyncio.sleep(1.0)  # Processing, wait longer
                    else:
                        logger.warning(f"Status check failed with status {response.status}")
                        return -1
                        
            except Exception as e:
                logger.error(f"Status check for job {job_id} failed: {e}")
                return -1
        
        logger.warning(f"Job {job_id} timed out after {max_poll_time} seconds")
        return -1
    
    def stop(self):
        """Stop the user simulation."""
        self.running = False


class LoadTestRunner:
    """Main load testing runner that orchestrates multiple users."""
    
    def __init__(self, config: LoadTestConfig):
        self.config = config
        self.video_generator = VideoGenerator(config)
        self.metrics = TestMetrics()
        self.users: List[LoadTestUser] = []
        self.monitoring_task = None
        self.start_time = None
        self.end_time = None
    
    async def run_load_test(self) -> TestMetrics:
        """Run the complete load test scenario."""
        logger.info(f"Starting load test with {self.config.concurrent_users} users for {self.config.test_duration_seconds} seconds")
        logger.info(f"Ramp-up time: {self.config.ramp_up_time_seconds} seconds")
        
        self.start_time = time.time()
        
        try:
            # Start monitoring task
            self.monitoring_task = asyncio.create_task(self.monitor_system_metrics())
            
            # Create and start users with ramp-up
            await self.ramp_up_users()
            
            # Run test for specified duration
            await asyncio.sleep(self.config.test_duration_seconds)
            
            # Stop all users
            await self.stop_all_users()
            
            # Wait for monitoring to complete
            self.end_time = time.time()
            if self.monitoring_task:
                self.monitoring_task.cancel()
                try:
                    await self.monitoring_task
                except asyncio.CancelledError:
                    pass
            
            # Calculate final metrics
            self.calculate_final_metrics()
            
            return self.metrics
            
        except Exception as e:
            logger.error(f"Load test failed: {e}")
            raise
        finally:
            if self.config.cleanup_after_test:
                self.video_generator.cleanup()
    
    async def ramp_up_users(self):
        """Ramp up users gradually over the specified time."""
        users_per_batch = max(1, self.config.concurrent_users // 10)
        ramp_up_interval = self.config.ramp_up_time_seconds / (self.config.concurrent_users / users_per_batch)
        
        for i in range(0, self.config.concurrent_users, users_per_batch):
            batch_size = min(users_per_batch, self.config.concurrent_users - i)
            
            # Create user batch
            for j in range(batch_size):
                user = LoadTestUser(i + j, self.config, self.video_generator, self.metrics)
                self.users.append(user)
                asyncio.create_task(user.start())
            
            logger.info(f"Started {batch_size} users (total: {len(self.users)})")
            await asyncio.sleep(ramp_up_interval)
    
    async def stop_all_users(self):
        """Stop all running users."""
        logger.info("Stopping all users...")
        for user in self.users:
            user.stop()
        
        # Wait for all users to finish
        await asyncio.sleep(5)
    
    async def monitor_system_metrics(self):
        """Monitor system metrics during the test."""
        while True:
            try:
                # Get worker utilization from API (if available)
                utilization = await self.get_worker_utilization()
                self.metrics.worker_utilization.append(utilization)
                
                # Update peak concurrent users
                active_users = sum(1 for user in self.users if user.running)
                self.metrics.concurrent_users_peak = max(self.metrics.concurrent_users_peak, active_users)
                
                await asyncio.sleep(2)  # Monitor every 2 seconds
                
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error monitoring system metrics: {e}")
                await asyncio.sleep(2)
    
    async def get_worker_utilization(self) -> float:
        """Get current worker utilization from the API."""
        try:
            url = f"{self.config.api_base_url}/api/v1/health"
            async with aiohttp.ClientSession() as session:
                async with session.get(url) as response:
                    if response.status == 200:
                        result = await response.json()
                        # Extract worker utilization if available
                        return result.get('worker_utilization', 0.0)
                    return 0.0
        except Exception as e:
            logger.debug(f"Could not get worker utilization: {e}")
            return 0.0
    
    def calculate_final_metrics(self):
        """Calculate final test metrics."""
        self.metrics.total_requests = self.metrics.successful_requests + self.metrics.failed_requests
        
        if self.metrics.total_requests > 0:
            self.metrics.error_rate = (self.metrics.failed_requests / self.metrics.total_requests) * 100
        
        if self.metrics.api_response_times:
            self.metrics.p50_response_time = statistics.median(self.metrics.api_response_times)
            self.metrics.p95_response_time = np.percentile(self.metrics.api_response_times, 95)
            self.metrics.p99_response_time = np.percentile(self.metrics.api_response_times, 99)
        
        if self.end_time and self.start_time:
            total_time = self.end_time - self.start_time
            if total_time > 0:
                self.metrics.requests_per_second = self.metrics.successful_requests / total_time


class LoadTestReporter:
    """Generates comprehensive load test reports."""
    
    @staticmethod
    def generate_report(metrics: TestMetrics, config: LoadTestConfig, output_file: Optional[str] = None) -> str:
        """Generate a comprehensive load test report."""
        duration = time.time()  # This would be set by the runner
        
        report = f"""
# Shrimp Counting API Load Test Report

## Test Configuration
- **Concurrent Users**: {config.concurrent_users}
- **Test Duration**: {config.test_duration_seconds} seconds
- **Ramp-up Time**: {config.ramp_up_time_seconds} seconds
- **Video Duration**: {config.video_duration_seconds} seconds
- **Video Resolution**: {config.video_resolution[0]}x{config.video_resolution[1]}
- **API Base URL**: {config.api_base_url}

## Summary Metrics
- **Total Requests**: {metrics.total_requests}
- **Successful Requests**: {metrics.successful_requests}
- **Failed Requests**: {metrics.failed_requests}
- **Error Rate**: {metrics.error_rate:.2f}%
- **Requests per Second**: {metrics.requests_per_second:.2f}
- **Peak Concurrent Users**: {metrics.concurrent_users_peak}

## API Response Time Analysis
- **Average Response Time**: {statistics.mean(metrics.api_response_times) if metrics.api_response_times else 0:.3f}s
- **P50 Response Time**: {metrics.p50_response_time:.3f}s
- **P95 Response Time**: {metrics.p95_response_time:.3f}s
- **P99 Response Time**: {metrics.p99_response_time:.3f}s
- **Min Response Time**: {min(metrics.api_response_times) if metrics.api_response_times else 0:.3f}s
- **Max Response Time**: {max(metrics.api_response_times) if metrics.api_response_times else 0:.3f}s

## Job Processing Analysis
- **Total Jobs Processed**: {len(metrics.job_processing_times)}
- **Average Processing Time**: {statistics.mean(metrics.job_processing_times) if metrics.job_processing_times else 0:.3f}s
- **Min Processing Time**: {min(metrics.job_processing_times) if metrics.job_processing_times else 0:.3f}s
- **Max Processing Time**: {max(metrics.job_processing_times) if metrics.job_processing_times else 0:.3f}s

## System Performance
- **Average Worker Utilization**: {statistics.mean(metrics.worker_utilization) if metrics.worker_utilization else 0:.2f}%
- **Peak Worker Utilization**: {max(metrics.worker_utilization) if metrics.worker_utilization else 0:.2f}%
- **Min Worker Utilization**: {min(metrics.worker_utilization) if metrics.worker_utilization else 0:.2f}%

## Recommendations
"""
        
        # Add recommendations based on results
        if metrics.error_rate > 5:
            report += "- **HIGH ERROR RATE**: Consider investigating API stability under load\n"
        if metrics.p95_response_time > 5.0:
            report += "- **HIGH LATENCY**: API response times are too slow for production\n"
        if max(metrics.worker_utilization) if metrics.worker_utilization else 0 > 90:
            report += "- **HIGH UTILIZATION**: Workers are near capacity, consider scaling\n"
        if metrics.requests_per_second < 1.0:
            report += "- **LOW THROUGHPUT**: System throughput is below expected levels\n"
        
        if not report.endswith("\n## Recommendations\n"):
            report += "- System performance is within acceptable ranges\n"
        
        report += f"""
## Test Timestamp
- **Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Notes
- Test videos were synthetic with shrimp-like objects
- Results may vary with real shrimp videos
- Network conditions may affect results
"""
        
        # Save to file if specified
        if output_file:
            with open(output_file, 'w') as f:
                f.write(report)
            logger.info(f"Load test report saved to: {output_file}")
        
        return report


async def run_load_test_scenario(config: LoadTestConfig, scenario_name: str) -> Tuple[TestMetrics, str]:
    """Run a single load test scenario."""
    logger.info(f"Running load test scenario: {scenario_name}")
    
    runner = LoadTestRunner(config)
    metrics = await runner.run_load_test()
    
    reporter = LoadTestReporter()
    report = reporter.generate_report(metrics, config)
    
    print(f"\n{'='*60}")
    print(f"LOAD TEST RESULTS: {scenario_name}")
    print(f"{'='*60}")
    print(f"Concurrent Users: {config.concurrent_users}")
    print(f"Total Requests: {metrics.total_requests}")
    print(f"Success Rate: {((metrics.successful_requests/metrics.total_requests)*100):.1f}%")
    print(f"Error Rate: {metrics.error_rate:.1f}%")
    print(f"Requests/sec: {metrics.requests_per_second:.2f}")
    print(f"P95 Response Time: {metrics.p95_response_time:.3f}s")
    print(f"Peak Worker Utilization: {max(metrics.worker_utilization) if metrics.worker_utilization else 0:.1f}%")
    print(f"{'='*60}")
    
    return metrics, report


async def main():
    """Main function to run load test scenarios."""
    logger.info("Starting Shrimp Counting API Load Testing Suite")
    
    # Define test scenarios
    scenarios = [
        ("10 Concurrent Users", LoadTestConfig(
            concurrent_users=10,
            test_duration_seconds=60,
            ramp_up_time_seconds=5
        )),
        ("50 Concurrent Users", LoadTestConfig(
            concurrent_users=50,
            test_duration_seconds=120,
            ramp_up_time_seconds=10
        )),
        ("100 Concurrent Users", LoadTestConfig(
            concurrent_users=100,
            test_duration_seconds=180,
            ramp_up_time_seconds=15
        ))
    ]
    
    results = []
    all_reports = []
    
    for scenario_name, config in scenarios:
        try:
            metrics, report = await run_load_test_scenario(config, scenario_name)
            results.append((scenario_name, metrics))
            all_reports.append(f"\n{'='*80}\n{report}\n{'='*80}")
        except Exception as e:
            logger.error(f"Scenario {scenario_name} failed: {e}")
            continue
    
    # Generate summary report
    summary_report = generate_summary_report(results)
    all_reports.append(f"\n{'='*80}\n{summary_report}\n{'='*80}")
    
    # Save comprehensive report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = f"load_test_report_{timestamp}.md"
    
    with open(report_file, 'w') as f:
        f.write("# Shrimp Counting API Load Test Suite Report\n\n")
        f.write(f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("## Test Scenarios\n\n")
        for scenario_name, _ in scenarios:
            f.write(f"- {scenario_name}\n")
        f.write("\n" + "\n".join(all_reports))
    
    logger.info(f"Comprehensive load test report saved to: {report_file}")
    print(f"\nLoad testing completed. Report saved to: {report_file}")


def generate_summary_report(results: List[Tuple[str, TestMetrics]]) -> str:
    """Generate a summary report comparing all test scenarios."""
    summary = """
# Load Test Summary Report

## Scenario Comparison

| Scenario | Users | Success Rate | Error Rate | RPS | P95 Latency | Peak Utilization |
|----------|-------|--------------|------------|-----|-------------|------------------|
"""
    
    for scenario_name, metrics in results:
        success_rate = (metrics.successful_requests / metrics.total_requests * 100) if metrics.total_requests > 0 else 0
        peak_util = max(metrics.worker_utilization) if metrics.worker_utilization else 0
        summary += f"| {scenario_name} | {metrics.concurrent_users} | {success_rate:.1f}% | {metrics.error_rate:.1f}% | {metrics.requests_per_second:.2f} | {metrics.p95_response_time:.3f}s | {peak_util:.1f}% |\n"
    
    summary += """
## Performance Trends

"""
    
    # Analyze trends
    if len(results) >= 2:
        first_metrics = results[0][1]
        last_metrics = results[-1][1]
        
        rps_change = ((last_metrics.requests_per_second - first_metrics.requests_per_second) / first_metrics.requests_per_second * 100) if first_metrics.requests_per_second > 0 else 0
        latency_change = ((last_metrics.p95_response_time - first_metrics.p95_response_time) / first_metrics.p95_response_time * 100) if first_metrics.p95_response_time > 0 else 0
        error_change = last_metrics.error_rate - first_metrics.error_rate
        
        summary += f"- **Throughput Change**: {rps_change:+.1f}% (from {first_metrics.requests_per_second:.2f} to {last_metrics.requests_per_second:.2f} RPS)\n"
        summary += f"- **Latency Change**: {latency_change:+.1f}% (from {first_metrics.p95_response_time:.3f}s to {last_metrics.p95_response_time:.3f}s)\n"
        summary += f"- **Error Rate Change**: {error_change:+.1f}% (from {first_metrics.error_rate:.1f}% to {last_metrics.error_rate:.1f}%)\n"
    
    summary += """
## Recommendations

Based on the load test results:

1. **Scaling Strategy**: Determine optimal number of workers based on peak utilization
2. **Performance Optimization**: Address bottlenecks identified in high-load scenarios
3. **Error Handling**: Improve error handling for high-concurrency situations
4. **Monitoring**: Implement real-time monitoring for production deployment

## Next Steps

1. Review individual scenario reports for detailed analysis
2. Implement identified performance improvements
3. Retest with optimized configuration
4. Plan production deployment scaling strategy

"""
    
    return summary


if __name__ == "__main__":
    asyncio.run(main())