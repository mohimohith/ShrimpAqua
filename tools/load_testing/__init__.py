#!/usr/bin/env python3
"""
Load testing tools for the Shrimp Larvae Counting System.

This module provides comprehensive load testing capabilities to simulate
multiple users uploading shrimp videos simultaneously and measure system
performance under various load conditions.
"""

from .load_test_runner import (
    LoadTestConfig,
    TestMetrics,
    VideoGenerator,
    LoadTestUser,
    LoadTestRunner,
    LoadTestReporter,
    run_load_test_scenario,
    generate_summary_report
)

__all__ = [
    'LoadTestConfig',
    'TestMetrics',
    'VideoGenerator',
    'LoadTestUser',
    'LoadTestRunner',
    'LoadTestReporter',
    'run_load_test_scenario',
    'generate_summary_report'
]


def create_default_config(concurrent_users: int = 10) -> LoadTestConfig:
    """Create a default load test configuration."""
    return LoadTestConfig(
        concurrent_users=concurrent_users,
        test_duration_seconds=60,
        ramp_up_time_seconds=10,
        video_duration_seconds=5,
        video_fps=30,
        video_resolution=(640, 480),
        api_base_url="http://localhost:8000",
        upload_endpoint="/api/v1/counting/count",
        status_endpoint="/api/v1/counting/status",
        cleanup_after_test=True,
        max_retries=3,
        retry_delay_seconds=1.0
    )


def run_quick_load_test(concurrent_users: int = 10) -> TestMetrics:
    """Run a quick load test with default configuration."""
    import asyncio
    from .load_test_runner import LoadTestRunner
    
    config = create_default_config(concurrent_users)
    runner = LoadTestRunner(config)
    
    return asyncio.run(runner.run_load_test())


if __name__ == "__main__":
    # Example usage
    print("Shrimp Counting API Load Testing Tools")
    print("=====================================")
    print("Available functions:")
    print("- create_default_config(concurrent_users)")
    print("- run_quick_load_test(concurrent_users)")
    print("- LoadTestRunner(LoadTestConfig)")
    print("- LoadTestReporter.generate_report(metrics, config)")