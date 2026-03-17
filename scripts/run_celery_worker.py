"""
Celery worker startup script for the Shrimp Counting System.

This script starts a Celery worker for processing shrimp counting tasks.
"""

import os
import sys
from pathlib import Path

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def main():
    """Start the Celery worker."""
    print("🚀 Starting Shrimp Counting Celery Worker")
    print("=" * 50)
    
    # Set environment variables for Celery
    os.environ.setdefault('CELERY_CONFIG_MODULE', 'workers.celery_config')
    
    # Import Celery app
    from workers.async_tasks import celery_app
    
    # Configure worker options
    worker_options = {
        'broker': celery_app.conf.broker_url,
        'loglevel': 'info',
        'concurrency': 2,  # Number of worker processes
        'queues': ['counting', 'batch', 'default'],
        'prefetch_multiplier': 1,
        'task_acks_late': True,
        'max_tasks_per_child': 100,
        'beat': True,  # Enable periodic tasks
        'schedule_filename': 'celerybeat-schedule',
    }
    
    print(f"📊 Worker Configuration:")
    print(f"   Broker: {worker_options['broker']}")
    print(f"   Concurrency: {worker_options['concurrency']}")
    print(f"   Queues: {worker_options['queues']}")
    print(f"   Log Level: {worker_options['loglevel']}")
    print()
    
    try:
        # Start the worker
        print("✅ Starting Celery worker...")
        celery_app.worker_main([
            'worker',
            '--loglevel=info',
            '--concurrency=2',
            '--queues=counting,batch,default',
            '--prefetch-multiplier=1',
            '--task-acks-late',
            '--max-tasks-per-child=100'
        ])
        
    except KeyboardInterrupt:
        print("\n🛑 Worker stopped by user")
    except Exception as e:
        print(f"❌ Worker failed to start: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()