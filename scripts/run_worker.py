#!/usr/bin/env python3
"""
Script to run the shrimp counting job worker.

This script provides a command-line interface to start the job processing worker
that handles shrimp counting jobs in the background.
"""

import os
import sys
import logging
import argparse
import signal
import time
from pathlib import Path
import threading

# Add the project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from workers.job_processor import JobProcessor
from core.logging import setup_logging
from core.config import config

# Setup logging
setup_logging()

logger = logging.getLogger(__name__)


class WorkerManager:
    """Manager for the job processing worker."""
    
    def __init__(self):
        self.job_processor = JobProcessor()
        self.running = False
        self.worker_thread = None
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        logger.info(f"Received signal {signum}, shutting down worker...")
        self.stop()
    
    def start(self):
        """Start the worker."""
        try:
            self.running = True
            logger.info("Starting shrimp counting worker")
            
            # Start worker thread
            self.worker_thread = threading.Thread(
                target=self._worker_loop,
                daemon=True,
                name="WorkerManager"
            )
            self.worker_thread.start()
            
            # Keep main thread alive
            while self.running:
                time.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("Worker shutdown requested by user")
        except Exception as e:
            logger.error(f"Worker failed: {e}")
        finally:
            self.stop()
    
    def stop(self):
        """Stop the worker."""
        if not self.running:
            return
        
        logger.info("Stopping worker...")
        self.running = False
        
        # Wait for worker thread to finish
        if self.worker_thread and self.worker_thread.is_alive():
            self.worker_thread.join(timeout=10.0)
        
        # Cleanup
        self.job_processor.cleanup()
        logger.info("Worker stopped")
    
    def _worker_loop(self):
        """Main worker loop."""
        while self.running:
            try:
                # Check for pending jobs and process them
                # This is a simplified example - in a real implementation,
                # you might use a message queue or database polling
                
                # For now, just sleep to prevent high CPU usage
                time.sleep(5)
                
            except Exception as e:
                logger.error(f"Error in worker loop: {e}")
                time.sleep(5)


def main():
    """Main entry point for running the worker."""
    parser = argparse.ArgumentParser(description='Run the Shrimp Counting job worker')
    
    parser.add_argument(
        '--debug',
        action='store_true',
        help='Enable debug mode'
    )
    
    args = parser.parse_args()
    
    try:
        # Create and start worker manager
        worker_manager = WorkerManager()
        worker_manager.start()
        
    except Exception as e:
        logger.error(f"Failed to start worker: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()