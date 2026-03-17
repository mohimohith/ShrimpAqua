"""
API routes for the shrimp counting system.

This module defines all RESTful API endpoints for video upload,
processing, and result retrieval.
"""

import os
import uuid
import logging
from datetime import datetime
from typing import Dict, Any, Optional
from pathlib import Path

from flask import Blueprint, request, jsonify, current_app
from werkzeug.utils import secure_filename
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

from core.logging import get_logger
from core.config import config
from core.constants import JobStatus, DetectionStatus
from services.job_service import JobService
from services.video_service import VideoService
from services.result_service import ResultService
from workers.job_processor import JobProcessor

logger = get_logger(__name__)

# Create blueprint
api_bp = Blueprint('api', __name__, url_prefix='/api')


@api_bp.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint."""
    return jsonify({
        'status': 'healthy',
        'timestamp': datetime.utcnow().isoformat(),
        'version': '1.0.0'
    })


@api_bp.route('/upload', methods=['POST'])
def upload_video():
    """
    Upload a video file for shrimp counting.
    
    Expected form data:
    - file: Video file (MP4, AVI, MOV, etc.)
    - job_id: Optional job ID (will be generated if not provided)
    - config: Optional JSON configuration for processing
    
    Returns:
        JSON response with job information
    """
    try:
        # Check if file was uploaded
        if 'file' not in request.files:
            return jsonify({
                'error': 'No file provided',
                'message': 'Please upload a video file'
            }), 400
        
        file = request.files['file']
        
        # Check if file has a name
        if file.filename == '':
            return jsonify({
                'error': 'No file selected',
                'message': 'Please select a file to upload'
            }), 400
        
        # Validate file type
        if not _allowed_file(file.filename):
            return jsonify({
                'error': 'Invalid file type',
                'message': f'File type not supported. Allowed types: {", ".join(config.video.supported_formats)}'
            }), 400
        
        # Get optional job ID
        job_id = request.form.get('job_id', str(uuid.uuid4()))
        
        # Get optional configuration
        config_data = request.form.get('config', '{}')
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        upload_dir = Path(current_app.config['UPLOAD_FOLDER'])
        upload_dir.mkdir(parents=True, exist_ok=True)
        
        # Create unique filename to avoid conflicts
        file_extension = Path(filename).suffix
        unique_filename = f"{job_id}{file_extension}"
        file_path = upload_dir / unique_filename
        
        file.save(str(file_path))
        
        # Create job in database
        job_service = JobService()
        job = job_service.create_job(
            job_id=job_id,
            video_path=str(file_path),
            original_filename=filename,
            config=config_data
        )
        
        # Start processing job
        job_processor = JobProcessor()
        job_processor.process_job(job_id)
        
        return jsonify({
            'job_id': job_id,
            'status': job.status,
            'message': 'Video uploaded successfully',
            'upload_time': job.created_at.isoformat(),
            'file_size': file_path.stat().st_size,
            'original_filename': filename
        }), 201
        
    except RequestEntityTooLarge:
        return jsonify({
            'error': 'File too large',
            'message': f'File size exceeds maximum limit of {config.api.max_upload_size}MB'
        }), 413
    
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        return jsonify({
            'error': 'Upload failed',
            'message': str(e)
        }), 500


@api_bp.route('/jobs', methods=['GET'])
def list_jobs():
    """
    List all jobs with optional filtering.
    
    Query parameters:
    - status: Filter by job status (pending, processing, completed, failed)
    - limit: Maximum number of jobs to return
    - offset: Number of jobs to skip
    
    Returns:
        JSON response with list of jobs
    """
    try:
        job_service = JobService()
        
        # Get query parameters
        status = request.args.get('status')
        limit = request.args.get('limit', default=20, type=int)
        offset = request.args.get('offset', default=0, type=int)
        
        # Validate parameters
        if limit > 100:
            limit = 100
        if limit < 1:
            limit = 1
        if offset < 0:
            offset = 0
        
        # Get jobs
        jobs = job_service.get_jobs(status=status, limit=limit, offset=offset)
        
        # Convert to JSON format
        job_list = []
        for job in jobs:
            job_list.append({
                'job_id': job.job_id,
                'status': job.status,
                'created_at': job.created_at.isoformat(),
                'updated_at': job.updated_at.isoformat(),
                'original_filename': job.original_filename,
                'video_path': job.video_path,
                'shrimp_count': job.shrimp_count,
                'processing_time': job.processing_time,
                'error_message': job.error_message
            })
        
        return jsonify({
            'jobs': job_list,
            'total': len(job_list),
            'limit': limit,
            'offset': offset
        })
        
    except Exception as e:
        logger.error(f"Failed to list jobs: {e}")
        return jsonify({
            'error': 'Failed to list jobs',
            'message': str(e)
        }), 500


@api_bp.route('/jobs/<job_id>', methods=['GET'])
def get_job_status(job_id: str):
    """
    Get status of a specific job.
    
    Args:
        job_id: Job ID
    
    Returns:
        JSON response with job status and details
    """
    try:
        job_service = JobService()
        job = job_service.get_job(job_id)
        
        if not job:
            return jsonify({
                'error': 'Job not found',
                'message': f'Job with ID {job_id} not found'
            }), 404
        
        # Get job progress if available
        progress = job_service.get_job_progress(job_id)
        
        response = {
            'job_id': job.job_id,
            'status': job.status,
            'created_at': job.created_at.isoformat(),
            'updated_at': job.updated_at.isoformat(),
            'original_filename': job.original_filename,
            'video_path': job.video_path,
            'shrimp_count': job.shrimp_count,
            'processing_time': job.processing_time,
            'error_message': job.error_message
        }
        
        if progress:
            response['progress'] = progress
        
        return jsonify(response)
        
    except Exception as e:
        logger.error(f"Failed to get job status: {e}")
        return jsonify({
            'error': 'Failed to get job status',
            'message': str(e)
        }), 500


@api_bp.route('/jobs/<job_id>/results', methods=['GET'])
def get_job_results(job_id: str):
    """
    Get results for a completed job.
    
    Args:
        job_id: Job ID
    
    Returns:
        JSON response with detailed results
    """
    try:
        result_service = ResultService()
        results = result_service.get_results(job_id)
        
        if not results:
            return jsonify({
                'error': 'Results not found',
                'message': f'No results found for job {job_id}'
            }), 404
        
        return jsonify(results)
        
    except Exception as e:
        logger.error(f"Failed to get job results: {e}")
        return jsonify({
            'error': 'Failed to get results',
            'message': str(e)
        }), 500


@api_bp.route('/jobs/<job_id>/cancel', methods=['POST'])
def cancel_job(job_id: str):
    """
    Cancel a pending or processing job.
    
    Args:
        job_id: Job ID
    
    Returns:
        JSON response with cancellation status
    """
    try:
        job_service = JobService()
        job = job_service.get_job(job_id)
        
        if not job:
            return jsonify({
                'error': 'Job not found',
                'message': f'Job with ID {job_id} not found'
            }), 404
        
        if job.status not in [JobStatus.PENDING, JobStatus.PROCESSING]:
            return jsonify({
                'error': 'Cannot cancel job',
                'message': f'Job is already {job.status.lower()} and cannot be cancelled'
            }), 400
        
        # Cancel job
        job_service.cancel_job(job_id)
        
        return jsonify({
            'job_id': job_id,
            'status': 'cancelled',
            'message': 'Job has been cancelled successfully'
        })
        
    except Exception as e:
        logger.error(f"Failed to cancel job: {e}")
        return jsonify({
            'error': 'Failed to cancel job',
            'message': str(e)
        }), 500


@api_bp.route('/jobs/<job_id>/retry', methods=['POST'])
def retry_job(job_id: str):
    """
    Retry a failed job.
    
    Args:
        job_id: Job ID
    
    Returns:
        JSON response with retry status
    """
    try:
        job_service = JobService()
        job = job_service.get_job(job_id)
        
        if not job:
            return jsonify({
                'error': 'Job not found',
                'message': f'Job with ID {job_id} not found'
            }), 404
        
        if job.status != JobStatus.FAILED:
            return jsonify({
                'error': 'Cannot retry job',
                'message': f'Job must be in failed status to retry, current status: {job.status.lower()}'
            }), 400
        
        # Reset job status and retry
        job_service.retry_job(job_id)
        
        # Start processing
        job_processor = JobProcessor()
        job_processor.process_job(job_id)
        
        return jsonify({
            'job_id': job_id,
            'status': 'processing',
            'message': 'Job retry has been initiated'
        })
        
    except Exception as e:
        logger.error(f"Failed to retry job: {e}")
        return jsonify({
            'error': 'Failed to retry job',
            'message': str(e)
        }), 500


@api_bp.route('/batch/upload', methods=['POST'])
def batch_upload():
    """
    Upload multiple video files for batch processing.
    
    Expected form data:
    - files: Multiple video files
    - config: Optional JSON configuration for processing
    
    Returns:
        JSON response with batch upload status
    """
    try:
        # Check if files were uploaded
        if 'files' not in request.files:
            return jsonify({
                'error': 'No files provided',
                'message': 'Please upload one or more video files'
            }), 400
        
        files = request.files.getlist('files')
        
        if not files or all(f.filename == '' for f in files):
            return jsonify({
                'error': 'No files selected',
                'message': 'Please select one or more files to upload'
            }), 400
        
        # Validate file types
        invalid_files = []
        for file in files:
            if not _allowed_file(file.filename):
                invalid_files.append(file.filename)
        
        if invalid_files:
            return jsonify({
                'error': 'Invalid file types',
                'message': f'Invalid file types: {", ".join(invalid_files)}. Allowed types: {", ".join(config.video.supported_formats)}'
            }), 400
        
        # Get optional configuration
        config_data = request.form.get('config', '{}')
        
        # Process uploads
        job_service = JobService()
        upload_results = []
        
        for file in files:
            try:
                # Generate job ID
                job_id = str(uuid.uuid4())
                
                # Save file
                filename = secure_filename(file.filename)
                upload_dir = Path(current_app.config['UPLOAD_FOLDER'])
                upload_dir.mkdir(parents=True, exist_ok=True)
                
                file_extension = Path(filename).suffix
                unique_filename = f"{job_id}{file_extension}"
                file_path = upload_dir / unique_filename
                
                file.save(str(file_path))
                
                # Create job
                job = job_service.create_job(
                    job_id=job_id,
                    video_path=str(file_path),
                    original_filename=filename,
                    config=config_data
                )
                
                # Start processing
                job_processor = JobProcessor()
                job_processor.process_job(job_id)
                
                upload_results.append({
                    'job_id': job_id,
                    'original_filename': filename,
                    'status': 'uploaded',
                    'file_size': file_path.stat().st_size
                })
                
            except Exception as e:
                upload_results.append({
                    'original_filename': file.filename,
                    'status': 'failed',
                    'error': str(e)
                })
        
        success_count = sum(1 for r in upload_results if r['status'] == 'uploaded')
        failed_count = len(upload_results) - success_count
        
        return jsonify({
            'total_files': len(files),
            'successful_uploads': success_count,
            'failed_uploads': failed_count,
            'results': upload_results
        })
        
    except Exception as e:
        logger.error(f"Batch upload failed: {e}")
        return jsonify({
            'error': 'Batch upload failed',
            'message': str(e)
        }), 500


@api_bp.route('/stats', methods=['GET'])
def get_system_stats():
    """
    Get system statistics and metrics.
    
    Returns:
        JSON response with system statistics
    """
    try:
        job_service = JobService()
        
        # Get job statistics
        total_jobs = job_service.get_job_count()
        pending_jobs = job_service.get_job_count(JobStatus.PENDING)
        processing_jobs = job_service.get_job_count(JobStatus.PROCESSING)
        completed_jobs = job_service.get_job_count(JobStatus.COMPLETED)
        failed_jobs = job_service.get_job_count(JobStatus.FAILED)
        
        # Calculate success rate
        if total_jobs > 0:
            success_rate = (completed_jobs / total_jobs) * 100
        else:
            success_rate = 0
        
        # Get storage usage
        upload_dir = Path(current_app.config['UPLOAD_FOLDER'])
        results_dir = Path(current_app.config['RESULT_FOLDER'])
        
        upload_size = _get_directory_size(upload_dir)
        results_size = _get_directory_size(results_dir)
        
        stats = {
            'jobs': {
                'total': total_jobs,
                'pending': pending_jobs,
                'processing': processing_jobs,
                'completed': completed_jobs,
                'failed': failed_jobs,
                'success_rate_percent': round(success_rate, 2)
            },
            'storage': {
                'upload_directory': str(upload_dir),
                'upload_size_bytes': upload_size,
                'results_directory': str(results_dir),
                'results_size_bytes': results_size,
                'total_size_bytes': upload_size + results_size
            },
            'system': {
                'api_version': '1.0.0',
                'python_version': os.sys.version.split()[0],
                'flask_version': '2.0.1'  # This would be dynamic in real implementation
            }
        }
        
        return jsonify(stats)
        
    except Exception as e:
        logger.error(f"Failed to get system stats: {e}")
        return jsonify({
            'error': 'Failed to get system stats',
            'message': str(e)
        }), 500


def _allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    allowed_extensions = {ext.lstrip('.') for ext in config.video.supported_formats}
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_extensions


def _get_directory_size(directory: Path) -> int:
    """Get total size of directory in bytes."""
    total_size = 0
    try:
        for file_path in directory.rglob('*'):
            if file_path.is_file():
                total_size += file_path.stat().st_size
    except Exception:
        pass
    return total_size