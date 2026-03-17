"""
File storage service for the shrimp counting system.

This module provides functionality to manage file storage operations
including uploads, downloads, and file organization.
"""

import os
import uuid
import logging
from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any, Union, BinaryIO
from pathlib import Path
import shutil
import hashlib
import mimetypes

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


class FileStorage:
    """Service for managing file storage operations."""
    
    def __init__(self):
        self.base_path = Path(config.storage.base_path)
        self.upload_dir = Path(config.storage.upload_dir)
        self.results_dir = Path(config.storage.results_dir)
        self.temp_dir = Path(config.storage.temp_dir)
        
        # Setup directories
        self.setup_directories()
        
        logger.info(f"Initialized file storage with base path: {self.base_path}")
    
    def setup_directories(self) -> None:
        """Setup required storage directories."""
        directories = [
            self.base_path,
            self.upload_dir,
            self.results_dir,
            self.temp_dir
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        logger.info("Setup storage directories")
    
    def save_file(
        self,
        file_data: Union[bytes, BinaryIO],
        filename: str,
        directory: Optional[Union[str, Path]] = None,
        subdirectory: Optional[str] = None
    ) -> Optional[str]:
        """
        Save a file to storage.
        
        Args:
            file_data: File data (bytes or file-like object)
            filename: Original filename
            directory: Target directory (optional)
            subdirectory: Subdirectory within target directory (optional)
            
        Returns:
            File path if successful, None otherwise
        """
        try:
            # Determine target directory
            if directory:
                target_dir = Path(directory)
            else:
                target_dir = self.upload_dir
            
            # Create subdirectory if specified
            if subdirectory:
                target_dir = target_dir / subdirectory
            
            target_dir.mkdir(parents=True, exist_ok=True)
            
            # Generate unique filename
            file_extension = Path(filename).suffix
            unique_filename = f"{uuid.uuid4()}{file_extension}"
            file_path = target_dir / unique_filename
            
            # Save file
            if isinstance(file_data, bytes):
                with open(file_path, 'wb') as f:
                    f.write(file_data)
            else:
                # File-like object
                with open(file_path, 'wb') as f:
                    shutil.copyfileobj(file_data, f)
            
            logger.info(f"Saved file {filename} to {file_path}")
            return str(file_path)
            
        except Exception as e:
            logger.error(f"Failed to save file {filename}: {e}")
            return None
    
    def get_file(self, file_path: Union[str, Path]) -> Optional[bytes]:
        """
        Get file data from storage.
        
        Args:
            file_path: Path to file
            
        Returns:
            File data as bytes if successful, None otherwise
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                logger.warning(f"File not found: {file_path}")
                return None
            
            with open(file_path, 'rb') as f:
                file_data = f.read()
            
            logger.debug(f"Retrieved file {file_path}")
            return file_data
            
        except Exception as e:
            logger.error(f"Failed to get file {file_path}: {e}")
            return None
    
    def delete_file(self, file_path: Union[str, Path]) -> bool:
        """
        Delete a file from storage.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if deletion successful, False otherwise
        """
        try:
            file_path = Path(file_path)
            
            if file_path.exists():
                file_path.unlink()
                logger.info(f"Deleted file {file_path}")
                return True
            else:
                logger.warning(f"File not found for deletion: {file_path}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to delete file {file_path}: {e}")
            return False
    
    def list_files(
        self,
        directory: Optional[Union[str, Path]] = None,
        pattern: Optional[str] = None
    ) -> List[str]:
        """
        List files in a directory.
        
        Args:
            directory: Directory to list files from (optional)
            pattern: Glob pattern to filter files (optional)
            
        Returns:
            List of file paths
        """
        try:
            if directory:
                search_dir = Path(directory)
            else:
                search_dir = self.base_path
            
            if not search_dir.exists():
                logger.warning(f"Directory not found: {search_dir}")
                return []
            
            if pattern:
                files = [str(f) for f in search_dir.glob(pattern) if f.is_file()]
            else:
                files = [str(f) for f in search_dir.iterdir() if f.is_file()]
            
            logger.debug(f"Listed {len(files)} files in {search_dir}")
            return files
            
        except Exception as e:
            logger.error(f"Failed to list files in {directory}: {e}")
            return []
    
    def list_directories(
        self,
        directory: Optional[Union[str, Path]] = None
    ) -> List[str]:
        """
        List directories in a directory.
        
        Args:
            directory: Directory to list subdirectories from (optional)
            
        Returns:
            List of directory paths
        """
        try:
            if directory:
                search_dir = Path(directory)
            else:
                search_dir = self.base_path
            
            if not search_dir.exists():
                logger.warning(f"Directory not found: {search_dir}")
                return []
            
            directories = [str(d) for d in search_dir.iterdir() if d.is_dir()]
            
            logger.debug(f"Listed {len(directories)} directories in {search_dir}")
            return directories
            
        except Exception as e:
            logger.error(f"Failed to list directories in {directory}: {e}")
            return []
    
    def file_exists(self, file_path: Union[str, Path]) -> bool:
        """
        Check if a file exists.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if file exists, False otherwise
        """
        try:
            file_path = Path(file_path)
            exists = file_path.exists() and file_path.is_file()
            
            if not exists:
                logger.debug(f"File does not exist: {file_path}")
            
            return exists
            
        except Exception as e:
            logger.error(f"Failed to check if file exists {file_path}: {e}")
            return False
    
    def get_file_info(self, file_path: Union[str, Path]) -> Optional[Dict[str, Any]]:
        """
        Get file information.
        
        Args:
            file_path: Path to file
            
        Returns:
            File information or None if file not found
        """
        try:
            file_path = Path(file_path)
            
            if not file_path.exists():
                return None
            
            stat = file_path.stat()
            
            # Get MIME type
            mime_type, _ = mimetypes.guess_type(str(file_path))
            if not mime_type:
                mime_type = 'application/octet-stream'
            
            # Calculate file hash
            file_hash = self._calculate_file_hash(file_path)
            
            file_info = {
                'path': str(file_path),
                'filename': file_path.name,
                'size': stat.st_size,
                'created_at': datetime.fromtimestamp(stat.st_ctime),
                'modified_at': datetime.fromtimestamp(stat.st_mtime),
                'mime_type': mime_type,
                'extension': file_path.suffix,
                'hash': file_hash
            }
            
            return file_info
            
        except Exception as e:
            logger.error(f"Failed to get file info for {file_path}: {e}")
            return None
    
    def move_file(
        self,
        source_path: Union[str, Path],
        destination_path: Union[str, Path]
    ) -> bool:
        """
        Move a file to a new location.
        
        Args:
            source_path: Current file path
            destination_path: New file path
            
        Returns:
            True if move successful, False otherwise
        """
        try:
            source_path = Path(source_path)
            destination_path = Path(destination_path)
            
            if not source_path.exists():
                logger.warning(f"Source file not found: {source_path}")
                return False
            
            # Create destination directory if it doesn't exist
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Move file
            shutil.move(str(source_path), str(destination_path))
            
            logger.info(f"Moved file from {source_path} to {destination_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to move file from {source_path} to {destination_path}: {e}")
            return False
    
    def copy_file(
        self,
        source_path: Union[str, Path],
        destination_path: Union[str, Path]
    ) -> bool:
        """
        Copy a file to a new location.
        
        Args:
            source_path: Source file path
            destination_path: Destination file path
            
        Returns:
            True if copy successful, False otherwise
        """
        try:
            source_path = Path(source_path)
            destination_path = Path(destination_path)
            
            if not source_path.exists():
                logger.warning(f"Source file not found: {source_path}")
                return False
            
            # Create destination directory if it doesn't exist
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Copy file
            shutil.copy2(str(source_path), str(destination_path))
            
            logger.info(f"Copied file from {source_path} to {destination_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to copy file from {source_path} to {destination_path}: {e}")
            return False
    
    def cleanup_temp_files(self, max_age_hours: int = 24) -> int:
        """
        Clean up temporary files older than specified age.
        
        Args:
            max_age_hours: Maximum age in hours for temp files
            
        Returns:
            Number of files cleaned up
        """
        try:
            cutoff_time = datetime.utcnow() - timedelta(hours=max_age_hours)
            cleaned_count = 0
            
            # Clean up temp directory
            for file_path in self.temp_dir.rglob('*'):
                try:
                    if file_path.is_file():
                        file_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                        if file_time < cutoff_time:
                            file_path.unlink()
                            cleaned_count += 1
                    elif file_path.is_dir():
                        # Check if directory is old
                        dir_time = datetime.fromtimestamp(file_path.stat().st_mtime)
                        if dir_time < cutoff_time:
                            shutil.rmtree(file_path)
                            cleaned_count += 1
                            
                except Exception as e:
                    logger.warning(f"Failed to clean up temp file {file_path}: {e}")
            
            logger.info(f"Cleaned up {cleaned_count} old temp files")
            return cleaned_count
            
        except Exception as e:
            logger.error(f"Failed to cleanup temp files: {e}")
            return 0
    
    def get_storage_usage(self) -> Dict[str, Any]:
        """
        Get storage usage statistics.
        
        Returns:
            Storage usage information
        """
        try:
            # Calculate directory sizes
            upload_size = self._get_directory_size(self.upload_dir)
            results_size = self._get_directory_size(self.results_dir)
            temp_size = self._get_directory_size(self.temp_dir)
            
            total_size = upload_size + results_size + temp_size
            
            usage_stats = {
                'upload_directory': {
                    'path': str(self.upload_dir),
                    'size_bytes': upload_size,
                    'size_mb': upload_size / (1024 * 1024),
                    'file_count': self._count_files(self.upload_dir)
                },
                'results_directory': {
                    'path': str(self.results_dir),
                    'size_bytes': results_size,
                    'size_mb': results_size / (1024 * 1024),
                    'file_count': self._count_files(self.results_dir)
                },
                'temp_directory': {
                    'path': str(self.temp_dir),
                    'size_bytes': temp_size,
                    'size_mb': temp_size / (1024 * 1024),
                    'file_count': self._count_files(self.temp_dir)
                },
                'total': {
                    'size_bytes': total_size,
                    'size_mb': total_size / (1024 * 1024)
                }
            }
            
            return usage_stats
            
        except Exception as e:
            logger.error(f"Failed to get storage usage: {e}")
            return {}
    
    def _calculate_file_hash(self, file_path: Path) -> str:
        """Calculate MD5 hash of file."""
        try:
            hash_md5 = hashlib.md5()
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception:
            return ""
    
    def _get_directory_size(self, directory: Path) -> int:
        """Get total size of directory in bytes."""
        total_size = 0
        
        try:
            for file_path in directory.rglob('*'):
                if file_path.is_file():
                    total_size += file_path.stat().st_size
        except Exception:
            pass
        
        return total_size
    
    def _count_files(self, directory: Path) -> int:
        """Count number of files in directory."""
        count = 0
        
        try:
            for file_path in directory.rglob('*'):
                if file_path.is_file():
                    count += 1
        except Exception:
            pass
        
        return count
    
    def cleanup(self) -> None:
        """Cleanup storage service resources."""
        logger.info("File storage cleanup completed")


class FileStorageManager:
    """High-level file storage manager."""
    
    def __init__(self):
        self.file_storage = FileStorage()
        
        logger.info("Initialized file storage manager")
    
    def upload_file(
        self,
        file_data: Union[bytes, BinaryIO],
        filename: str,
        category: str = 'upload'
    ) -> Optional[str]:
        """
        Upload a file to storage.
        
        Args:
            file_data: File data
            filename: Original filename
            category: File category (upload, results, temp)
            
        Returns:
            File path if successful, None otherwise
        """
        try:
            if category == 'upload':
                directory = self.file_storage.upload_dir
            elif category == 'results':
                directory = self.file_storage.results_dir
            elif category == 'temp':
                directory = self.file_storage.temp_dir
            else:
                logger.error(f"Unknown file category: {category}")
                return None
            
            return self.file_storage.save_file(file_data, filename, directory)
            
        except Exception as e:
            logger.error(f"Failed to upload file {filename}: {e}")
            return None
    
    def download_file(self, file_path: Union[str, Path]) -> Optional[bytes]:
        """
        Download a file from storage.
        
        Args:
            file_path: Path to file
            
        Returns:
            File data if successful, None otherwise
        """
        return self.file_storage.get_file(file_path)
    
    def cleanup(self) -> None:
        """Cleanup manager resources."""
        self.file_storage.cleanup()
        logger.info("File storage manager cleanup completed")


def create_file_storage() -> FileStorage:
    """Factory function to create a file storage service."""
    return FileStorage()


def create_file_storage_manager() -> FileStorageManager:
    """Factory function to create a file storage manager."""
    return FileStorageManager()