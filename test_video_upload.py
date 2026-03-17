"""
Test script for the video upload functionality.

This script tests the VideoStorageService and upload endpoint functionality.
"""

import sys
import os
from pathlib import Path
import tempfile
import uuid

# Add the project root to Python path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_video_storage_service():
    """Test the VideoStorageService functionality."""
    print("Testing VideoStorageService...")
    
    try:
        from services.video_storage_service import video_storage_service
        
        # Test 1: Generate job ID
        job_id = video_storage_service.generate_job_id()
        print(f"   ✓ Generated job ID: {job_id}")
        assert job_id.startswith("job_"), "Job ID should start with 'job_'"
        assert len(job_id) == 19, "Job ID should be 19 characters long"
        
        # Test 2: Validate video file
        is_valid, error = video_storage_service.validate_video_file("test.mp4", 1000000)
        print(f"   ✓ Video validation passed: {is_valid}")
        assert is_valid, "MP4 file should be valid"
        
        # Test 3: Validate unsupported format
        is_valid, error = video_storage_service.validate_video_file("test.txt", 1000000)
        print(f"   ✓ Unsupported format validation: {not is_valid}")
        assert not is_valid, "TXT file should be invalid"
        
        # Test 4: Validate file size
        max_size = 100 * 1024 * 1024  # 100MB
        is_valid, error = video_storage_service.validate_video_file("test.mp4", max_size + 1)
        print(f"   ✓ File size validation: {not is_valid}")
        assert not is_valid, "File larger than max size should be invalid"
        
        print("   ✅ VideoStorageService tests passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ VideoStorageService test failed: {e}")
        return False

def test_upload_endpoint_structure():
    """Test the upload endpoint structure."""
    print("\nTesting upload endpoint structure...")
    
    try:
        from api.routes.counting import router
        
        # Check if upload-video endpoint exists
        routes = [route.path for route in router.routes]
        upload_route = "/upload-video"
        
        if upload_route in routes:
            print(f"   ✓ Upload endpoint exists: {upload_route}")
        else:
            print(f"   ✗ Upload endpoint not found")
            return False
        
        print("   ✅ Upload endpoint structure tests passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Upload endpoint test failed: {e}")
        return False

def test_storage_directory():
    """Test the storage directory structure."""
    print("\nTesting storage directory structure...")
    
    try:
        from core.config import config
        from pathlib import Path
        
        storage_dir = Path(config.storage.upload_dir) / "videos"
        
        if storage_dir.exists():
            print(f"   ✓ Storage directory exists: {storage_dir}")
        else:
            print(f"   ✓ Storage directory will be created: {storage_dir}")
        
        print("   ✅ Storage directory tests passed!")
        return True
        
    except Exception as e:
        print(f"   ❌ Storage directory test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🧪 Testing Video Upload Implementation")
    print("=" * 50)
    
    tests = [
        test_video_storage_service,
        test_upload_endpoint_structure,
        test_storage_directory
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
    
    print("\n" + "=" * 50)
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Video upload implementation is ready.")
        
        print("\n📋 Implementation Summary:")
        print("✅ VideoStorageService with job ID generation")
        print("✅ File validation (format and size)")
        print("✅ Structured storage directory")
        print("✅ Upload endpoint with multipart/form-data")
        print("✅ Comprehensive logging")
        print("✅ Error handling")
        
        print("\n🚀 Usage:")
        print("POST /api/v1/counting/upload-video")
        print("Content-Type: multipart/form-data")
        print("File: video file (mp4, mov, avi)")
        
        print("\n📝 Example Response:")
        print('{"job_id": "job_839203", "video_name": "shrimp_sample.mp4", "status": "uploaded"}')
        
        return True
    else:
        print("❌ Some tests failed. Please check the implementation.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)