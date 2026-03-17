#!/usr/bin/env python3
"""
Test script for the overlap handler system.

This script validates the overlap detection and handling functionality.
"""

import logging
import numpy as np
import cv2
from pathlib import Path

from core.logging import setup_logging
from counting.overlap_handler import OverlapHandler, OverlapRegion, RefinedDetection, create_overlap_handler

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def test_overlap_handler_creation():
    """Test creating the overlap handler."""
    logger.info("Testing OverlapHandler creation...")
    
    try:
        # Create handler with default parameters
        handler = OverlapHandler()
        assert handler.iou_threshold == 0.5, f"Expected IoU threshold 0.5, got {handler.iou_threshold}"
        assert handler.density_threshold == 10.0, f"Expected density threshold 10.0, got {handler.density_threshold}"
        assert handler.min_overlap_score == 0.3, f"Expected min overlap score 0.3, got {handler.min_overlap_score}"
        assert handler.min_confidence == 0.3, f"Expected min confidence 0.3, got {handler.min_confidence}"
        
        # Test with custom parameters
        custom_handler = OverlapHandler(
            iou_threshold=0.6,
            density_threshold=15.0,
            min_overlap_score=0.4,
            min_confidence=0.5
        )
        assert custom_handler.iou_threshold == 0.6, "Custom IoU threshold not set correctly"
        assert custom_handler.density_threshold == 15.0, "Custom density threshold not set correctly"
        assert custom_handler.min_overlap_score == 0.4, "Custom overlap score not set correctly"
        assert custom_handler.min_confidence == 0.5, "Custom confidence threshold not set correctly"
        
        logger.info("✓ OverlapHandler creation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ OverlapHandler creation test failed: {e}")
        return False


def test_iou_calculation():
    """Test IoU calculation between bounding boxes."""
    logger.info("Testing IoU calculation...")
    
    try:
        handler = OverlapHandler()
        
        # Test non-overlapping boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [20, 20, 30, 30]
        iou = handler._calculate_iou(bbox1, bbox2)
        assert iou == 0.0, f"Non-overlapping boxes should have IoU 0, got {iou}"
        
        # Test identical boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [0, 0, 10, 10]
        iou = handler._calculate_iou(bbox1, bbox2)
        assert iou == 1.0, f"Identical boxes should have IoU 1, got {iou}"
        
        # Test partially overlapping boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [5, 5, 15, 15]
        iou = handler._calculate_iou(bbox1, bbox2)
        expected_iou = 25.0 / 175.0  # intersection=25, union=175
        assert abs(iou - expected_iou) < 1e-6, f"Expected IoU {expected_iou}, got {iou}"
        
        # Test edge case: touching boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [10, 10, 20, 20]
        iou = handler._calculate_iou(bbox1, bbox2)
        assert iou == 0.0, "Touching boxes should have IoU 0"
        
        logger.info("✓ IoU calculation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ IoU calculation test failed: {e}")
        return False


def test_overlap_region_detection():
    """Test detection of high overlap regions."""
    logger.info("Testing overlap region detection...")
    
    try:
        handler = OverlapHandler(
            iou_threshold=0.3,
            density_threshold=5.0,
            min_overlap_score=0.2
        )
        
        # Create test detections with high overlap
        detections = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [120, 120, 170, 170], 'confidence': 0.7, 'class_id': 0},
            {'bbox': [140, 140, 190, 190], 'confidence': 0.9, 'class_id': 0},
            {'bbox': [300, 300, 350, 350], 'confidence': 0.6, 'class_id': 0},  # Separate detection
        ]
        
        overlap_regions = handler.detect_high_overlap_regions(detections)
        assert len(overlap_regions) >= 1, "Should detect at least one overlap region"
        
        # Check the first overlap region
        region = overlap_regions[0]
        assert isinstance(region, OverlapRegion), "Should return OverlapRegion objects"
        assert region.detection_count >= 2, "Overlap region should have at least 2 detections"
        assert region.overlap_score >= 0.0, "Overlap score should be non-negative"
        assert region.overlap_score <= 1.0, "Overlap score should be <= 1.0"
        assert region.avg_confidence > 0.0, "Average confidence should be positive"
        assert region.area > 0, "Area should be positive"
        assert region.shrimp_density >= 0, "Shrimp density should be non-negative"
        
        # Test with no overlapping detections
        non_overlapping_detections = [
            {'bbox': [0, 0, 50, 50], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [100, 100, 150, 150], 'confidence': 0.7, 'class_id': 0},
            {'bbox': [200, 200, 250, 250], 'confidence': 0.9, 'class_id': 0},
        ]
        
        overlap_regions = handler.detect_high_overlap_regions(non_overlapping_detections)
        assert len(overlap_regions) == 0, "Should not detect overlap regions for non-overlapping detections"
        
        logger.info("✓ Overlap region detection test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Overlap region detection test failed: {e}")
        return False


def test_detection_refinement():
    """Test detection refinement through merging and splitting."""
    logger.info("Testing detection refinement...")
    
    try:
        handler = OverlapHandler(
            iou_threshold=0.3,
            merge_iou_threshold=0.3,
            split_area_threshold=10000.0  # Large threshold to avoid splitting in this test
        )
        
        # Test merging fragmented detections
        fragmented_detections = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [120, 120, 170, 170], 'confidence': 0.7, 'class_id': 0},
            {'bbox': [300, 300, 350, 350], 'confidence': 0.9, 'class_id': 0},
        ]
        
        refined_detections = handler.refine_detections(fragmented_detections)
        assert len(refined_detections) <= len(fragmented_detections), "Refined detections should be <= original"
        assert all(isinstance(d, RefinedDetection) for d in refined_detections), "Should return RefinedDetection objects"
        
        # Test with single detection (should not be modified)
        single_detection = [{'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0}]
        refined_single = handler.refine_detections(single_detection)
        assert len(refined_single) == 1, "Single detection should remain single"
        assert refined_single[0].is_refined == False, "Single detection should not be marked as refined"
        
        # Test with low confidence detections (should be filtered out)
        low_confidence_detections = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.2, 'class_id': 0},  # Below threshold
            {'bbox': [200, 200, 250, 250], 'confidence': 0.9, 'class_id': 0},  # Above threshold
        ]
        refined_low_conf = handler.refine_detections(low_confidence_detections)
        assert len(refined_low_conf) == 1, "Low confidence detection should be filtered out"
        
        logger.info("✓ Detection refinement test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Detection refinement test failed: {e}")
        return False


def test_false_positive_removal():
    """Test removal of false positive detections."""
    logger.info("Testing false positive removal...")
    
    try:
        handler = OverlapHandler()
        
        # Create detections with false positives (high overlap, low confidence)
        detections_with_fps = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.9, 'class_id': 0},  # High confidence
            {'bbox': [105, 105, 155, 155], 'confidence': 0.2, 'class_id': 0},  # Low confidence, high overlap
            {'bbox': [200, 200, 250, 250], 'confidence': 0.8, 'class_id': 0},  # Separate detection
        ]
        
        # Convert to RefinedDetection objects for testing
        refined_detections = [
            RefinedDetection(
                bbox=d['bbox'],
                confidence=d['confidence'],
                class_id=d['class_id'],
                is_refined=False,
                source_detections=[i]
            )
            for i, d in enumerate(detections_with_fps)
        ]
        
        valid_detections = handler._remove_false_positives(refined_detections)
        assert len(valid_detections) < len(refined_detections), "Should remove some false positives"
        assert all(d.confidence >= 0.5 for d in valid_detections), "Valid detections should have reasonable confidence"
        
        logger.info("✓ False positive removal test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ False positive removal test failed: {e}")
        return False


def test_missing_shrimp_estimation():
    """Test estimation of missing shrimp in overlap regions."""
    logger.info("Testing missing shrimp estimation...")
    
    try:
        handler = OverlapHandler(
            iou_threshold=0.3,
            density_threshold=5.0,
            min_overlap_score=0.2
        )
        
        # Create detections with high overlap (likely missing shrimp)
        overlapping_detections = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [120, 120, 170, 170], 'confidence': 0.7, 'class_id': 0},
            {'bbox': [140, 140, 190, 190], 'confidence': 0.9, 'class_id': 0},
        ]
        
        frame_shape = (480, 640)
        missing_count = handler.estimate_missing_shrimp(overlapping_detections, frame_shape)
        assert isinstance(missing_count, int), "Missing count should be integer"
        assert missing_count >= 0, "Missing count should be non-negative"
        
        # Test with non-overlapping detections (should estimate 0 missing)
        non_overlapping_detections = [
            {'bbox': [0, 0, 50, 50], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [100, 100, 150, 150], 'confidence': 0.7, 'class_id': 0},
        ]
        missing_count_no_overlap = handler.estimate_missing_shrimp(non_overlapping_detections, frame_shape)
        assert missing_count_no_overlap == 0, "Should estimate 0 missing shrimp for non-overlapping detections"
        
        logger.info("✓ Missing shrimp estimation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Missing shrimp estimation test failed: {e}")
        return False


def test_statistics_tracking():
    """Test statistics tracking functionality."""
    logger.info("Testing statistics tracking...")
    
    try:
        handler = OverlapHandler()
        
        # Get initial statistics
        initial_stats = handler.get_overlap_statistics()
        expected_keys = ['overlap_regions_detected', 'detections_merged', 'detections_split', 
                        'false_positives_removed', 'missing_shrimp_estimated']
        for key in expected_keys:
            assert key in initial_stats, f"Statistics should contain key: {key}"
            assert initial_stats[key] == 0, f"Initial value for {key} should be 0"
        
        # Process some detections to update statistics
        detections = [
            {'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0},
            {'bbox': [120, 120, 170, 170], 'confidence': 0.7, 'class_id': 0},
        ]
        
        overlap_regions = handler.detect_high_overlap_regions(detections)
        refined_detections = handler.refine_detections(detections)
        missing_count = handler.estimate_missing_shrimp(detections, (480, 640))
        
        # Get updated statistics
        updated_stats = handler.get_overlap_statistics()
        assert updated_stats['overlap_regions_detected'] >= 0, "Overlap regions detected should be non-negative"
        assert updated_stats['detections_merged'] >= 0, "Detections merged should be non-negative"
        assert updated_stats['missing_shrimp_estimated'] >= 0, "Missing shrimp estimated should be non-negative"
        
        # Statistics should be a copy, not the original dict
        assert updated_stats is not handler.stats, "get_overlap_statistics should return a copy"
        
        logger.info("✓ Statistics tracking test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Statistics tracking test failed: {e}")
        return False


def test_edge_cases():
    """Test edge cases and error handling."""
    logger.info("Testing edge cases...")
    
    try:
        handler = OverlapHandler()
        
        # Test with empty detections list
        empty_detections = []
        overlap_regions = handler.detect_high_overlap_regions(empty_detections)
        assert len(overlap_regions) == 0, "Empty detections should return empty overlap regions"
        
        refined_detections = handler.refine_detections(empty_detections)
        assert len(refined_detections) == 0, "Empty detections should return empty refined detections"
        
        missing_count = handler.estimate_missing_shrimp(empty_detections, (480, 640))
        assert missing_count == 0, "Empty detections should estimate 0 missing shrimp"
        
        # Test with single detection
        single_detection = [{'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0}]
        overlap_regions = handler.detect_high_overlap_regions(single_detection)
        assert len(overlap_regions) == 0, "Single detection should not create overlap regions"
        
        refined_detections = handler.refine_detections(single_detection)
        assert len(refined_detections) == 1, "Single detection should remain single"
        
        # Test with invalid bounding boxes
        invalid_detections = [
            {'bbox': [150, 150, 100, 100], 'confidence': 0.8, 'class_id': 0},  # Invalid bbox (x2 < x1, y2 < y1)
        ]
        overlap_regions = handler.detect_high_overlap_regions(invalid_detections)
        # Should handle gracefully without crashing
        
        logger.info("✓ Edge cases test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Edge cases test failed: {e}")
        return False


def run_all_tests():
    """Run all overlap handler validation tests."""
    logger.info("Starting overlap handler validation tests...")
    
    tests = [
        ("OverlapHandler Creation", test_overlap_handler_creation),
        ("IoU Calculation", test_iou_calculation),
        ("Overlap Region Detection", test_overlap_region_detection),
        ("Detection Refinement", test_detection_refinement),
        ("False Positive Removal", test_false_positive_removal),
        ("Missing Shrimp Estimation", test_missing_shrimp_estimation),
        ("Statistics Tracking", test_statistics_tracking),
        ("Edge Cases", test_edge_cases),
    ]
    
    results = []
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running test: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            success = test_func()
            
            if success:
                logger.info(f"✓ {test_name} - PASSED")
                passed += 1
            else:
                logger.error(f"✗ {test_name} - FAILED")
            results.append((test_name, success))
        except Exception as e:
            logger.error(f"✗ {test_name} - ERROR: {e}")
            results.append((test_name, False))
    
    # Print summary
    logger.info(f"\n{'='*50}")
    logger.info("OVERLAP HANDLER VALIDATION SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Total tests: {total}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {total - passed}")
    logger.info(f"Success rate: {(passed/total)*100:.1f}%")
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"  {test_name}: {status}")
    
    if passed == total:
        logger.info("\n🎉 All overlap handler validation tests passed!")
        logger.info("\nOverlap handler is ready for use!")
        logger.info("Usage examples:")
        logger.info("  - from counting.overlap_handler import create_overlap_handler")
        logger.info("  - handler = create_overlap_handler()")
        logger.info("  - overlap_regions = handler.detect_high_overlap_regions(detections)")
        logger.info("  - refined = handler.refine_detections(detections)")
        logger.info("  - missing = handler.estimate_missing_shrimp(detections, frame_shape)")
        return True
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Please check the implementation.")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)