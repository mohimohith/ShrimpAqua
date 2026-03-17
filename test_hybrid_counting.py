#!/usr/bin/env python3
"""
Test script for the hybrid shrimp counting system.

This script validates the hybrid counting functionality and demonstrates its usage.
"""

import asyncio
import logging
import tempfile
import numpy as np
import cv2
from pathlib import Path

from core.logging import setup_logging
from model.density_estimation import DensityCountingModel, CSRNet
from model.hybrid_counting import HybridCountingEngine, HybridCountingResult

# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


def test_density_model_creation():
    """Test creating and initializing the density model."""
    logger.info("Testing DensityCountingModel creation...")
    
    try:
        # Create model without loading weights (for testing)
        model = DensityCountingModel(device='cpu')
        assert model.device.type == 'cpu', f"Expected CPU device, got {model.device}"
        assert not model.is_loaded, "Model should not be loaded initially"
        
        logger.info("✓ DensityCountingModel creation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ DensityCountingModel creation test failed: {e}")
        return False


def test_csrnet_architecture():
    """Test CSRNet architecture creation."""
    logger.info("Testing CSRNet architecture...")
    
    try:
        # Create CSRNet model
        model = CSRNet(load_weights=False)
        assert model is not None, "CSRNet model should be created"
        assert hasattr(model, 'frontend'), "Model should have frontend"
        assert hasattr(model, 'backend'), "Model should have backend"
        assert hasattr(model, 'output_layer'), "Model should have output layer"
        
        # Test forward pass with dummy input
        dummy_input = torch.randn(1, 3, 224, 224)
        output = model(dummy_input)
        assert output.shape[0] == 1, "Output should have batch dimension"
        assert output.shape[1] == 1, "Output should have single channel"
        assert output.shape[2] == 56, f"Output height should be 56, got {output.shape[2]}"
        assert output.shape[3] == 56, f"Output width should be 56, got {output.shape[3]}"
        
        logger.info("✓ CSRNet architecture test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ CSRNet architecture test failed: {e}")
        return False


def test_density_preprocessing():
    """Test image preprocessing for density estimation."""
    logger.info("Testing density model preprocessing...")
    
    try:
        model = DensityCountingModel(device='cpu')
        model.load_model()  # Load without weights for testing
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test preprocessing
        processed = model.preprocess_image(test_image)
        assert processed.shape == (1, 3, 480, 640), f"Expected shape (1, 3, 480, 640), got {processed.shape}"
        assert processed.device.type == 'cpu', f"Expected CPU device, got {processed.device}"
        
        logger.info("✓ Density preprocessing test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Density preprocessing test failed: {e}")
        return False


def test_density_prediction():
    """Test density map prediction."""
    logger.info("Testing density map prediction...")
    
    try:
        model = DensityCountingModel(device='cpu')
        model.load_model()  # Load without weights for testing
        
        # Create test image
        test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test prediction
        density_map = model.predict_density_map(test_image)
        assert density_map.shape == (120, 160), f"Expected shape (120, 160), got {density_map.shape}"
        assert isinstance(density_map, np.ndarray), "Output should be numpy array"
        
        # Test count estimation
        count = model.estimate_count_from_density(density_map)
        assert isinstance(count, float), "Count should be float"
        assert count >= 0, "Count should be non-negative"
        
        logger.info("✓ Density prediction test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Density prediction test failed: {e}")
        return False


def test_hybrid_engine_creation():
    """Test creating the hybrid counting engine."""
    logger.info("Testing HybridCountingEngine creation...")
    
    try:
        # Create engine without loading models (for testing)
        engine = HybridCountingEngine(
            detection_model_path="test_model.pt",
            density_model_path="test_density.pt",
            device='cpu',
            density_threshold=20.0,
            overlap_threshold=0.3
        )
        
        assert engine.device == 'cpu', f"Expected CPU device, got {engine.device}"
        assert engine.density_threshold == 20.0, "Density threshold should be 20.0"
        assert engine.overlap_threshold == 0.3, "Overlap threshold should be 0.3"
        assert engine.detection_model is None, "Detection model should not be loaded initially"
        assert engine.density_model is None, "Density model should not be loaded initially"
        
        logger.info("✓ HybridCountingEngine creation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ HybridCountingEngine creation test failed: {e}")
        return False


def test_frame_analysis():
    """Test frame density analysis."""
    logger.info("Testing frame density analysis...")
    
    try:
        engine = HybridCountingEngine(device='cpu')
        
        # Create test frame
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test analysis (should work even without loaded models)
        analysis = engine.analyze_frame_density(test_frame)
        
        assert isinstance(analysis, dict), "Analysis should return dictionary"
        assert 'estimated_density' in analysis, "Analysis should contain estimated_density"
        assert 'overlap_score' in analysis, "Analysis should contain overlap_score"
        assert 'detection_count' in analysis, "Analysis should contain detection_count"
        assert 'high_density' in analysis, "Analysis should contain high_density"
        assert 'high_overlap' in analysis, "Analysis should contain high_overlap"
        
        # Since models aren't loaded, density should be 0
        assert analysis['estimated_density'] == 0.0, "Estimated density should be 0 without loaded models"
        
        logger.info("✓ Frame analysis test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Frame analysis test failed: {e}")
        return False


def test_model_decision_logic():
    """Test the model decision logic."""
    logger.info("Testing model decision logic...")
    
    try:
        engine = HybridCountingEngine(
            device='cpu',
            density_threshold=10.0,  # Low threshold for testing
            overlap_threshold=0.5
        )
        
        # Create test frame
        test_frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test decision (should default to detection without loaded models)
        method = engine.decide_model(test_frame)
        assert method in ['detection', 'density'], f"Method should be 'detection' or 'density', got {method}"
        
        logger.info("✓ Model decision logic test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Model decision logic test failed: {e}")
        return False


def test_hybrid_counting_result():
    """Test HybridCountingResult data structure."""
    logger.info("Testing HybridCountingResult...")
    
    try:
        # Create result with all fields
        result = HybridCountingResult(
            method_used='detection',
            count=25.5,
            confidence=0.95,
            processing_time=0.123,
            detection_count=25.0,
            density_count=26.0,
            frame_analysis={'test': 'data'},
            error=None
        )
        
        assert result.method_used == 'detection', "Method should be detection"
        assert result.count == 25.5, "Count should be 25.5"
        assert result.confidence == 0.95, "Confidence should be 0.95"
        assert result.processing_time == 0.123, "Processing time should be 0.123"
        assert result.detection_count == 25.0, "Detection count should be 25.0"
        assert result.density_count == 26.0, "Density count should be 26.0"
        assert result.frame_analysis == {'test': 'data'}, "Frame analysis should match"
        assert result.error is None, "Error should be None"
        
        # Test with minimal fields
        minimal_result = HybridCountingResult(method_used='density', count=15.0)
        assert minimal_result.method_used == 'density', "Method should be density"
        assert minimal_result.count == 15.0, "Count should be 15.0"
        assert minimal_result.confidence == 1.0, "Default confidence should be 1.0"
        assert minimal_result.processing_time == 0.0, "Default processing time should be 0.0"
        
        logger.info("✓ HybridCountingResult test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ HybridCountingResult test failed: {e}")
        return False


def test_iou_calculation():
    """Test IoU calculation for overlap detection."""
    logger.info("Testing IoU calculation...")
    
    try:
        engine = HybridCountingEngine()
        
        # Test non-overlapping boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [20, 20, 30, 30]
        iou = engine._calculate_iou(bbox1, bbox2)
        assert iou == 0.0, f"Non-overlapping boxes should have IoU 0, got {iou}"
        
        # Test identical boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [0, 0, 10, 10]
        iou = engine._calculate_iou(bbox1, bbox2)
        assert iou == 1.0, f"Identical boxes should have IoU 1, got {iou}"
        
        # Test partially overlapping boxes
        bbox1 = [0, 0, 10, 10]
        bbox2 = [5, 5, 15, 15]
        iou = engine._calculate_iou(bbox1, bbox2)
        expected_iou = 25.0 / 175.0  # intersection=25, union=175
        assert abs(iou - expected_iou) < 1e-6, f"Expected IoU {expected_iou}, got {iou}"
        
        logger.info("✓ IoU calculation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ IoU calculation test failed: {e}")
        return False


def test_overlap_score_calculation():
    """Test overlap score calculation."""
    logger.info("Testing overlap score calculation...")
    
    try:
        engine = HybridCountingEngine()
        
        # Test with no detections
        detections = []
        overlap_score = engine._calculate_overlap_score(detections)
        assert overlap_score == 0.0, "No detections should have overlap score 0"
        
        # Test with single detection
        detections = [{'bbox': [0, 0, 10, 10]}]
        overlap_score = engine._calculate_overlap_score(detections)
        assert overlap_score == 0.0, "Single detection should have overlap score 0"
        
        # Test with two non-overlapping detections
        detections = [
            {'bbox': [0, 0, 10, 10]},
            {'bbox': [20, 20, 30, 30]}
        ]
        overlap_score = engine._calculate_overlap_score(detections)
        assert overlap_score == 0.0, "Non-overlapping detections should have overlap score 0"
        
        # Test with two overlapping detections
        detections = [
            {'bbox': [0, 0, 10, 10]},
            {'bbox': [5, 5, 15, 15]}
        ]
        overlap_score = engine._calculate_overlap_score(detections)
        expected_iou = 25.0 / 175.0
        assert abs(overlap_score - expected_iou) < 1e-6, f"Expected overlap score {expected_iou}, got {overlap_score}"
        
        logger.info("✓ Overlap score calculation test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Overlap score calculation test failed: {e}")
        return False


def test_engine_statistics():
    """Test engine statistics tracking."""
    logger.info("Testing engine statistics...")
    
    try:
        engine = HybridCountingEngine()
        
        # Test initial stats
        stats = engine.get_engine_stats()
        assert stats['total_frames'] == 0, "Initial total frames should be 0"
        assert stats['detection_used'] == 0, "Initial detection count should be 0"
        assert stats['density_used'] == 0, "Initial density count should be 0"
        assert stats['fallback_used'] == 0, "Initial fallback count should be 0"
        assert stats['detection_percentage'] == 0.0, "Initial detection percentage should be 0"
        assert stats['density_percentage'] == 0.0, "Initial density percentage should be 0"
        
        # Simulate some usage
        engine.stats['total_frames'] = 100
        engine.stats['detection_used'] = 60
        engine.stats['density_used'] = 40
        
        stats = engine.get_engine_stats()
        assert stats['detection_percentage'] == 60.0, "Detection percentage should be 60%"
        assert stats['density_percentage'] == 40.0, "Density percentage should be 40%"
        
        logger.info("✓ Engine statistics test passed")
        return True
        
    except Exception as e:
        logger.error(f"✗ Engine statistics test failed: {e}")
        return False


async def run_all_tests():
    """Run all hybrid counting validation tests."""
    logger.info("Starting hybrid counting validation tests...")
    
    # Import torch here to avoid issues if not installed
    try:
        import torch
    except ImportError:
        logger.error("PyTorch not installed, skipping torch-dependent tests")
        return False
    
    tests = [
        ("Density Model Creation", test_density_model_creation),
        ("CSRNet Architecture", test_csrnet_architecture),
        ("Density Preprocessing", test_density_preprocessing),
        ("Density Prediction", test_density_prediction),
        ("Hybrid Engine Creation", test_hybrid_engine_creation),
        ("Frame Analysis", test_frame_analysis),
        ("Model Decision Logic", test_model_decision_logic),
        ("HybridCountingResult", test_hybrid_counting_result),
        ("IoU Calculation", test_iou_calculation),
        ("Overlap Score Calculation", test_overlap_score_calculation),
        ("Engine Statistics", test_engine_statistics),
    ]
    
    results = []
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        logger.info(f"\n{'='*50}")
        logger.info(f"Running test: {test_name}")
        logger.info(f"{'='*50}")
        
        try:
            if asyncio.iscoroutinefunction(test_func):
                success = await test_func()
            else:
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
    logger.info("HYBRID COUNTING VALIDATION SUMMARY")
    logger.info(f"{'='*50}")
    logger.info(f"Total tests: {total}")
    logger.info(f"Passed: {passed}")
    logger.info(f"Failed: {total - passed}")
    logger.info(f"Success rate: {(passed/total)*100:.1f}%")
    
    for test_name, success in results:
        status = "PASS" if success else "FAIL"
        logger.info(f"  {test_name}: {status}")
    
    if passed == total:
        logger.info("\n🎉 All hybrid counting validation tests passed!")
        logger.info("\nHybrid counting system is ready for use!")
        logger.info("Usage examples:")
        logger.info("  - from model.hybrid_counting import create_hybrid_engine")
        logger.info("  - engine = create_hybrid_engine()")
        logger.info("  - result = engine.run_hybrid_counting(frame)")
        logger.info("  - print(f'Method: {result.method_used}, Count: {result.count}')")
        return True
    else:
        logger.warning(f"\n⚠️  {total - passed} test(s) failed. Please check the implementation.")
        return False


if __name__ == "__main__":
    success = asyncio.run(run_all_tests())
    exit(0 if success else 1)