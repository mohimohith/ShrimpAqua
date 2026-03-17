#!/usr/bin/env python3
"""
NVIDIA Jetson Inference Engine for Shrimp Counting System.

This module provides optimized inference capabilities specifically designed for
NVIDIA Jetson edge devices, including TensorRT engine loading, real-time video
processing, and low-memory inference for shrimp counting applications.
"""

import logging
import time
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, List, Union
import threading
import queue

try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    TENSORRT_AVAILABLE = True
except ImportError:
    TENSORRT_AVAILABLE = False
    logging.warning("TensorRT/PyCUDA not available. Install tensorrt and pycuda packages.")

from core.logging import get_logger
from preprocessing.frame_extractor import FrameExtractor
from preprocessing.image_preprocessor import ImagePreprocessor
from counting.overlap_handler import OverlapHandler

logger = get_logger(__name__)


class JetsonInferenceEngine:
    """
    Optimized inference engine for NVIDIA Jetson devices.
    
    Features:
    - TensorRT engine loading and execution
    - Real-time video processing pipeline
    - Memory-optimized inference for edge devices
    - Frame-level and video-level shrimp counting
    - Performance monitoring and statistics
    """
    
    def __init__(self, engine_path: str, input_shape: Tuple[int, int, int, int] = (1, 3, 640, 640),
                 confidence_threshold: float = 0.5, iou_threshold: float = 0.5,
                 enable_overlap_handling: bool = True):
        """
        Initialize the Jetson inference engine.
        
        Args:
            engine_path: Path to TensorRT engine file
            input_shape: Input tensor shape (batch, channels, height, width)
            confidence_threshold: Confidence threshold for detections
            iou_threshold: IoU threshold for NMS
            enable_overlap_handling: Enable overlap detection and handling
        """
        self.engine_path = Path(engine_path)
        self.input_shape = input_shape
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.enable_overlap_handling = enable_overlap_handling
        
        # TensorRT components
        self.runtime = None
        self.engine = None
        self.context = None
        self.stream = None
        
        # Memory buffers
        self.d_input = None
        self.d_output = None
        self.h_input = None
        self.h_output = None
        
        # Preprocessing components
        self.frame_extractor = FrameExtractor()
        self.image_preprocessor = ImagePreprocessor()
        self.overlap_handler = OverlapHandler() if enable_overlap_handling else None
        
        # Performance tracking
        self.inference_stats = {
            'total_frames': 0,
            'total_inference_time': 0.0,
            'avg_inference_time': 0.0,
            'frames_per_second': 0.0,
            'memory_usage': 0
        }
        
        # Threading support
        self.processing_queue = queue.Queue(maxsize=10)
        self.result_queue = queue.Queue(maxsize=10)
        self.stop_event = threading.Event()
        self.processing_thread = None
        
        if TENSORRT_AVAILABLE:
            self._load_tensorrt_engine()
        else:
            logger.error("TensorRT not available. Cannot initialize inference engine.")
    
    def _load_tensorrt_engine(self):
        """Load and initialize TensorRT engine."""
        logger.info(f"Loading TensorRT engine: {self.engine_path}")
        
        try:
            # Load engine
            with open(self.engine_path, 'rb') as f:
                self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
                self.engine = self.runtime.deserialize_cuda_engine(f.read())
            
            # Create execution context
            self.context = self.engine.create_execution_context()
            
            # Allocate memory buffers
            self._allocate_buffers()
            
            logger.info("TensorRT engine loaded successfully")
            logger.info(f"Input shape: {self.input_shape}")
            logger.info(f"Output shape: {self._get_output_shape()}")
            
        except Exception as e:
            logger.error(f"Failed to load TensorRT engine: {e}")
            raise
    
    def _allocate_buffers(self):
        """Allocate CUDA memory buffers for inference."""
        try:
            # Calculate buffer sizes
            input_size = np.prod(self.input_shape) * 4  # float32
            output_shape = self._get_output_shape()
            output_size = np.prod(output_shape) * 4  # float32
            
            # Allocate device memory
            self.d_input = cuda.mem_alloc(input_size)
            self.d_output = cuda.mem_alloc(output_size)
            
            # Allocate host memory
            self.h_input = cuda.pagelocked_empty(self.input_shape, dtype=np.float32)
            self.h_output = cuda.pagelocked_empty(output_shape, dtype=np.float32)
            
            # Create CUDA stream
            self.stream = cuda.Stream()
            
            logger.info(f"Memory buffers allocated: {input_size/1024/1024:.1f}MB input, {output_size/1024/1024:.1f}MB output")
            
        except Exception as e:
            logger.error(f"Failed to allocate memory buffers: {e}")
            raise
    
    def _get_output_shape(self) -> Tuple[int, ...]:
        """Get output shape from TensorRT engine."""
        # For YOLOv8 models, typical output shape is (batch_size, 84, 8400)
        # This may need adjustment based on your specific model
        return (self.input_shape[0], 84, 8400)
    
    def preprocess_frame(self, frame: np.ndarray) -> np.ndarray:
        """Preprocess frame for inference."""
        try:
            # Resize frame to model input size
            resized_frame = cv2.resize(frame, (self.input_shape[3], self.input_shape[2]))
            
            # Convert BGR to RGB
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            
            # Normalize and convert to float32
            normalized_frame = rgb_frame.astype(np.float32) / 255.0
            
            # Convert to CHW format (channels, height, width)
            chw_frame = np.transpose(normalized_frame, (2, 0, 1))
            
            return chw_frame
            
        except Exception as e:
            logger.error(f"Frame preprocessing failed: {e}")
            return np.zeros(self.input_shape[1:], dtype=np.float32)
    
    def postprocess_output(self, output: np.ndarray) -> List[Dict]:
        """Postprocess TensorRT output to detections."""
        try:
            # YOLOv8 output format: [batch, 84, 8400]
            # 84 = 4 (bbox) + 1 (confidence) + 80 (class probabilities)
            # For shrimp detection, we typically have 1 class
            
            batch_size, num_classes_with_bbox, num_detections = output.shape
            
            detections = []
            
            # Process each detection
            for i in range(num_detections):
                # Extract bbox and confidence
                bbox = output[0, :4, i]  # x, y, w, h
                confidence = output[0, 4, i]
                class_prob = output[0, 5:, i]  # class probabilities
                
                # Apply confidence threshold
                if confidence < self.confidence_threshold:
                    continue
                
                # Get class with highest probability
                class_id = np.argmax(class_prob)
                class_confidence = class_prob[class_id]
                
                # Combine confidences
                final_confidence = confidence * class_confidence
                
                if final_confidence < self.confidence_threshold:
                    continue
                
                # Convert bbox format (YOLO format to XYXY)
                x_center, y_center, width, height = bbox
                x1 = x_center - width / 2
                y1 = y_center - height / 2
                x2 = x_center + width / 2
                y2 = y_center + height / 2
                
                # Scale to input dimensions
                x1 *= self.input_shape[3]
                y1 *= self.input_shape[2]
                x2 *= self.input_shape[3]
                y2 *= self.input_shape[2]
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': final_confidence,
                    'class_id': int(class_id)
                })
            
            # Apply NMS if overlap handling is disabled
            if not self.enable_overlap_handling and len(detections) > 1:
                detections = self._apply_nms(detections)
            
            return detections
            
        except Exception as e:
            logger.error(f"Output postprocessing failed: {e}")
            return []
    
    def _apply_nms(self, detections: List[Dict]) -> List[Dict]:
        """Apply Non-Maximum Suppression to detections."""
        if len(detections) == 0:
            return []
        
        # Sort by confidence descending
        detections.sort(key=lambda x: x['confidence'], reverse=True)
        
        keep = []
        while detections:
            # Take highest confidence detection
            current = detections.pop(0)
            keep.append(current)
            
            # Remove overlapping detections
            remaining = []
            for detection in detections:
                iou = self._calculate_iou(current['bbox'], detection['bbox'])
                if iou < self.iou_threshold:
                    remaining.append(detection)
            detections = remaining
        
        return keep
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate IoU between two bounding boxes."""
        x1 = max(bbox1[0], bbox2[0])
        y1 = max(bbox1[1], bbox2[1])
        x2 = min(bbox1[2], bbox2[2])
        y2 = min(bbox1[3], bbox2[3])
        
        if x2 <= x1 or y2 <= y1:
            return 0.0
        
        intersection = (x2 - x1) * (y2 - y1)
        area1 = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
        area2 = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def infer_single_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """Perform inference on a single frame."""
        if not TENSORRT_AVAILABLE:
            return {'count': 0, 'detections': [], 'processing_time': 0.0}
        
        start_time = time.time()
        
        try:
            # Preprocess frame
            preprocessed_frame = self.preprocess_frame(frame)
            self.h_input[0] = preprocessed_frame
            
            # Transfer input to device
            cuda.memcpy_htod_async(self.d_input, self.h_input, self.stream)
            
            # Execute inference
            self.context.execute_async_v2(
                bindings=[int(self.d_input), int(self.d_output)],
                stream_handle=self.stream.handle
            )
            
            # Transfer output to host
            cuda.memcpy_dtoh_async(self.h_output, self.d_output, self.stream)
            
            # Synchronize stream
            self.stream.synchronize()
            
            # Postprocess output
            detections = self.postprocess_output(self.h_output)
            
            # Apply overlap handling if enabled
            if self.enable_overlap_handling and self.overlap_handler:
                overlap_regions = self.overlap_handler.detect_high_overlap_regions(detections)
                refined_detections = self.overlap_handler.refine_detections(detections)
                missing_count = self.overlap_handler.estimate_missing_shrimp(detections, frame.shape[:2])
                
                final_count = len(refined_detections) + missing_count
                final_detections = refined_detections
            else:
                final_count = len(detections)
                final_detections = detections
                missing_count = 0
            
            # Update statistics
            inference_time = time.time() - start_time
            self._update_stats(inference_time, 1)
            
            return {
                'count': final_count,
                'detections': final_detections,
                'missing_count': missing_count,
                'processing_time': inference_time,
                'overlap_regions': len(overlap_regions) if self.enable_overlap_handling else 0
            }
            
        except Exception as e:
            logger.error(f"Inference failed: {e}")
            return {'count': 0, 'detections': [], 'processing_time': 0.0, 'error': str(e)}
    
    def infer_video(self, video_path: str, max_duration: float = 2.0) -> Dict[str, Any]:
        """Perform inference on a video file."""
        if not TENSORRT_AVAILABLE:
            return {'count': 0, 'total_frames': 0, 'avg_processing_time': 0.0}
        
        try:
            # Extract frames from video
            frames = self.frame_extractor.extract_frames(
                video_path, 
                max_duration=max_duration,
                target_fps=30  # Process at 30 FPS for real-time performance
            )
            
            results = []
            total_count = 0
            
            logger.info(f"Processing {len(frames)} frames from video...")
            
            for i, frame in enumerate(frames):
                # Perform inference on frame
                result = self.infer_single_frame(frame)
                results.append(result)
                total_count += result['count']
                
                # Log progress every 10 frames
                if (i + 1) % 10 == 0:
                    logger.info(f"Processed {i + 1}/{len(frames)} frames")
            
            # Calculate average count and statistics
            avg_count = total_count / len(frames) if frames else 0
            stats = self.get_inference_stats()
            
            return {
                'count': avg_count,
                'total_frames': len(frames),
                'frame_results': results,
                'statistics': stats,
                'processing_time': stats['total_inference_time']
            }
            
        except Exception as e:
            logger.error(f"Video inference failed: {e}")
            return {'count': 0, 'total_frames': 0, 'error': str(e)}
    
    def start_realtime_inference(self, camera_id: int = 0, callback: callable = None):
        """Start real-time inference from camera feed."""
        if not TENSORRT_AVAILABLE:
            logger.error("TensorRT not available for real-time inference")
            return
        
        self.stop_event.clear()
        self.processing_thread = threading.Thread(
            target=self._realtime_processing_loop,
            args=(camera_id, callback)
        )
        self.processing_thread.start()
        logger.info("Real-time inference started")
    
    def stop_realtime_inference(self):
        """Stop real-time inference."""
        self.stop_event.set()
        if self.processing_thread and self.processing_thread.is_alive():
            self.processing_thread.join()
        logger.info("Real-time inference stopped")
    
    def _realtime_processing_loop(self, camera_id: int, callback: callable):
        """Real-time processing loop for camera feed."""
        cap = cv2.VideoCapture(camera_id)
        if not cap.isOpened():
            logger.error(f"Failed to open camera {camera_id}")
            return
        
        frame_count = 0
        start_time = time.time()
        
        try:
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    continue
                
                frame_count += 1
                
                # Process frame
                result = self.infer_single_frame(frame)
                
                # Call callback if provided
                if callback:
                    callback(frame, result)
                
                # Limit processing rate to maintain real-time performance
                processing_time = time.time() - start_time
                if processing_time < 1.0/30:  # ~30 FPS
                    time.sleep(1.0/30 - processing_time)
                
                start_time = time.time()
                
        finally:
            cap.release()
    
    def _update_stats(self, inference_time: float, frame_count: int = 1):
        """Update inference statistics."""
        self.inference_stats['total_frames'] += frame_count
        self.inference_stats['total_inference_time'] += inference_time
        self.inference_stats['avg_inference_time'] = (
            self.inference_stats['total_inference_time'] / self.inference_stats['total_frames']
        )
        self.inference_stats['frames_per_second'] = (
            self.inference_stats['total_frames'] / max(self.inference_stats['total_inference_time'], 1e-6)
        )
    
    def get_inference_stats(self) -> Dict[str, Any]:
        """Get inference performance statistics."""
        return self.inference_stats.copy()
    
    def cleanup(self):
        """Clean up resources."""
        if self.processing_thread and self.processing_thread.is_alive():
            self.stop_realtime_inference()
        
        if self.stream:
            self.stream.synchronize()
        
        # Free CUDA memory
        if self.d_input:
            self.d_input.free()
        if self.d_output:
            self.d_output.free()
        
        logger.info("Jetson inference engine cleaned up")


def run_edge_inference(video_path: str, engine_path: str, max_duration: float = 2.0) -> Dict[str, Any]:
    """
    Convenience function to run edge inference on a video file.
    
    Args:
        video_path: Path to input video file
        engine_path: Path to TensorRT engine file
        max_duration: Maximum duration to process (seconds)
        
    Returns:
        Inference results with shrimp count and statistics
    """
    logger.info(f"Starting edge inference on {video_path} with engine {engine_path}")
    
    # Initialize inference engine
    engine = JetsonInferenceEngine(engine_path)
    
    try:
        # Perform inference
        results = engine.infer_video(video_path, max_duration=max_duration)
        
        # Print results
        print(f"Shrimp count: {results['count']:.1f}")
        print(f"Total frames processed: {results['total_frames']}")
        print(f"Average processing time: {results['statistics']['avg_inference_time']:.3f}s")
        print(f"Frames per second: {results['statistics']['frames_per_second']:.1f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Edge inference failed: {e}")
        return {'count': 0, 'error': str(e)}
    finally:
        engine.cleanup()


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python jetson_inference.py <video_path> <engine_path> [max_duration]")
        sys.exit(1)
    
    video_path = sys.argv[1]
    engine_path = sys.argv[2]
    max_duration = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
    
    results = run_edge_inference(video_path, engine_path, max_duration)
    print(f"Final results: {results}")