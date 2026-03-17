#!/usr/bin/env python3
"""
Overlap Detection and Handling for Shrimp Counting.

This module implements advanced overlap detection and post-processing techniques
to improve shrimp detection accuracy in high-density scenarios where shrimp overlap heavily.
"""

import logging
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass, asdict
from collections import defaultdict
import math

from core.logging import get_logger
from core.config import config

logger = get_logger(__name__)


@dataclass
class OverlapRegion:
    """Represents a region with high shrimp overlap."""
    bbox: List[float]  # [x1, y1, x2, y2]
    overlap_score: float  # 0.0 to 1.0
    detection_count: int
    avg_confidence: float
    area: float
    shrimp_density: float  # detections per unit area


@dataclass
class RefinedDetection:
    """Represents a refined detection after overlap handling."""
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    class_id: int
    is_refined: bool
    source_detections: List[int]  # indices of original detections
    is_split: bool = False
    is_merged: bool = False


class OverlapHandler:
    """
    Advanced overlap detection and handling for shrimp counting.
    
    Features:
    - High overlap region detection using IoU and density analysis
    - Detection refinement through merging and splitting
    - Feature clustering to identify missed shrimp regions
    - False positive removal based on overlap patterns
    """
    
    def __init__(self, 
                 iou_threshold: float = 0.5,
                 density_threshold: float = 10.0,
                 min_overlap_score: float = 0.3,
                 min_confidence: float = 0.3,
                 merge_iou_threshold: float = 0.3,
                 split_area_threshold: float = 5000.0):
        """
        Initialize the overlap handler.
        
        Args:
            iou_threshold: IoU threshold for considering detections as overlapping
            density_threshold: Minimum detections per 1000 pixels to consider high density
            min_overlap_score: Minimum overlap score to trigger refinement
            min_confidence: Minimum confidence for detections to be considered
            merge_iou_threshold: IoU threshold for merging detections
            split_area_threshold: Minimum area to consider splitting large boxes
        """
        self.iou_threshold = iou_threshold
        self.density_threshold = density_threshold
        self.min_overlap_score = min_overlap_score
        self.min_confidence = min_confidence
        self.merge_iou_threshold = merge_iou_threshold
        self.split_area_threshold = split_area_threshold
        
        # Statistics tracking
        self.stats = {
            'overlap_regions_detected': 0,
            'detections_merged': 0,
            'detections_split': 0,
            'false_positives_removed': 0,
            'missing_shrimp_estimated': 0
        }
        
        logger.info(
            f"Initializing OverlapHandler with thresholds: "
            f"IoU={iou_threshold}, density={density_threshold}, "
            f"min_overlap={min_overlap_score}, min_conf={min_confidence}"
        )
    
    def detect_high_overlap_regions(self, detections: List[Dict]) -> List[OverlapRegion]:
        """
        Detect regions with high shrimp overlap.
        
        Args:
            detections: List of detection dictionaries with bbox and confidence
            
        Returns:
            List of OverlapRegion objects
        """
        if len(detections) < 2:
            return []
        
        overlap_regions = []
        processed_detections = set()
        
        try:
            # Calculate pairwise IoU for all detections
            iou_matrix = self._calculate_iou_matrix(detections)
            
            # Find clusters of overlapping detections
            clusters = self._find_overlap_clusters(iou_matrix, detections)
            
            # Analyze each cluster to identify overlap regions
            for cluster in clusters:
                if len(cluster) < 2:  # Skip single detections
                    continue
                
                region = self._analyze_overlap_region(cluster, detections)
                if region.overlap_score >= self.min_overlap_score:
                    overlap_regions.append(region)
                    self.stats['overlap_regions_detected'] += 1
            
            logger.info(f"Detected {len(overlap_regions)} high overlap regions")
            return overlap_regions
            
        except Exception as e:
            logger.error(f"Error in overlap region detection: {e}")
            return []
    
    def refine_detections(self, detections: List[Dict]) -> List[RefinedDetection]:
        """
        Refine detections by merging fragmented detections and splitting large boxes.
        
        Args:
            detections: List of detection dictionaries
            
        Returns:
            List of refined detections
        """
        if not detections:
            return []
        
        try:
            # Filter detections by confidence
            valid_detections = [
                d for d in detections 
                if d.get('confidence', 0) >= self.min_confidence
            ]
            
            if len(valid_detections) < 2:
                return [self._convert_to_refined(d, [i]) for i, d in enumerate(valid_detections)]
            
            # Merge fragmented detections
            merged_detections = self._merge_fragmented_detections(valid_detections)
            
            # Split large bounding boxes
            refined_detections = self._split_large_bounding_boxes(merged_detections)
            
            # Remove false positives based on overlap patterns
            final_detections = self._remove_false_positives(refined_detections)
            
            logger.info(
                f"Refined detections: {len(valid_detections)} → {len(final_detections)} "
                f"(merged: {self.stats['detections_merged']}, "
                f"split: {self.stats['detections_split']}, "
                f"removed: {self.stats['false_positives_removed']})"
            )
            
            return final_detections
            
        except Exception as e:
            logger.error(f"Error in detection refinement: {e}")
            return [self._convert_to_refined(d, [i]) for i, d in enumerate(detections)]
    
    def estimate_missing_shrimp(self, detections: List[Dict], frame_shape: Tuple[int, int]) -> int:
        """
        Estimate missing shrimp in high overlap regions using feature clustering.
        
        Args:
            detections: List of detection dictionaries
            frame_shape: Shape of the input frame (height, width)
            
        Returns:
            Estimated number of missing shrimp
        """
        try:
            # Detect overlap regions
            overlap_regions = self.detect_high_overlap_regions(detections)
            
            if not overlap_regions:
                return 0
            
            total_missing = 0
            
            for region in overlap_regions:
                # Extract features from overlap region
                region_features = self._extract_region_features(region, detections, frame_shape)
                
                # Estimate missing shrimp using clustering
                missing_count = self._estimate_missing_with_clustering(region_features, region)
                total_missing += missing_count
            
            self.stats['missing_shrimp_estimated'] = total_missing
            logger.info(f"Estimated {total_missing} missing shrimp in overlap regions")
            
            return total_missing
            
        except Exception as e:
            logger.error(f"Error in missing shrimp estimation: {e}")
            return 0
    
    def get_overlap_statistics(self) -> Dict[str, Any]:
        """Get statistics about overlap handling operations."""
        return self.stats.copy()
    
    def _calculate_iou_matrix(self, detections: List[Dict]) -> np.ndarray:
        """Calculate IoU matrix for all pairs of detections."""
        n = len(detections)
        iou_matrix = np.zeros((n, n))
        
        for i in range(n):
            for j in range(i + 1, n):
                bbox1 = detections[i]['bbox']
                bbox2 = detections[j]['bbox']
                iou = self._calculate_iou(bbox1, bbox2)
                iou_matrix[i, j] = iou
                iou_matrix[j, i] = iou
        
        return iou_matrix
    
    def _calculate_iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        """Calculate Intersection over Union between two bounding boxes."""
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
    
    def _find_overlap_clusters(self, iou_matrix: np.ndarray, detections: List[Dict]) -> List[List[int]]:
        """Find clusters of overlapping detections using connected components."""
        n = len(detections)
        visited = [False] * n
        clusters = []
        
        for i in range(n):
            if not visited[i]:
                cluster = self._dfs_cluster(i, iou_matrix, visited, self.iou_threshold)
                if cluster:
                    clusters.append(cluster)
        
        return clusters
    
    def _dfs_cluster(self, start: int, iou_matrix: np.ndarray, visited: List[bool], threshold: float) -> List[int]:
        """Depth-first search to find connected components."""
        cluster = []
        stack = [start]
        
        while stack:
            node = stack.pop()
            if not visited[node]:
                visited[node] = True
                cluster.append(node)
                
                # Add all connected nodes
                for i in range(len(visited)):
                    if not visited[i] and iou_matrix[node, i] >= threshold:
                        stack.append(i)
        
        return cluster
    
    def _analyze_overlap_region(self, cluster: List[int], detections: List[Dict]) -> OverlapRegion:
        """Analyze a cluster of overlapping detections to create an overlap region."""
        cluster_detections = [detections[i] for i in cluster]
        
        # Calculate bounding box that encompasses all detections in cluster
        x_coords = []
        y_coords = []
        total_confidence = 0.0
        
        for det in cluster_detections:
            bbox = det['bbox']
            x_coords.extend([bbox[0], bbox[2]])
            y_coords.extend([bbox[1], bbox[3]])
            total_confidence += det.get('confidence', 0.0)
        
        bbox = [min(x_coords), min(y_coords), max(x_coords), max(y_coords)]
        area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        avg_confidence = total_confidence / len(cluster_detections)
        shrimp_density = len(cluster_detections) / (area / 1000.0)  # detections per 1000 pixels
        
        # Calculate overlap score based on average IoU in cluster
        overlap_score = self._calculate_cluster_overlap_score(cluster, detections)
        
        return OverlapRegion(
            bbox=bbox,
            overlap_score=overlap_score,
            detection_count=len(cluster_detections),
            avg_confidence=avg_confidence,
            area=area,
            shrimp_density=shrimp_density
        )
    
    def _calculate_cluster_overlap_score(self, cluster: List[int], detections: List[Dict]) -> float:
        """Calculate overlap score for a cluster of detections."""
        if len(cluster) < 2:
            return 0.0
        
        total_iou = 0.0
        pairs = 0
        
        for i in range(len(cluster)):
            for j in range(i + 1, len(cluster)):
                bbox1 = detections[cluster[i]]['bbox']
                bbox2 = detections[cluster[j]]['bbox']
                iou = self._calculate_iou(bbox1, bbox2)
                total_iou += iou
                pairs += 1
        
        return total_iou / pairs if pairs > 0 else 0.0
    
    def _convert_to_refined(self, detection: Dict, source_indices: List[int]) -> RefinedDetection:
        """Convert a detection dictionary to a RefinedDetection object."""
        return RefinedDetection(
            bbox=detection['bbox'],
            confidence=detection.get('confidence', 0.0),
            class_id=detection.get('class_id', 0),
            is_refined=False,
            source_detections=source_indices
        )
    
    def _merge_fragmented_detections(self, detections: List[Dict]) -> List[Dict]:
        """Merge fragmented detections that likely belong to the same shrimp."""
        if len(detections) < 2:
            return detections
        
        merged = []
        used = set()
        
        for i, det1 in enumerate(detections):
            if i in used:
                continue
            
            # Find detections that should be merged with det1
            merge_with = [i]
            for j, det2 in enumerate(detections[i + 1:], i + 1):
                if j in used:
                    continue
                
                iou = self._calculate_iou(det1['bbox'], det2['bbox'])
                if iou >= self.merge_iou_threshold:
                    merge_with.append(j)
            
            if len(merge_with) > 1:
                # Merge detections
                merged_det = self._merge_detections([detections[idx] for idx in merge_with])
                merged.append(merged_det)
                used.update(merge_with)
                self.stats['detections_merged'] += len(merge_with) - 1
            else:
                merged.append(det1)
                used.add(i)
        
        return merged
    
    def _merge_detections(self, detection_list: List[Dict]) -> Dict:
        """Merge a list of detections into a single detection."""
        if not detection_list:
            return {}
        
        # Calculate weighted average of bounding boxes based on confidence
        total_confidence = sum(det.get('confidence', 0.0) for det in detection_list)
        if total_confidence == 0:
            return detection_list[0]
        
        x1_avg = sum(det['bbox'][0] * det.get('confidence', 0.0) for det in detection_list) / total_confidence
        y1_avg = sum(det['bbox'][1] * det.get('confidence', 0.0) for det in detection_list) / total_confidence
        x2_avg = sum(det['bbox'][2] * det.get('confidence', 0.0) for det in detection_list) / total_confidence
        y2_avg = sum(det['bbox'][3] * det.get('confidence', 0.0) for det in detection_list) / total_confidence
        
        # Use maximum confidence from the group
        max_confidence = max(det.get('confidence', 0.0) for det in detection_list)
        
        return {
            'bbox': [x1_avg, y1_avg, x2_avg, y2_avg],
            'confidence': max_confidence,
            'class_id': detection_list[0].get('class_id', 0)
        }
    
    def _split_large_bounding_boxes(self, detections: List[Dict]) -> List[Dict]:
        """Split large bounding boxes that likely contain multiple shrimp."""
        refined = []
        
        for det in detections:
            bbox = det['bbox']
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            
            if area > self.split_area_threshold:
                # Split the bounding box
                split_dets = self._split_bounding_box(det)
                refined.extend(split_dets)
                self.stats['detections_split'] += len(split_dets) - 1
            else:
                refined.append(det)
        
        return refined
    
    def _split_bounding_box(self, detection: Dict) -> List[Dict]:
        """Split a large bounding box into smaller regions."""
        bbox = detection['bbox']
        confidence = detection.get('confidence', 0.0)
        class_id = detection.get('class_id', 0)
        
        # Split into 2x2 grid
        x1, y1, x2, y2 = bbox
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        
        split_boxes = [
            [x1, y1, mid_x, mid_y],
            [mid_x, y1, x2, mid_y],
            [x1, mid_y, mid_x, y2],
            [mid_x, mid_y, x2, y2]
        ]
        
        # Distribute confidence among split detections
        split_confidence = confidence * 0.8  # Reduce confidence for split detections
        
        return [
            {
                'bbox': box,
                'confidence': split_confidence / 4,
                'class_id': class_id
            }
            for box in split_boxes
        ]
    
    def _remove_false_positives(self, detections: List[RefinedDetection]) -> List[RefinedDetection]:
        """Remove false positive detections based on overlap patterns."""
        if len(detections) < 2:
            return detections
        
        # Calculate overlap patterns
        valid_detections = []
        for i, det1 in enumerate(detections):
            is_false_positive = False
            
            for j, det2 in enumerate(detections):
                if i == j:
                    continue
                
                iou = self._calculate_iou(det1.bbox, det2.bbox)
                if iou > 0.8 and det1.confidence < det2.confidence * 0.5:
                    # Likely false positive (high overlap, much lower confidence)
                    is_false_positive = True
                    break
            
            if not is_false_positive:
                valid_detections.append(det1)
            else:
                self.stats['false_positives_removed'] += 1
        
        return valid_detections
    
    def _extract_region_features(self, region: OverlapRegion, detections: List[Dict], frame_shape: Tuple[int, int]) -> Dict[str, Any]:
        """Extract features from an overlap region for clustering analysis."""
        # Extract image patch for the region
        x1, y1, x2, y2 = map(int, region.bbox)
        region_width = x2 - x1
        region_height = y2 - y1
        
        # Create feature map based on detection confidence and position
        feature_map = np.zeros((region_height, region_width))
        
        for det in detections:
            det_x1, det_y1, det_x2, det_y2 = map(int, det['bbox'])
            conf = det.get('confidence', 0.0)
            
            # Map detection to region coordinates
            rel_x1 = max(0, det_x1 - x1)
            rel_y1 = max(0, det_y1 - y1)
            rel_x2 = min(region_width, det_x2 - x1)
            rel_y2 = min(region_height, det_y2 - y1)
            
            if rel_x2 > rel_x1 and rel_y2 > rel_y1:
                feature_map[rel_y1:rel_y2, rel_x1:rel_x2] += conf
        
        return {
            'feature_map': feature_map,
            'region_bbox': region.bbox,
            'detection_count': region.detection_count,
            'avg_confidence': region.avg_confidence,
            'area': region.area
        }
    
    def _estimate_missing_with_clustering(self, region_features: Dict[str, Any], region: OverlapRegion) -> int:
        """Estimate missing shrimp using feature clustering in overlap regions."""
        feature_map = region_features['feature_map']
        current_count = region.detection_count
        area = region.area
        
        # Simple clustering based on feature map peaks
        # This is a simplified approach - in practice, you might use more sophisticated clustering
        threshold = region.avg_confidence * 0.5
        binary_map = feature_map > threshold
        
        # Find connected components in the binary map
        num_labels, labels = cv2.connectedComponents(binary_map.astype(np.uint8))
        
        # Estimate missing shrimp based on component analysis
        estimated_total = num_labels - 1  # Subtract 1 for background
        
        # Apply correction factor based on density and overlap score
        correction_factor = 1.0 + (region.overlap_score * 0.5)
        adjusted_estimate = int(estimated_total * correction_factor)
        
        missing_count = max(0, adjusted_estimate - current_count)
        
        return missing_count


def create_overlap_handler(iou_threshold: float = 0.5,
                          density_threshold: float = 10.0,
                          min_overlap_score: float = 0.3) -> OverlapHandler:
    """Create and configure an overlap handler."""
    return OverlapHandler(
        iou_threshold=iou_threshold,
        density_threshold=density_threshold,
        min_overlap_score=min_overlap_score
    )


if __name__ == "__main__":
    # Example usage
    handler = create_overlap_handler()
    
    # Example detections (in practice, these would come from YOLOv8)
    example_detections = [
        {'bbox': [100, 100, 150, 150], 'confidence': 0.8, 'class_id': 0},
        {'bbox': [120, 120, 170, 170], 'confidence': 0.7, 'class_id': 0},
        {'bbox': [300, 300, 350, 350], 'confidence': 0.9, 'class_id': 0},
    ]
    
    # Detect overlap regions
    overlap_regions = handler.detect_high_overlap_regions(example_detections)
    print(f"Detected {len(overlap_regions)} overlap regions")
    
    # Refine detections
    refined_detections = handler.refine_detections(example_detections)
    print(f"Refined {len(example_detections)} → {len(refined_detections)} detections")
    
    # Estimate missing shrimp
    missing_count = handler.estimate_missing_shrimp(example_detections, (480, 640))
    print(f"Estimated {missing_count} missing shrimp")
    
    # Get statistics
    stats = handler.get_overlap_statistics()
    print(f"Overlap handling statistics: {stats}")