"""
Image Preprocessor for Shrimp Larvae Detection.

This module provides optimized image preprocessing specifically designed for
shrimp PL (post-larvae) detection. The preprocessing enhances visibility of
small, semi-transparent shrimp by applying contrast enhancement and proper
normalization while maintaining performance requirements.
"""

import cv2
import numpy as np
import torch
from typing import List, Tuple, Union, Optional
import time
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """
    Optimized image preprocessor for shrimp larvae detection.
    
    Enhances visibility of small, semi-transparent shrimp PL through:
    - Aspect ratio preservation during resizing
    - CLAHE contrast enhancement
    - Efficient normalization and tensor conversion
    - Batch processing support
    """
    
    def __init__(
        self,
        target_image_size: Union[int, Tuple[int, int]] = 1280,
        enable_clahe: bool = True,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: Tuple[int, int] = (8, 8),
        device: str = 'cpu'
    ):
        """
        Initialize the ImagePreprocessor.
        
        Args:
            target_image_size: Target size for resizing. If int, creates square.
                              If tuple, uses (height, width).
            enable_clahe: Whether to apply CLAHE contrast enhancement.
            clahe_clip_limit: CLAHE clip limit for contrast enhancement.
            clahe_tile_grid_size: CLAHE tile grid size for local enhancement.
            device: Target device for tensor conversion ('cpu' or 'cuda').
        """
        # Handle target size
        if isinstance(target_image_size, int):
            self.target_height = target_image_size
            self.target_width = target_image_size
        else:
            self.target_height, self.target_width = target_image_size
        
        self.enable_clahe = enable_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size
        self.device = device
        
        # Initialize CLAHE if enabled
        if self.enable_clahe:
            self.clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_grid_size
            )
        
        logger.info(
            f"ImagePreprocessor initialized: "
            f"target_size=({self.target_height}, {self.target_width}), "
            f"clahe={self.enable_clahe}, device={self.device}"
        )
    
    def preprocess_single(
        self, 
        image: np.ndarray,
        return_original_size: bool = False
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tuple[int, int]]]:
        """
        Preprocess a single image for shrimp larvae detection.
        
        Args:
            image: Input image as numpy array (H, W, C) in BGR format.
            return_original_size: If True, also return original image size.
            
        Returns:
            Preprocessed image as PyTorch tensor (C, H, W) normalized to [0, 1].
            If return_original_size is True, returns (tensor, (orig_h, orig_w)).
            
        Raises:
            ValueError: If image format is invalid.
        """
        start_time = time.time()
        
        # Validate input
        if image is None or image.size == 0:
            raise ValueError("Input image cannot be None or empty")
        
        if len(image.shape) != 3 or image.shape[2] != 3:
            raise ValueError(f"Expected 3-channel image, got shape {image.shape}")
        
        original_size = image.shape[:2]
        
        try:
            # Convert BGR to RGB
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Apply CLAHE if enabled
            if self.enable_clahe:
                image_rgb = self._apply_clahe(image_rgb)
            
            # Resize with aspect ratio preservation
            resized_image = self._resize_with_aspect_ratio(image_rgb)
            
            # Normalize to [0, 1] range
            normalized_image = resized_image.astype(np.float32) / 255.0
            
            # Convert to tensor (C, H, W format)
            tensor = torch.from_numpy(normalized_image).permute(2, 0, 1).to(self.device)
            
            processing_time = time.time() - start_time
            
            if processing_time > 0.01:  # 10ms threshold
                logger.warning(
                    f"Single image preprocessing took {processing_time*1000:.1f}ms "
                    f"(exceeds 10ms target)"
                )
            else:
                logger.debug(f"Single image preprocessing: {processing_time*1000:.1f}ms")
            
            if return_original_size:
                return tensor, original_size
            else:
                return tensor
                
        except Exception as e:
            logger.error(f"Error preprocessing single image: {e}")
            raise ValueError(f"Failed to preprocess image: {e}")
    
    def preprocess_batch(
        self, 
        images: List[np.ndarray]
    ) -> torch.Tensor:
        """
        Preprocess a batch of images efficiently.
        
        Args:
            images: List of input images as numpy arrays.
            
        Returns:
            Batch tensor of shape (N, C, H, W) normalized to [0, 1].
            
        Raises:
            ValueError: If batch is empty or contains invalid images.
        """
        if not images:
            raise ValueError("Batch cannot be empty")
        
        start_time = time.time()
        
        try:
            # Preprocess each image
            processed_tensors = []
            for i, image in enumerate(images):
                try:
                    tensor = self.preprocess_single(image)
                    processed_tensors.append(tensor)
                except Exception as e:
                    logger.warning(f"Failed to preprocess image {i}: {e}")
                    continue
            
            if not processed_tensors:
                raise ValueError("No valid images in batch after preprocessing")
            
            # Stack into batch tensor
            batch_tensor = torch.stack(processed_tensors, dim=0)
            
            processing_time = time.time() - start_time
            avg_time_per_image = processing_time / len(processed_tensors)
            
            logger.info(
                f"Batch preprocessing: {len(processed_tensors)} images in "
                f"{processing_time*1000:.1f}ms "
                f"(avg: {avg_time_per_image*1000:.1f}ms per image)"
            )
            
            return batch_tensor
            
        except Exception as e:
            logger.error(f"Error preprocessing batch: {e}")
            raise ValueError(f"Failed to preprocess batch: {e}")
    
    def _apply_clahe(self, image: np.ndarray) -> np.ndarray:
        """
        Apply CLAHE contrast enhancement to RGB image.
        
        Args:
            image: RGB image as numpy array.
            
        Returns:
            CLAHE-enhanced image.
        """
        # Convert to LAB color space for better contrast enhancement
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Apply CLAHE to L channel
        l_enhanced = self.clahe.apply(l)
        
        # Merge channels back
        enhanced_lab = cv2.merge((l_enhanced, a, b))
        
        # Convert back to RGB
        enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
        
        return enhanced_rgb
    
    def _resize_with_aspect_ratio(
        self, 
        image: np.ndarray
    ) -> np.ndarray:
        """
        Resize image while preserving aspect ratio, padding if necessary.
        
        Args:
            image: Input image as numpy array.
            
        Returns:
            Resized image with target dimensions.
        """
        h, w = image.shape[:2]
        
        # Calculate scaling factor to fit within target size
        scale = min(self.target_height / h, self.target_width / w)
        
        # Calculate new dimensions
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        # Resize image
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create canvas and center the resized image
        canvas = np.zeros((self.target_height, self.target_width, 3), dtype=np.uint8)
        
        # Calculate padding
        top = (self.target_height - new_h) // 2
        left = (self.target_width - new_w) // 2
        
        # Place resized image on canvas
        canvas[top:top+new_h, left:left+new_w] = resized
        
        return canvas
    
    def set_device(self, device: str) -> None:
        """
        Change the target device for tensor conversion.
        
        Args:
            device: Target device ('cpu' or 'cuda').
        """
        self.device = device
        logger.info(f"Changed device to: {self.device}")
    
    def toggle_clahe(self, enable: bool) -> None:
        """
        Enable or disable CLAHE enhancement.
        
        Args:
            enable: Whether to enable CLAHE.
        """
        self.enable_clahe = enable
        logger.info(f"CLAHE {'enabled' if enable else 'disabled'}")
    
    def get_config(self) -> dict:
        """
        Get current configuration.
        
        Returns:
            Dictionary containing current configuration.
        """
        return {
            'target_image_size': (self.target_height, self.target_width),
            'enable_clahe': self.enable_clahe,
            'clahe_clip_limit': self.clahe_clip_limit,
            'clahe_tile_grid_size': self.clahe_tile_grid_size,
            'device': self.device
        }


def preprocess_shrimp_image(
    image: np.ndarray,
    target_size: Union[int, Tuple[int, int]] = 1280,
    enable_clahe: bool = True,
    device: str = 'cpu'
) -> torch.Tensor:
    """
    Convenience function for single image preprocessing.
    
    Args:
        image: Input image as numpy array.
        target_size: Target size for resizing.
        enable_clahe: Whether to apply CLAHE.
        device: Target device for tensor.
        
    Returns:
        Preprocessed image tensor.
    """
    preprocessor = ImagePreprocessor(
        target_image_size=target_size,
        enable_clahe=enable_clahe,
        device=device
    )
    return preprocessor.preprocess_single(image)


def preprocess_shrimp_batch(
    images: List[np.ndarray],
    target_size: Union[int, Tuple[int, int]] = 1280,
    enable_clahe: bool = True,
    device: str = 'cpu'
) -> torch.Tensor:
    """
    Convenience function for batch image preprocessing.
    
    Args:
        images: List of input images.
        target_size: Target size for resizing.
        enable_clahe: Whether to apply CLAHE.
        device: Target device for tensor.
        
    Returns:
        Batch tensor.
    """
    preprocessor = ImagePreprocessor(
        target_image_size=target_size,
        enable_clahe=enable_clahe,
        device=device
    )
    return preprocessor.preprocess_batch(images)


class ShrimpImageProcessor:
    """
    High-level image processor optimized for shrimp larvae detection workflows.
    
    Provides additional utilities for common shrimp counting pipeline operations.
    """
    
    def __init__(self, config: Optional[dict] = None):
        """
        Initialize with configuration.
        
        Args:
            config: Configuration dictionary with preprocessing parameters.
        """
        if config is None:
            config = {}
        
        self.preprocessor = ImagePreprocessor(
            target_image_size=config.get('target_image_size', 1280),
            enable_clahe=config.get('enable_clahe', True),
            clahe_clip_limit=config.get('clahe_clip_limit', 2.0),
            clahe_tile_grid_size=tuple(config.get('clahe_tile_grid_size', (8, 8))),
            device=config.get('device', 'cpu')
        )
        
        logger.info("ShrimpImageProcessor initialized")
    
    def process_video_frames(
        self, 
        frames: List[np.ndarray]
    ) -> Tuple[torch.Tensor, List[Tuple[int, int]]]:
        """
        Process video frames for shrimp detection.
        
        Args:
            frames: List of video frames.
            
        Returns:
            Tuple of (batch_tensor, original_sizes).
        """
        processed_frames = []
        original_sizes = []
        
        for frame in frames:
            tensor, size = self.preprocessor.preprocess_single(
                frame, return_original_size=True
            )
            processed_frames.append(tensor)
            original_sizes.append(size)
        
        batch_tensor = torch.stack(processed_frames, dim=0)
        return batch_tensor, original_sizes
    
    def process_and_save(
        self, 
        images: List[np.ndarray], 
        output_dir: Union[str, Path]
    ) -> List[Path]:
        """
        Process images and save as tensors for later use.
        
        Args:
            images: List of input images.
            output_dir: Directory to save processed tensors.
            
        Returns:
            List of saved tensor file paths.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)
        
        batch_tensor = self.preprocessor.preprocess_batch(images)
        
        saved_files = []
        for i, tensor in enumerate(batch_tensor):
            file_path = output_dir / f"processed_image_{i:04d}.pt"
            torch.save(tensor.cpu(), file_path)
            saved_files.append(file_path)
        
        logger.info(f"Saved {len(saved_files)} processed images to {output_dir}")
        return saved_files