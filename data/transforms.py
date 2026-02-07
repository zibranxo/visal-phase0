# data/transforms.py
import torch
import torchvision.transforms as T
from typing import Tuple


class ImageTransforms:
    """Image transformation pipeline for captioning."""
    
    def __init__(
        self,
        image_size: int = 380,
        normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
        use_augmentation: bool = False,
        horizontal_flip_prob: float = 0.5,
        color_jitter_brightness: float = 0.2,
        color_jitter_contrast: float = 0.2,
        color_jitter_saturation: float = 0.2,
    ):
        """
        Initialize image transforms.
        
        Args:
            image_size: Target image size
            normalize_mean: Mean for normalization
            normalize_std: Std for normalization
            use_augmentation: Whether to use data augmentation
            horizontal_flip_prob: Probability of horizontal flip
            color_jitter_brightness: Brightness jitter factor
            color_jitter_contrast: Contrast jitter factor
            color_jitter_saturation: Saturation jitter factor
        """
        self.image_size = image_size
        self.use_augmentation = use_augmentation
        
        # Build transform pipeline
        transform_list = []
        
        # Resize
        transform_list.append(T.Resize((image_size, image_size)))
        
        # Augmentation (only during training and when encoder is being fine-tuned)
        if use_augmentation:
            # Random horizontal flip (safe for captioning)
            transform_list.append(T.RandomHorizontalFlip(p=horizontal_flip_prob))
            
            # Color jitter (safe for captioning)
            transform_list.append(
                T.ColorJitter(
                    brightness=color_jitter_brightness,
                    contrast=color_jitter_contrast,
                    saturation=color_jitter_saturation,
                )
            )
        
        # Convert to tensor
        transform_list.append(T.ToTensor())
        
        # Normalize (ImageNet statistics)
        transform_list.append(T.Normalize(mean=normalize_mean, std=normalize_std))
        
        self.transform = T.Compose(transform_list)
    
    def __call__(self, image):
        """Apply transforms to image."""
        return self.transform(image)


def get_train_transforms(config) -> ImageTransforms:
    """Get training transforms from config."""
    return ImageTransforms(
        image_size=config.data.image_size,
        normalize_mean=config.data.normalize_mean,
        normalize_std=config.data.normalize_std,
        use_augmentation=config.data.use_augmentation,
        horizontal_flip_prob=config.data.horizontal_flip_prob,
        color_jitter_brightness=config.data.color_jitter_brightness,
        color_jitter_contrast=config.data.color_jitter_contrast,
        color_jitter_saturation=config.data.color_jitter_saturation,
    )


def get_val_transforms(config) -> ImageTransforms:
    """Get validation transforms from config (no augmentation)."""
    return ImageTransforms(
        image_size=config.data.image_size,
        normalize_mean=config.data.normalize_mean,
        normalize_std=config.data.normalize_std,
        use_augmentation=False,  # Never augment validation data
    )