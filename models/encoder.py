# models/encoder.py
import torch
import torch.nn as nn
from torchvision import models
from typing import List


class EfficientNetEncoder(nn.Module):
    """EfficientNet-B4 encoder for image captioning."""
    
    def __init__(
        self,
        pretrained: bool = True,
        frozen_blocks: List[int] = None,
        dropout: float = 0.3,
    ):
        """
        Initialize encoder.
        
        Args:
            pretrained: Whether to use pretrained weights
            frozen_blocks: List of block indices to freeze (0-6 for EfficientNet-B4)
            dropout: Dropout probability
        """
        super().__init__()
        
        # Load EfficientNet-B4
        if pretrained:
            weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1
            self.efficientnet = models.efficientnet_b4(weights=weights)
        else:
            self.efficientnet = models.efficientnet_b4(weights=None)
        
        # Get feature dimension (1792 for B4)
        self.feature_dim = self.efficientnet.classifier[1].in_features
        
        # Remove classifier
        self.efficientnet.classifier = nn.Identity()
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Freeze specified blocks
        if frozen_blocks is not None:
            self.freeze_blocks(frozen_blocks)
        
        # Adaptive pooling to get spatial features
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14))  # 14x14 spatial features
    
    def freeze_blocks(self, block_indices: List[int]):
        """
        Freeze specified blocks.
        
        Args:
            block_indices: List of block indices to freeze (0-6)
        """
        # EfficientNet structure: features[0] = stem, features[1-7] = blocks 0-6
        for idx in block_indices:
            if idx == -1:  # Stem
                for param in self.efficientnet.features[0].parameters():
                    param.requires_grad = False
            elif 0 <= idx <= 6:
                # Block index in features is idx + 1 (because features[0] is stem)
                for param in self.efficientnet.features[idx + 1].parameters():
                    param.requires_grad = False
        
        # Log frozen blocks
        frozen_params = sum(1 for p in self.parameters() if not p.requires_grad)
        total_params = sum(1 for p in self.parameters())
        print(f"Encoder: {frozen_params}/{total_params} parameters frozen")
    
    def unfreeze_blocks(self, block_indices: List[int]):
        """
        Unfreeze specified blocks.
        
        Args:
            block_indices: List of block indices to unfreeze (0-6)
        """
        for idx in block_indices:
            if idx == -1:  # Stem
                for param in self.efficientnet.features[0].parameters():
                    param.requires_grad = True
            elif 0 <= idx <= 6:
                for param in self.efficientnet.features[idx + 1].parameters():
                    param.requires_grad = True
        
        # Log unfrozen blocks
        trainable_params = sum(1 for p in self.parameters() if p.requires_grad)
        total_params = sum(1 for p in self.parameters())
        print(f"Encoder: {trainable_params}/{total_params} parameters trainable")
    
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            images: Tensor of shape (batch_size, 3, H, W)
            
        Returns:
            features: Tensor of shape (batch_size, feature_dim, 14, 14)
        """
        # Extract features
        features = self.efficientnet.features(images)
        
        # Adaptive pooling to get fixed spatial size
        features = self.adaptive_pool(features)
        
        # Apply dropout
        features = self.dropout(features)
        
        return features
    
    def get_feature_dim(self) -> int:
        """Return feature dimension."""
        return self.feature_dim