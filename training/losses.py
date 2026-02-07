# training/losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCrossEntropy(nn.Module):
    """Cross-entropy loss with label smoothing."""
    
    def __init__(self, smoothing: float = 0.1, ignore_index: int = 0):
        """
        Initialize loss.
        
        Args:
            smoothing: Label smoothing factor (0.0 to 1.0)
            ignore_index: Index to ignore (typically padding token)
        """
        super().__init__()
        self.smoothing = smoothing
        self.ignore_index = ignore_index
        self.confidence = 1.0 - smoothing
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            predictions: Predictions of shape (batch_size, seq_len, vocab_size)
            targets: Targets of shape (batch_size, seq_len)
            mask: Mask of shape (batch_size, seq_len) where 1 = compute loss, 0 = ignore
            
        Returns:
            loss: Scalar loss
        """
        batch_size, seq_len, vocab_size = predictions.shape
        
        # Reshape for cross-entropy
        predictions = predictions.reshape(-1, vocab_size)  # (batch_size * seq_len, vocab_size)
        targets = targets.reshape(-1)  # (batch_size * seq_len,)
        
        # Create mask if not provided
        if mask is None:
            mask = (targets != self.ignore_index).float()
        else:
            mask = mask.reshape(-1).float()
        
        # Log probabilities
        log_probs = F.log_softmax(predictions, dim=-1)
        
        # Get log probability of target
        nll_loss = -log_probs.gather(dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        
        # Smooth loss
        smooth_loss = -log_probs.mean(dim=-1)
        
        # Combine
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        
        # Apply mask
        loss = loss * mask
        
        # Average over non-masked tokens
        loss = loss.sum() / (mask.sum() + 1e-8)
        
        return loss


class CaptioningLoss(nn.Module):
    """Complete loss for image captioning."""
    
    def __init__(
        self,
        label_smoothing: float = 0.1,
        pad_idx: int = 0,
    ):
        """
        Initialize loss.
        
        Args:
            label_smoothing: Label smoothing factor
            pad_idx: Padding token index
        """
        super().__init__()
        self.pad_idx = pad_idx
        self.criterion = LabelSmoothingCrossEntropy(
            smoothing=label_smoothing,
            ignore_index=pad_idx,
        )
    
    def forward(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        caption_lengths: torch.Tensor = None,
    ) -> dict:
        """
        Compute loss.
        
        Args:
            predictions: Predictions of shape (batch_size, seq_len, vocab_size)
            targets: Targets of shape (batch_size, seq_len)
            caption_lengths: Actual caption lengths (optional)
            
        Returns:
            Dictionary containing:
                - loss: Total loss
                - accuracy: Token accuracy (excluding padding)
        """
        # Create mask from targets (ignore padding)
        mask = (targets != self.pad_idx).float()
        
        # Compute loss
        loss = self.criterion(predictions, targets, mask)
        
        # Compute accuracy
        pred_tokens = predictions.argmax(dim=-1)
        correct = (pred_tokens == targets).float() * mask
        accuracy = correct.sum() / (mask.sum() + 1e-8)
        
        return {
            'loss': loss,
            'accuracy': accuracy,
        }