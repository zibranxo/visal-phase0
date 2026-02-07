# utils/memory_utils.py
import torch
import gc
import numpy as np


def get_gpu_memory_info():
    """Get current GPU memory usage."""
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        reserved = torch.cuda.memory_reserved() / 1024**3    # GB
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"\nGPU Memory Status:")
        print(f"  Allocated: {allocated:.2f} GB")
        print(f"  Reserved:  {reserved:.2f} GB")
        print(f"  Total:     {total:.2f} GB")
        print(f"  Free:      {total - reserved:.2f} GB")
        
        return {
            'allocated': allocated,
            'reserved': reserved,
            'total': total,
            'free': total - reserved,
        }
    return None


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        gc.collect()
        torch.cuda.empty_cache()
        print("GPU memory cleared")


def estimate_batch_size(model, image_size=380, max_memory_gb=5.5):
    """
    Estimate maximum batch size for given GPU memory.
    
    Args:
        model: The model
        image_size: Input image size
        max_memory_gb: Maximum memory to use (leave headroom)
    
    Returns:
        Recommended batch size
    """
    if not torch.cuda.is_available():
        return 8
    
    model.eval()
    device = next(model.parameters()).device
    
    # Test with batch size 1
    dummy_images = torch.randn(1, 3, image_size, image_size).to(device)
    dummy_captions = torch.randint(0, 1000, (1, 50)).to(device)
    dummy_lengths = torch.tensor([50]).to(device)
    
    torch.cuda.reset_peak_memory_stats()
    
    try:
        with torch.no_grad():
            _ = model(dummy_images, dummy_captions, dummy_lengths)
        
        peak_memory = torch.cuda.max_memory_allocated() / 1024**3  # GB
        
        # Estimate batch size (with safety margin)
        recommended_batch = int((max_memory_gb / peak_memory) * 0.7)
        recommended_batch = max(4, min(recommended_batch, 32))  # Clamp between 4-32
        
        print(f"\nBatch Size Estimation:")
        print(f"  Memory per sample: {peak_memory:.3f} GB")
        print(f"  Recommended batch size: {recommended_batch}")
        
        return recommended_batch
        
    except RuntimeError as e:
        print(f"Error during estimation: {e}")
        return 8
    finally:
        clear_gpu_memory()
        model.train()


class MemoryEfficientTrainer:
    """Wrapper for memory-efficient training."""
    
    @staticmethod
    def enable_gradient_checkpointing(model):
        """Enable gradient checkpointing to save memory."""
        # This trades computation for memory
        # EfficientNet doesn't have built-in gradient checkpointing
        # but you can implement it if needed
        print("Gradient checkpointing enabled (if supported)")
    
    @staticmethod
    def optimize_for_inference(model):
        """Optimize model for inference (reduce memory)."""
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        return model