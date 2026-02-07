# utils/checkpoint.py
import torch
from pathlib import Path
from typing import Dict, Optional
import shutil


class CheckpointManager:
    """Manage model checkpoints."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        keep_last_n: int = 3,
    ):
        """
        Initialize checkpoint manager.
        
        Args:
            checkpoint_dir: Directory to save checkpoints
            keep_last_n: Number of recent checkpoints to keep
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.keep_last_n = keep_last_n
        
        self.checkpoints = []  # List of (epoch, metric, path)
    
    def save_checkpoint(
        self,
        model,
        optimizer,
        epoch: int,
        metrics: Dict[str, float],
        config,
        is_best: bool = False,
        scheduler_state: Optional[dict] = None,
    ) -> str:
        """
        Save checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            epoch: Current epoch
            metrics: Dictionary of metrics
            config: Configuration
            is_best: Whether this is the best checkpoint
            scheduler_state: Scheduler state (optional)
            
        Returns:
            Path to saved checkpoint
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'metrics': metrics,
            'config': config.to_dict(),
        }
        
        if scheduler_state is not None:
            checkpoint['scheduler_state_dict'] = scheduler_state
        
        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Track checkpoint
        metric_value = metrics.get('BLEU-4', 0.0)
        self.checkpoints.append((epoch, metric_value, checkpoint_path))
        
        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "best_checkpoint.pt"
            shutil.copy(checkpoint_path, best_path)
            print(f"  Saved best checkpoint to {best_path}")
        
        # Clean old checkpoints
        self._cleanup_checkpoints()
        
        return str(checkpoint_path)
    
    def _cleanup_checkpoints(self):
        """Remove old checkpoints, keeping only the last N."""
        if len(self.checkpoints) <= self.keep_last_n:
            return
        
        # Sort by epoch
        self.checkpoints.sort(key=lambda x: x[0])
        
        # Remove oldest checkpoints
        to_remove = self.checkpoints[:-self.keep_last_n]
        
        for epoch, metric, path in to_remove:
            if path.exists():
                path.unlink()
        
        # Update list
        self.checkpoints = self.checkpoints[-self.keep_last_n:]
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        model,
        optimizer=None,
        scheduler=None,
    ) -> Dict:
        """
        Load checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
            model: Model to load state into
            optimizer: Optimizer to load state into (optional)
            scheduler: Scheduler to load state into (optional)
            
        Returns:
            Checkpoint dictionary
        """
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Load model
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler
        if scheduler is not None and 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
        print(f"Metrics: {checkpoint['metrics']}")
        
        return checkpoint
    
    def get_best_checkpoint_path(self) -> Optional[Path]:
        """Get path to best checkpoint."""
        best_path = self.checkpoint_dir / "best_checkpoint.pt"
        if best_path.exists():
            return best_path
        return None