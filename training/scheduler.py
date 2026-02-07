# training/scheduler.py
import torch
import math
from typing import Dict


class WarmupScheduler:
    """Learning rate warmup scheduler."""
    
    def __init__(
        self,
        optimizer,
        warmup_epochs: int,
        total_steps_per_epoch: int,
    ):
        """
        Initialize warmup scheduler.
        
        Args:
            optimizer: Optimizer
            warmup_epochs: Number of warmup epochs
            total_steps_per_epoch: Steps per epoch
        """
        self.optimizer = optimizer
        self.warmup_steps = warmup_epochs * total_steps_per_epoch
        self.current_step = 0
        
        # Store base learning rates
        self.base_lrs = {}
        for param_group in optimizer.param_groups:
            self.base_lrs[param_group['name']] = param_group['lr']
    
    def step(self):
        """Step the scheduler."""
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            warmup_factor = self.current_step / self.warmup_steps
            
            for param_group in self.optimizer.param_groups:
                base_lr = self.base_lrs[param_group['name']]
                param_group['lr'] = base_lr * warmup_factor
    
    def is_warmup_done(self) -> bool:
        """Check if warmup is complete."""
        return self.current_step >= self.warmup_steps


class CosineAnnealingScheduler:
    """Cosine annealing scheduler."""
    
    def __init__(
        self,
        optimizer,
        T_max: int,
        min_lr: float = 1e-6,
        last_epoch: int = -1,
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer
            T_max: Maximum number of epochs
            min_lr: Minimum learning rate
            last_epoch: Last epoch number
        """
        self.optimizer = optimizer
        self.T_max = T_max
        self.min_lr = min_lr
        self.last_epoch = last_epoch
        
        # Store base learning rates
        self.base_lrs = {}
        for param_group in optimizer.param_groups:
            self.base_lrs[param_group['name']] = param_group['lr']
    
    def step(self, epoch: int = None):
        """Step the scheduler."""
        if epoch is None:
            epoch = self.last_epoch + 1
        
        self.last_epoch = epoch
        
        for param_group in self.optimizer.param_groups:
            base_lr = self.base_lrs[param_group['name']]
            
            # Cosine annealing formula
            lr = self.min_lr + (base_lr - self.min_lr) * (
                1 + math.cos(math.pi * epoch / self.T_max)
            ) / 2
            
            param_group['lr'] = lr
    
    def get_lr(self) -> Dict[str, float]:
        """Get current learning rates."""
        lrs = {}
        for param_group in self.optimizer.param_groups:
            lrs[param_group['name']] = param_group['lr']
        return lrs


class ReduceLROnPlateauScheduler:
    """Reduce learning rate on plateau."""
    
    def __init__(
        self,
        optimizer,
        mode: str = 'max',
        factor: float = 0.5,
        patience: int = 3,
        min_lr: float = 1e-6,
        verbose: bool = True,
    ):
        """
        Initialize scheduler.
        
        Args:
            optimizer: Optimizer
            mode: 'max' or 'min' (for metric monitoring)
            factor: Factor to reduce LR by
            patience: Number of epochs to wait
            min_lr: Minimum learning rate
            verbose: Whether to print LR changes
        """
        self.optimizer = optimizer
        self.mode = mode
        self.factor = factor
        self.patience = patience
        self.min_lr = min_lr
        self.verbose = verbose
        
        self.best_metric = float('-inf') if mode == 'max' else float('inf')
        self.num_bad_epochs = 0
        
        # Store base learning rates
        self.base_lrs = {}
        for param_group in optimizer.param_groups:
            self.base_lrs[param_group['name']] = param_group['lr']
    
    def step(self, metric: float):
        """
        Step the scheduler based on metric.
        
        Args:
            metric: Metric to monitor
        """
        # Check if metric improved
        if self.mode == 'max':
            is_better = metric > self.best_metric
        else:
            is_better = metric < self.best_metric
        
        if is_better:
            self.best_metric = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1
        
        # Reduce LR if patience exceeded
        if self.num_bad_epochs >= self.patience:
            self._reduce_lr()
            self.num_bad_epochs = 0
    
    def _reduce_lr(self):
        """Reduce learning rate."""
        for param_group in self.optimizer.param_groups:
            old_lr = param_group['lr']
            new_lr = max(old_lr * self.factor, self.min_lr)
            param_group['lr'] = new_lr
            
            if self.verbose and new_lr < old_lr:
                print(f"  Reducing LR for {param_group['name']}: {old_lr:.2e} -> {new_lr:.2e}")


def build_scheduler(optimizer, config, steps_per_epoch: int):
    """
    Build learning rate scheduler.
    
    Args:
        optimizer: Optimizer
        config: Training configuration
        steps_per_epoch: Steps per epoch
        
    Returns:
        Dictionary containing schedulers
    """
    schedulers = {}
    
    # Warmup scheduler
    if config.training.use_warmup:
        schedulers['warmup'] = WarmupScheduler(
            optimizer,
            warmup_epochs=config.training.warmup_epochs,
            total_steps_per_epoch=steps_per_epoch,
        )
    
    # Main scheduler
    if config.training.scheduler == 'cosine':
        schedulers['main'] = CosineAnnealingScheduler(
            optimizer,
            T_max=config.training.cosine_t_max,
            min_lr=config.training.min_lr,
        )
    elif config.training.scheduler == 'reduce_on_plateau':
        schedulers['main'] = ReduceLROnPlateauScheduler(
            optimizer,
            mode=config.training.early_stopping_mode,
            factor=0.5,
            patience=config.training.early_stopping_patience // 2,
            min_lr=config.training.min_lr,
        )
    
    return schedulers