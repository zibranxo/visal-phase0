# training/trainer.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
from tqdm import tqdm
import numpy as np
from pathlib import Path
from typing import Dict, Optional
import time

from training.losses import CaptioningLoss
from training.optimizer import build_optimizer, get_lr
from training.scheduler import build_scheduler
from evaluation.evaluator import Evaluator
from utils.checkpoint import CheckpointManager
from utils.logging_utils import MetricTracker


class CaptioningTrainer:
    """Trainer for image captioning model."""
    
    def __init__(
        self,
        model,
        train_loader: DataLoader,
        val_loader: DataLoader,
        vocabulary,
        config,
        logger,
    ):
        """
        Initialize trainer.
        
        Args:
            model: Captioning model
            train_loader: Training data loader
            val_loader: Validation data loader
            vocabulary: Vocabulary object
            config: Configuration
            logger: Logger
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.vocabulary = vocabulary
        self.config = config
        self.logger = logger
        self.device = config.device
        
        # Move model to device
        self.model = self.model.to(self.device)
        
        # Build optimizer
        self.optimizer = build_optimizer(
            self.model,
            self.config,
            stage=self.config.training.stage,
        )
        
        # Build schedulers
        self.schedulers = build_scheduler(
            self.optimizer,
            self.config,
            steps_per_epoch=len(self.train_loader),
        )
        
        # Loss function
        self.criterion = CaptioningLoss(
            label_smoothing=self.config.training.label_smoothing,
            pad_idx=self.vocabulary.pad_idx,
        )
        
        # Evaluator
        self.evaluator = Evaluator(
            model=self.model,
            vocabulary=self.vocabulary,
            device=self.device,
        )
        
        # Checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir=self.config.checkpoint_dir,
            keep_last_n=self.config.training.keep_last_n_checkpoints,
        )
        
        # Metric tracker
        self.metric_tracker = MetricTracker()
        
        # Mixed precision
        self.use_amp = self.config.mixed_precision and self.device == 'cuda'
        self.scaler = GradScaler('cuda') if self.use_amp else None
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('-inf') if self.config.training.early_stopping_mode == 'max' else float('inf')
        self.patience_counter = 0
        
        # Teacher forcing
        self.teacher_forcing_ratio = self.config.training.teacher_forcing_ratio_start
        
        self.logger.info(f"Trainer initialized for stage {self.config.training.stage}")
        self.logger.info(f"Device: {self.device}")
        self.logger.info(f"Mixed precision: {self.use_amp}")
        self.logger.info(f"Gradient accumulation steps: {self.config.training.gradient_accumulation_steps}")
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of epoch metrics
        """
        self.model.train()
        epoch_metrics = MetricTracker()
        
        # Progress bar
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {self.current_epoch + 1}/{self.config.training.num_epochs}",
            leave=True,
        )
        
        grad_norm = 0.0  # Initialize here to avoid UnboundLocalError
        
        for batch_idx, batch in enumerate(pbar):
            # Get data
            images = batch['images'].to(self.device)
            captions = batch['captions'].to(self.device)
            caption_lengths = batch['caption_lengths'].to(self.device)
            
            # Apply teacher forcing
            if np.random.random() > self.teacher_forcing_ratio:
                # Use scheduled sampling
                captions_input = self._apply_scheduled_sampling(captions, caption_lengths)
            else:
                # Use ground truth (teacher forcing)
                captions_input = captions
            
            # Forward pass with mixed precision
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                predictions, alphas = self.model(images, captions_input, caption_lengths)
                
                # Compute loss
                # Target is the next token (shift captions by 1)
                targets = captions[:, 1:]  # Remove <START> token
                predictions = predictions[:, :-1, :]  # Remove last prediction
                
                loss_dict = self.criterion(predictions, targets, caption_lengths - 1)
                loss = loss_dict['loss']
                
                # Normalize loss for gradient accumulation
                loss = loss / self.config.training.gradient_accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Update weights
            if (batch_idx + 1) % self.config.training.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.training.grad_clip_max_norm,
                )
                
                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Warmup scheduler (step-level)
                if 'warmup' in self.schedulers:
                    warmup_scheduler = self.schedulers['warmup']
                    if not warmup_scheduler.is_warmup_done():
                        warmup_scheduler.step()
                
                self.global_step += 1
            
            # Track metrics
            epoch_metrics.update({
                'loss': loss.item() * self.config.training.gradient_accumulation_steps,
                'accuracy': loss_dict['accuracy'].item(),
                'grad_norm': grad_norm.item() if isinstance(grad_norm, torch.Tensor) else float(grad_norm),
            })
            
            # Update progress bar
            if batch_idx % self.config.log_every_n_steps == 0:
                current_lr = get_lr(self.optimizer)
                pbar.set_postfix({
                    'loss': f"{epoch_metrics.get_latest('loss'):.4f}",
                    'acc': f"{epoch_metrics.get_latest('accuracy'):.4f}",
                    'lr': f"{current_lr.get('decoder', 0):.2e}",
                    'tf': f"{self.teacher_forcing_ratio:.2f}",
                })
        
        # Get epoch averages
        epoch_avg_metrics = {
            'train_loss': epoch_metrics.get_average('loss'),
            'train_accuracy': epoch_metrics.get_average('accuracy'),
            'train_grad_norm': epoch_metrics.get_average('grad_norm'),
        }
        
        return epoch_avg_metrics    
    def _apply_scheduled_sampling(
        self,
        captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply scheduled sampling to captions.
        
        Args:
            captions: Ground truth captions
            caption_lengths: Caption lengths
            
        Returns:
            Modified captions with some ground truth tokens replaced by model predictions
        """
        # This is a simplified version - in practice, you'd generate predictions
        # and selectively use them instead of ground truth
        # For now, we'll just return the original captions
        # A full implementation would require running the model step-by-step
        return captions
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """
        Validate model.
        
        Returns:
            Dictionary of validation metrics
        """
        self.logger.info("Running validation...")
        
        # Compute metrics
        metrics = self.evaluator.evaluate(
            self.val_loader,
            max_length=self.config.data.max_caption_length,
        )
        
        # Add val_ prefix
        val_metrics = {f'val_{k}': v for k, v in metrics.items()}
        
        # Generate samples for logging
        samples = self.evaluator.generate_samples(
            self.val_loader,
            num_samples=3,
            max_length=self.config.data.max_caption_length,
        )
        
        # Log samples
        self.logger.info("\nSample generations:")
        for i, sample in enumerate(samples):
            self.logger.info(f"  Sample {i + 1}:")
            self.logger.info(f"    Reference:  {sample['reference']}")
            self.logger.info(f"    Prediction: {sample['prediction']}")
        
        return val_metrics
    
    def update_teacher_forcing_ratio(self):
        """Update teacher forcing ratio based on schedule."""
        if self.config.training.teacher_forcing_decay == 'linear':
            # Linear decay
            total_epochs = self.config.training.num_epochs
            start_ratio = self.config.training.teacher_forcing_ratio_start
            end_ratio = self.config.training.teacher_forcing_ratio_end
            
            self.teacher_forcing_ratio = start_ratio - (
                (start_ratio - end_ratio) * self.current_epoch / total_epochs
            )
        elif self.config.training.teacher_forcing_decay == 'exponential':
            # Exponential decay
            k = 5.0  # Decay constant
            epoch_ratio = self.current_epoch / self.config.training.num_epochs
            self.teacher_forcing_ratio = self.config.training.teacher_forcing_ratio_end + (
                self.config.training.teacher_forcing_ratio_start - self.config.training.teacher_forcing_ratio_end
            ) * np.exp(-k * epoch_ratio)
        else:
            # No decay
            self.teacher_forcing_ratio = self.config.training.teacher_forcing_ratio_start
        
        self.teacher_forcing_ratio = max(
            self.teacher_forcing_ratio,
            self.config.training.teacher_forcing_ratio_end,
        )
    
    def check_early_stopping(self, metric_value: float) -> bool:
        """
        Check if early stopping criteria is met.
        
        Args:
            metric_value: Current metric value
            
        Returns:
            True if should stop training
        """
        mode = self.config.training.early_stopping_mode
        
        # Check if metric improved
        if mode == 'max':
            is_better = metric_value > self.best_metric
        else:
            is_better = metric_value < self.best_metric
        
        if is_better:
            self.best_metric = metric_value
            self.patience_counter = 0
            return False, True  # Don't stop, is best
        else:
            self.patience_counter += 1
            
            if self.patience_counter >= self.config.training.early_stopping_patience:
                self.logger.info(f"Early stopping triggered after {self.patience_counter} epochs without improvement")
                return True, False  # Stop, not best
            
            return False, False  # Don't stop, not best
    
    def train(self):
        """Main training loop."""
        self.logger.info("Starting training...")
        self.logger.info(f"Total epochs: {self.config.training.num_epochs}")
        self.logger.info(f"Steps per epoch: {len(self.train_loader)}")
        
        for epoch in range(self.config.training.num_epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # Update teacher forcing ratio
            self.update_teacher_forcing_ratio()
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Step main scheduler (epoch-level)
            if 'main' in self.schedulers and 'warmup' in self.schedulers:
                if self.schedulers['warmup'].is_warmup_done():
                    if isinstance(self.schedulers['main'], type(self.schedulers.get('main'))):
                        self.schedulers['main'].step(epoch)
            elif 'main' in self.schedulers:
                self.schedulers['main'].step(epoch)
            
            # Validate
            if (epoch + 1) % self.config.eval_every_n_epochs == 0:
                val_metrics = self.validate()
            else:
                val_metrics = {}
            
            # Combine metrics
            all_metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            current_lr = get_lr(self.optimizer)
            epoch_time = time.time() - epoch_start_time
            
            self.logger.info(f"\nEpoch {epoch + 1}/{self.config.training.num_epochs} Summary:")
            self.logger.info(f"  Time: {epoch_time:.2f}s")
            self.logger.info(f"  Learning rates: {current_lr}")
            self.logger.info(f"  Teacher forcing ratio: {self.teacher_forcing_ratio:.4f}")
            
            for key, value in all_metrics.items():
                self.logger.info(f"  {key}: {value:.4f}")
            
            # Check early stopping
            if val_metrics:
                metric_key = f"val_{self.config.training.early_stopping_metric}"
                if metric_key in val_metrics:
                    should_stop, is_best = self.check_early_stopping(val_metrics[metric_key])
                else:
                    should_stop, is_best = False, False
            else:
                should_stop, is_best = False, False
            
            # Save checkpoint
            if (epoch + 1) % self.config.training.save_every_n_epochs == 0 or is_best:
                self.checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch + 1,
                    metrics=all_metrics,
                    config=self.config,
                    is_best=is_best,
                )
            
            # Early stopping
            if should_stop:
                self.logger.info("Early stopping - training complete!")
                break
        
        self.logger.info("\nTraining complete!")
        self.logger.info(f"Best {self.config.training.early_stopping_metric}: {self.best_metric:.4f}")
    
    def resume_from_checkpoint(self, checkpoint_path: str):
        """
        Resume training from checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint
        """
        checkpoint = self.checkpoint_manager.load_checkpoint(
            checkpoint_path,
            model=self.model,
            optimizer=self.optimizer,
        )
        
        self.current_epoch = checkpoint['epoch']
        self.logger.info(f"Resumed training from epoch {self.current_epoch}")