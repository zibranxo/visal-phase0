# training/optimizer.py
import torch
from torch.optim import AdamW, Adam, SGD, RMSprop
from typing import List, Dict, Any


def build_optimizer(
    model,
    config,
    stage: int = 1,
) -> torch.optim.Optimizer:
    """
    Build optimizer with parameter groups.
    
    Args:
        model: The captioning model
        config: Training configuration
        stage: Training stage (1, 2, or 3)
        
    Returns:
        Optimizer
    """
    # Separate encoder and decoder parameters
    encoder_params = list(model.encoder.parameters())
    decoder_params = list(model.decoder.parameters())
    
    # Filter trainable parameters
    encoder_trainable = [p for p in encoder_params if p.requires_grad]
    decoder_trainable = [p for p in decoder_params if p.requires_grad]
    
    # Build parameter groups
    param_groups = []
    
    # Decoder parameters (always trainable)
    if len(decoder_trainable) > 0:
        param_groups.append({
            'params': decoder_trainable,
            'lr': config.training.decoder_lr,
            'weight_decay': config.training.weight_decay_decoder,
            'name': 'decoder',
        })
    
    # Encoder parameters (only if unfrozen)
    if len(encoder_trainable) > 0:
        # For stage 3, we can use different LRs for different blocks
        if stage == 3 and config.training.encoder_lr > 0:
            # Separate blocks 5 and 6
            block6_params = []
            block5_params = []
            other_params = []
            
            for name, param in model.encoder.named_parameters():
                if not param.requires_grad:
                    continue
                    
                if 'features.7' in name:  # Block 6
                    block6_params.append(param)
                elif 'features.6' in name:  # Block 5
                    block5_params.append(param)
                else:
                    other_params.append(param)
            
            if len(block6_params) > 0:
                param_groups.append({
                    'params': block6_params,
                    'lr': config.training.encoder_lr,
                    'weight_decay': config.training.weight_decay_encoder,
                    'name': 'encoder_block6',
                })
            
            if len(block5_params) > 0:
                param_groups.append({
                    'params': block5_params,
                    'lr': config.training.encoder_lr * 0.5,  # Half LR for block 5
                    'weight_decay': config.training.weight_decay_encoder,
                    'name': 'encoder_block5',
                })
            
            if len(other_params) > 0:
                param_groups.append({
                    'params': other_params,
                    'lr': config.training.encoder_lr * 0.2,  # Even lower for other blocks
                    'weight_decay': config.training.weight_decay_encoder,
                    'name': 'encoder_other',
                })
        else:
            # Uniform encoder LR for stages 1-2
            param_groups.append({
                'params': encoder_trainable,
                'lr': config.training.encoder_lr,
                'weight_decay': config.training.weight_decay_encoder,
                'name': 'encoder',
            })
    
    # Create optimizer
    if config.training.optimizer.lower() == 'adamw':
        optimizer = AdamW(
            param_groups,
            betas=config.training.betas,
        )
    elif config.training.optimizer.lower() == 'adam':
        optimizer = Adam(
            param_groups,
            betas=config.training.betas,
        )
    elif config.training.optimizer.lower() == 'sgd':
        optimizer = SGD(
            param_groups,
            momentum=0.9,
            nesterov=True,
        )
    elif config.training.optimizer.lower() == 'rmsprop':
        optimizer = RMSprop(
            param_groups,
            momentum=0.9,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.training.optimizer}")
    
    # Print parameter group info
    print("\nOptimizer configuration:")
    for group in optimizer.param_groups:
        n_params = sum(p.numel() for p in group['params'])
        print(f"  {group['name']}: {n_params:,} params, LR={group['lr']:.2e}, WD={group['weight_decay']:.2e}")
    
    return optimizer


def get_lr(optimizer) -> Dict[str, float]:
    """Get current learning rates from optimizer."""
    lrs = {}
    for param_group in optimizer.param_groups:
        lrs[param_group['name']] = param_group['lr']
    return lrs


def set_lr(optimizer, lr_dict: Dict[str, float]):
    """Set learning rates for optimizer."""
    for param_group in optimizer.param_groups:
        if param_group['name'] in lr_dict:
            param_group['lr'] = lr_dict[param_group['name']]