# configs/rtx4050_config.py
from configs.base_config import ExperimentConfig, EncoderConfig, DecoderConfig, TrainingConfig, DataConfig
from dataclasses import dataclass, field


def get_rtx4050_stage1_config() -> ExperimentConfig:
    """Optimized Stage 1 config for RTX 4050 (6GB VRAM)."""
    config = ExperimentConfig(
        experiment_name="flickr8k_stage1_rtx4050",
        device="cuda",
        mixed_precision=True,  # CRITICAL for RTX 4050
        
        encoder=EncoderConfig(
            name="efficientnet_b4",
            pretrained=True,
            frozen_blocks=list(range(7)),  # All frozen
            dropout=0.4,
        ),
        
        decoder=DecoderConfig(
            embed_dim=256, #reduced form 512 for memory
            hidden_dim=256, #reduced from 512 for memory
            num_layers=1,
            dropout=0.4,
            recurrent_dropout=0.3,
            attention_dim=512,
        ),
        
        training=TrainingConfig(
            stage=1,
            num_epochs=5,
            
            # REDUCED BATCH SIZE for 6GB VRAM
            batch_size=16,  # Reduced from 32
            gradient_accumulation_steps=2,  # Effective batch size = 32
            
            # Optimizer
            optimizer="adamw",
            decoder_lr=5e-4,
            encoder_lr=0.0,
            weight_decay_decoder=1e-3,
            weight_decay_encoder=1e-4,
            
            # Scheduling
            use_warmup=True,
            warmup_epochs=1,
            scheduler="cosine",
            cosine_t_max=5,
            min_lr=1e-6,
            
            # Regularization
            grad_clip_max_norm=5.0,
            label_smoothing=0.1,
            
            # Teacher forcing
            teacher_forcing_ratio_start=1.0,
            teacher_forcing_ratio_end=1.0,
            
            # Data loading - REDUCED for memory
            num_workers=2,  # Reduced from 4
            pin_memory=True,
            
            # Checkpointing
            save_every_n_epochs=1,
            keep_last_n_checkpoints=2,  # Save disk space
            early_stopping_patience=5,
            early_stopping_metric="BLEU-4",
        ),
        
        data=DataConfig(
            dataset="flickr8k",
            image_size=320,  # Reduced from 380 for memory
            use_augmentation=False,
            max_caption_length=50,
            min_word_freq=5,
        ),
    )
    return config


def get_rtx4050_stage2_config() -> ExperimentConfig:
    """Optimized Stage 2 config for RTX 4050."""
    config = get_rtx4050_stage1_config()
    config.experiment_name = "flickr8k_stage2_rtx4050"
    
    # Unfreeze block 6
    config.encoder.frozen_blocks = [0, 1, 2, 3, 4, 5]
    config.encoder.dropout = 0.3
    config.decoder.dropout = 0.3
    
    # Training updates
    config.training.stage = 2
    config.training.num_epochs = 7
    config.training.batch_size = 12  # Further reduced for encoder fine-tuning
    config.training.gradient_accumulation_steps = 4  # Effective batch = 48
    config.training.decoder_lr = 2e-4
    config.training.encoder_lr = 1e-5
    config.training.teacher_forcing_ratio_start = 0.95
    config.training.teacher_forcing_ratio_end = 0.6
    config.training.teacher_forcing_decay = "linear"
    
    # Enable augmentation
    config.data.use_augmentation = True
    
    return config


def get_rtx4050_stage3_config() -> ExperimentConfig:
    """Optimized Stage 3 config for RTX 4050."""
    config = get_rtx4050_stage2_config()
    config.experiment_name = "flickr8k_stage3_rtx4050"
    
    # Unfreeze blocks 5-6
    config.encoder.frozen_blocks = [0, 1, 2, 3, 4]
    
    # Training updates
    config.training.stage = 3
    config.training.num_epochs = 8
    config.training.batch_size = 10  # Minimum for stable training
    config.training.gradient_accumulation_steps = 6  # Effective batch = 60
    config.training.decoder_lr = 1e-4
    config.training.encoder_lr = 1e-5
    config.training.teacher_forcing_ratio_start = 0.6
    config.training.teacher_forcing_ratio_end = 0.2
    
    return config