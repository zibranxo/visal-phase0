# configs/base_config.py
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
import yaml
from pathlib import Path


@dataclass
class EncoderConfig:
    """Configuration for the encoder."""
    name: str = "efficientnet_b4"
    pretrained: bool = True
    frozen_blocks: List[int] = field(default_factory=lambda: list(range(7)))  # Freeze all blocks initially
    feature_dim: int = 1792  # EfficientNet-B4 output dimension
    dropout: float = 0.3
    
    
@dataclass
class DecoderConfig:
    """Configuration for the decoder."""
    embed_dim: int = 512
    hidden_dim: int = 512
    num_layers: int = 1
    dropout: float = 0.3
    recurrent_dropout: float = 0.2
    attention_dim: int = 512
    

@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Training stages
    stage: int = 1  # 1, 2, or 3
    num_epochs: int = 5
    
    # Optimization
    optimizer: str = "adamw"
    encoder_lr: float = 1e-5
    decoder_lr: float = 5e-4
    weight_decay_encoder: float = 1e-4
    weight_decay_decoder: float = 1e-3
    betas: tuple = (0.9, 0.999)
    
    # Learning rate scheduling
    use_warmup: bool = True
    warmup_epochs: int = 1
    scheduler: str = "cosine"  # 'cosine', 'reduce_on_plateau', 'step'
    cosine_t_max: int = 5
    min_lr: float = 1e-6
    
    # Regularization
    grad_clip_max_norm: float = 5.0
    label_smoothing: float = 0.1
    
    # Teacher forcing
    teacher_forcing_ratio_start: float = 1.0
    teacher_forcing_ratio_end: float = 1.0
    teacher_forcing_decay: str = "linear"  # 'linear', 'exponential', 'none'
    
    # Batch size and data loading
    batch_size: int = 32
    num_workers: int = 4
    pin_memory: bool = True
    gradient_accumulation_steps: int = 1
    
    # Early stopping
    early_stopping_patience: int = 5
    early_stopping_metric: str = "BLEU-4"  # or 'CIDEr', 'loss'
    early_stopping_mode: str = "max"  # 'max' for metrics, 'min' for loss
    
    # Checkpointing
    save_every_n_epochs: int = 1
    keep_last_n_checkpoints: int = 3
    

@dataclass
class DataConfig:
    """Configuration for data."""
    dataset: str = "flickr8k"  # 'flickr8k', 'flickr30k', 'mscoco'
    data_dir: str = "./data/flickr8k"
    image_dir: str = "./data/flickr8k/images"
    captions_file: str = "./data/flickr8k/captions.txt"
    
    # Image preprocessing
    image_size: int = 380  # EfficientNet-B4 default
    normalize_mean: tuple = (0.485, 0.456, 0.406)
    normalize_std: tuple = (0.229, 0.224, 0.225)
    
    # Augmentation (only used when encoder is unfrozen)
    use_augmentation: bool = False
    horizontal_flip_prob: float = 0.5
    color_jitter_brightness: float = 0.2
    color_jitter_contrast: float = 0.2
    color_jitter_saturation: float = 0.2
    
    # Vocabulary
    min_word_freq: int = 5
    max_vocab_size: int = 10000
    
    # Caption processing
    max_caption_length: int = 50
    

@dataclass
class ExperimentConfig:
    """Main experiment configuration."""
    experiment_name: str = "flickr8k_stage1"
    output_dir: str = "./outputs"
    checkpoint_dir: str = "./checkpoints"
    log_dir: str = "./logs"
    
    # Reproducibility
    seed: int = 42
    deterministic: bool = True
    
    # Logging
    log_every_n_steps: int = 50
    eval_every_n_epochs: int = 1
    
    # Device
    device: str = "cuda"
    mixed_precision: bool = True  # Use automatic mixed precision
    
    # Sub-configs
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    decoder: DecoderConfig = field(default_factory=DecoderConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data: DataConfig = field(default_factory=DataConfig)
    
    def save(self, path: str):
        """Save configuration to YAML file."""
        with open(path, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @classmethod
    def load(cls, path: str) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        with open(path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'experiment_name': self.experiment_name,
            'output_dir': self.output_dir,
            'checkpoint_dir': self.checkpoint_dir,
            'log_dir': self.log_dir,
            'seed': self.seed,
            'deterministic': self.deterministic,
            'log_every_n_steps': self.log_every_n_steps,
            'eval_every_n_epochs': self.eval_every_n_epochs,
            'device': self.device,
            'mixed_precision': self.mixed_precision,
            'encoder': {
                'name': self.encoder.name,
                'pretrained': self.encoder.pretrained,
                'frozen_blocks': self.encoder.frozen_blocks,
                'feature_dim': self.encoder.feature_dim,
                'dropout': self.encoder.dropout,
            },
            'decoder': {
                'embed_dim': self.decoder.embed_dim,
                'hidden_dim': self.decoder.hidden_dim,
                'num_layers': self.decoder.num_layers,
                'dropout': self.decoder.dropout,
                'recurrent_dropout': self.decoder.recurrent_dropout,
                'attention_dim': self.decoder.attention_dim,
            },
            'training': {
                'stage': self.training.stage,
                'num_epochs': self.training.num_epochs,
                'optimizer': self.training.optimizer,
                'encoder_lr': self.training.encoder_lr,
                'decoder_lr': self.training.decoder_lr,
                'weight_decay_encoder': self.training.weight_decay_encoder,
                'weight_decay_decoder': self.training.weight_decay_decoder,
                'betas': self.training.betas,
                'use_warmup': self.training.use_warmup,
                'warmup_epochs': self.training.warmup_epochs,
                'scheduler': self.training.scheduler,
                'cosine_t_max': self.training.cosine_t_max,
                'min_lr': self.training.min_lr,
                'grad_clip_max_norm': self.training.grad_clip_max_norm,
                'label_smoothing': self.training.label_smoothing,
                'teacher_forcing_ratio_start': self.training.teacher_forcing_ratio_start,
                'teacher_forcing_ratio_end': self.training.teacher_forcing_ratio_end,
                'teacher_forcing_decay': self.training.teacher_forcing_decay,
                'batch_size': self.training.batch_size,
                'num_workers': self.training.num_workers,
                'pin_memory': self.training.pin_memory,
                'gradient_accumulation_steps': self.training.gradient_accumulation_steps,
                'early_stopping_patience': self.training.early_stopping_patience,
                'early_stopping_metric': self.training.early_stopping_metric,
                'early_stopping_mode': self.training.early_stopping_mode,
                'save_every_n_epochs': self.training.save_every_n_epochs,
                'keep_last_n_checkpoints': self.training.keep_last_n_checkpoints,
            },
            'data': {
                'dataset': self.data.dataset,
                'data_dir': self.data.data_dir,
                'image_dir': self.data.image_dir,
                'captions_file': self.data.captions_file,
                'image_size': self.data.image_size,
                'normalize_mean': self.data.normalize_mean,
                'normalize_std': self.data.normalize_std,
                'use_augmentation': self.data.use_augmentation,
                'horizontal_flip_prob': self.data.horizontal_flip_prob,
                'color_jitter_brightness': self.data.color_jitter_brightness,
                'color_jitter_contrast': self.data.color_jitter_contrast,
                'color_jitter_saturation': self.data.color_jitter_saturation,
                'min_word_freq': self.data.min_word_freq,
                'max_vocab_size': self.data.max_vocab_size,
                'max_caption_length': self.data.max_caption_length,
            }
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """Create config from dictionary."""
        encoder_config = EncoderConfig(**config_dict.get('encoder', {}))
        decoder_config = DecoderConfig(**config_dict.get('decoder', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        
        return cls(
            experiment_name=config_dict.get('experiment_name', 'experiment'),
            output_dir=config_dict.get('output_dir', './outputs'),
            checkpoint_dir=config_dict.get('checkpoint_dir', './checkpoints'),
            log_dir=config_dict.get('log_dir', './logs'),
            seed=config_dict.get('seed', 42),
            deterministic=config_dict.get('deterministic', True),
            log_every_n_steps=config_dict.get('log_every_n_steps', 50),
            eval_every_n_epochs=config_dict.get('eval_every_n_epochs', 1),
            device=config_dict.get('device', 'cuda'),
            mixed_precision=config_dict.get('mixed_precision', True),
            encoder=encoder_config,
            decoder=decoder_config,
            training=training_config,
            data=data_config,
        )


def get_stage1_config() -> ExperimentConfig:
    """Get configuration for Stage 1 (frozen encoder, decoder training)."""
    config = ExperimentConfig(
        experiment_name="flickr8k_stage1",
        encoder=EncoderConfig(
            frozen_blocks=list(range(7)),  # Freeze all blocks
            dropout=0.4,
        ),
        decoder=DecoderConfig(
            dropout=0.4,
            recurrent_dropout=0.3,
        ),
        training=TrainingConfig(
            stage=1,
            num_epochs=5,
            decoder_lr=5e-4,
            encoder_lr=0.0,  # Not used (encoder frozen)
            weight_decay_decoder=1e-3,
            teacher_forcing_ratio_start=1.0,
            teacher_forcing_ratio_end=1.0,
            batch_size=32,
            use_warmup=True,
            warmup_epochs=1,
            scheduler="cosine",
            cosine_t_max=5,
        ),
        data=DataConfig(
            use_augmentation=False,  # No augmentation when encoder frozen
        ),
    )
    return config


def get_stage2_config() -> ExperimentConfig:
    """Get configuration for Stage 2 (unfreeze block 6)."""
    config = ExperimentConfig(
        experiment_name="flickr8k_stage2",
        encoder=EncoderConfig(
            frozen_blocks=[0, 1, 2, 3, 4, 5],  # Freeze blocks 0-5, unfreeze 6
            dropout=0.3,
        ),
        decoder=DecoderConfig(
            dropout=0.3,
            recurrent_dropout=0.2,
        ),
        training=TrainingConfig(
            stage=2,
            num_epochs=7,
            decoder_lr=2e-4,
            encoder_lr=1e-5,
            weight_decay_encoder=1e-4,
            weight_decay_decoder=1e-3,
            teacher_forcing_ratio_start=0.95,
            teacher_forcing_ratio_end=0.6,
            teacher_forcing_decay="linear",
            batch_size=48,
            use_warmup=False,
            scheduler="cosine",
            cosine_t_max=7,
        ),
        data=DataConfig(
            use_augmentation=True,  # Add augmentation when fine-tuning encoder
        ),
    )
    return config


def get_stage3_config() -> ExperimentConfig:
    """Get configuration for Stage 3 (unfreeze blocks 5-6)."""
    config = ExperimentConfig(
        experiment_name="flickr8k_stage3",
        encoder=EncoderConfig(
            frozen_blocks=[0, 1, 2, 3, 4],  # Freeze blocks 0-4, unfreeze 5-6
            dropout=0.3,
        ),
        decoder=DecoderConfig(
            dropout=0.3,
            recurrent_dropout=0.2,
        ),
        training=TrainingConfig(
            stage=3,
            num_epochs=8,
            decoder_lr=1e-4,
            encoder_lr=1e-5,  # Will be different for blocks 5 and 6
            weight_decay_encoder=1e-4,
            weight_decay_decoder=1e-3,
            teacher_forcing_ratio_start=0.6,
            teacher_forcing_ratio_end=0.2,
            teacher_forcing_decay="linear",
            batch_size=64,
            use_warmup=False,
            scheduler="cosine",
            cosine_t_max=8,
            early_stopping_patience=5,
        ),
        data=DataConfig(
            use_augmentation=True,
        ),
    )
    return config