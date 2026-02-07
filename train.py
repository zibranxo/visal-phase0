# train.py
import os
import torch
import random
import numpy as np
import argparse
from pathlib import Path
import pandas as pd

from configs.base_config import (
    ExperimentConfig,
    get_stage1_config,
    get_stage2_config,
    get_stage3_config,
)
from data.vocabulary import Vocabulary
from data.transforms import get_train_transforms, get_val_transforms
from data.dataset import load_flickr_dataset, collate_fn
from models.captioning_model import ImageCaptioningModel
from training.trainer import CaptioningTrainer
from utils.logging_utils import setup_logger
from torch.utils.data import DataLoader


def set_seed(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def build_or_load_vocabulary(config: ExperimentConfig, force_rebuild: bool = False):
    """Build or load vocabulary."""
    vocab_path = Path(config.checkpoint_dir) / "vocabulary.pkl"
    
    if vocab_path.exists() and not force_rebuild:
        print(f"Loading vocabulary from {vocab_path}")
        vocabulary = Vocabulary.load(str(vocab_path))
    else:
        print("Building vocabulary from training data...")
        
        # Load captions for vocabulary building
        df = pd.read_csv(config.data.captions_file)
        
        # Ensure correct column names
        if 'image' not in df.columns or 'caption' not in df.columns:
            df.columns = ['image', 'caption'] + list(df.columns[2:])
        
        # Tokenize captions
        tokenized_captions = []
        for caption in df['caption']:
            if isinstance(caption, str):
                tokens = caption.lower().split()
                tokenized_captions.append(tokens)
        
        # Build vocabulary
        vocabulary = Vocabulary(
            min_freq=config.data.min_word_freq,
            max_size=config.data.max_vocab_size,
        )
        vocabulary.build_vocabulary(tokenized_captions)
        
        # Save vocabulary
        vocab_path.parent.mkdir(parents=True, exist_ok=True)
        vocabulary.save(str(vocab_path))
    
    return vocabulary


def prepare_data(config: ExperimentConfig, vocabulary):
    """Prepare data loaders."""
    # Get transforms
    train_transforms = get_train_transforms(config)
    val_transforms = get_val_transforms(config)
    
    # Load datasets
    train_dataset = load_flickr_dataset(
        captions_file=config.data.captions_file,
        image_dir=config.data.image_dir,
        vocabulary=vocabulary,
        transform=train_transforms,
        max_caption_length=config.data.max_caption_length,
        split='train',
        seed=config.seed,
    )
    
    val_dataset = load_flickr_dataset(
        captions_file=config.data.captions_file,
        image_dir=config.data.image_dir,
        vocabulary=vocabulary,
        transform=val_transforms,
        max_caption_length=config.data.max_caption_length,
        split='val',
        seed=config.seed,
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        collate_fn=collate_fn,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        collate_fn=collate_fn,
    )
    
    return train_loader, val_loader


def build_model(config: ExperimentConfig, vocabulary):
    """Build model."""
    model = ImageCaptioningModel(
        vocab_size=len(vocabulary),
        encoder_config=config.encoder,
        decoder_config=config.decoder,
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nModel Architecture:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Frozen parameters: {total_params - trainable_params:,}")
    
    return model


def main(args):
    """Main training function."""
    # Load config based on stage
    if args.stage == 1:
        config = get_stage1_config()
    elif args.stage == 2:
        config = get_stage2_config()
    elif args.stage == 3:
        config = get_stage3_config()
    else:
        raise ValueError(f"Invalid stage: {args.stage}")
    
    # Override config with command line arguments
    if args.config:
        config = ExperimentConfig.load(args.config)
    
    if args.data_dir:
        config.data.data_dir = args.data_dir
        config.data.image_dir = os.path.join(args.data_dir, 'images')
        config.data.captions_file = os.path.join(args.data_dir, 'captions.txt')
    
    if args.batch_size:
        config.training.batch_size = args.batch_size
    
    if args.epochs:
        config.training.num_epochs = args.epochs
    
    if args.lr:
        config.training.decoder_lr = args.lr
    
    # Update experiment name
    config.experiment_name = f"{config.data.dataset}_stage{args.stage}"
    
    # Create output directories
    output_dir = Path(config.output_dir) / config.experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config.checkpoint_dir = str(output_dir / "checkpoints")
    config.log_dir = str(output_dir / "logs")
    
    Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
    Path(config.log_dir).mkdir(parents=True, exist_ok=True)
    
    # Save config
    config.save(str(output_dir / "config.yaml"))
    
    # Setup logger
    logger = setup_logger(
        name="ImageCaptioning",
        log_dir=config.log_dir,
    )
    
    logger.info(f"Starting experiment: {config.experiment_name}")
    logger.info(f"Stage: {args.stage}")
    
    # Set seed
    set_seed(config.seed)
    logger.info(f"Random seed: {config.seed}")
    
    # Build or load vocabulary
    vocabulary = build_or_load_vocabulary(config, force_rebuild=args.rebuild_vocab)
    logger.info(f"Vocabulary size: {len(vocabulary)}")
    
    # Prepare data
    logger.info("Preparing data loaders...")
    train_loader, val_loader = prepare_data(config, vocabulary)
    logger.info(f"Training samples: {len(train_loader.dataset)}")
    logger.info(f"Validation samples: {len(val_loader.dataset)}")
    
    # Build model
    logger.info("Building model...")
    model = build_model(config, vocabulary)
    
    # Load checkpoint if resuming
    if args.resume:
        logger.info(f"Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Resumed from epoch {checkpoint['epoch']}")
    
    # Create trainer
    trainer = CaptioningTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocabulary=vocabulary,
        config=config,
        logger=logger,
    )
    
    # Resume training if specified
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)
    
    # Train
    trainer.train()
    
    logger.info("Training complete!")
    logger.info(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train image captioning model")
    
    # Stage selection
    parser.add_argument(
        '--stage',
        type=int,
        required=True,
        choices=[1, 2, 3],
        help='Training stage (1: frozen encoder, 2: unfreeze block 6, 3: unfreeze blocks 5-6)',
    )
    
    # Config
    parser.add_argument('--config', type=str, help='Path to config file')
    
    # Data
    parser.add_argument('--data-dir', type=str, help='Path to data directory')
    parser.add_argument('--rebuild-vocab', action='store_true', help='Rebuild vocabulary')
    
    # Training
    parser.add_argument('--epochs', type=int, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    
    # Checkpointing
    parser.add_argument('--resume', type=str, help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    
    main(args)