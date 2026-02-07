# train_rtx4050.py
import os
import sys
import torch
import argparse
from pathlib import Path

# Add configs for RTX 4050
from configs.rtx4050_config import (
    get_rtx4050_stage1_config,
    get_rtx4050_stage2_config,
    get_rtx4050_stage3_config,
)
from utils.memory_utils import (
    get_gpu_memory_info,
    clear_gpu_memory,
    estimate_batch_size,
)

# Import original training utilities
from train import (
    set_seed,
    build_or_load_vocabulary,
    prepare_data,
    build_model,
)
from training.trainer import CaptioningTrainer
from utils.logging_utils import setup_logger


def check_gpu_compatibility():
    """Check if GPU is available and compatible."""
    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available!")
        print("Please check:")
        print("  1. NVIDIA GPU is installed")
        print("  2. CUDA drivers are installed")
        print("  3. PyTorch CUDA version matches your CUDA version")
        print("\nCheck PyTorch installation:")
        print(f"  PyTorch version: {torch.__version__}")
        print(f"  CUDA available: {torch.cuda.is_available()}")
        return False
    
    print("✓ CUDA is available!")
    print(f"  Device: {torch.cuda.get_device_name(0)}")
    print(f"  CUDA Version: {torch.version.cuda}")
    print(f"  PyTorch Version: {torch.__version__}")
    
    # Check memory
    total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"  Total GPU Memory: {total_memory:.2f} GB")
    
    if total_memory < 6:
        print("\nWARNING: GPU has less than 6GB memory.")
        print("Training may require very small batch sizes.")
    
    return True


def main(args):
    """Main training function optimized for RTX 4050."""
    
    # Check GPU
    if not check_gpu_compatibility():
        print("\nFalling back to CPU training (will be VERY slow)")
        device = "cpu"
    else:
        device = "cuda"
    
    # Clear GPU memory before starting
    clear_gpu_memory()
    
    # Load appropriate config
    if args.stage == 1:
        config = get_rtx4050_stage1_config()
    elif args.stage == 2:
        config = get_rtx4050_stage2_config()
    elif args.stage == 3:
        config = get_rtx4050_stage3_config()
    else:
        raise ValueError(f"Invalid stage: {args.stage}")
    
    # Override with command line args
    if args.data_dir:
        config.data.data_dir = args.data_dir
        config.data.image_dir = os.path.join(args.data_dir, 'images')
        config.data.captions_file = os.path.join(args.data_dir, 'captions.txt')
    
    if args.batch_size:
        print(f"\nOverriding batch size: {config.training.batch_size} -> {args.batch_size}")
        config.training.batch_size = args.batch_size
    
    config.device = device
    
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
    logger = setup_logger(name="ImageCaptioning", log_dir=config.log_dir)
    
    logger.info(f"Starting experiment: {config.experiment_name}")
    logger.info(f"Device: {device}")
    logger.info(f"Stage: {args.stage}")
    
    # Set seed
    set_seed(config.seed)
    
    # Build vocabulary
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
    
    # Estimate optimal batch size if requested
    if args.estimate_batch_size:
        logger.info("\nEstimating optimal batch size...")
        recommended_batch = estimate_batch_size(model, image_size=config.data.image_size)
        logger.info(f"Recommended batch size: {recommended_batch}")
        logger.info(f"Current batch size: {config.training.batch_size}")
        logger.info(f"Effective batch size (with accumulation): {config.training.batch_size * config.training.gradient_accumulation_steps}")
    
    # Load checkpoint if resuming
    if args.resume:
        logger.info(f"Loading checkpoint from {args.resume}")
        checkpoint = torch.load(args.resume, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Resumed from epoch {checkpoint['epoch']}")
    
    # Show memory before training
    logger.info("\nGPU Memory before training:")
    get_gpu_memory_info()
    
    # Create trainer
    trainer = CaptioningTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        vocabulary=vocabulary,
        config=config,
        logger=logger,
    )
    
    # Resume if specified
    if args.resume:
        trainer.resume_from_checkpoint(args.resume)
    
    # Train
    try:
        trainer.train()
    except RuntimeError as e:
        if "out of memory" in str(e):
            logger.error("\n" + "="*70)
            logger.error("OUT OF MEMORY ERROR!")
            logger.error("="*70)
            logger.error("\nTry these solutions:")
            logger.error("  1. Reduce batch size: --batch-size 8")
            logger.error("  2. Increase gradient accumulation in config")
            logger.error("  3. Reduce image size in config (380 -> 320)")
            logger.error("  4. Close other GPU applications")
            logger.error("  5. Use smaller model (reduce hidden_dim to 256)")
            logger.error("="*70)
            
            # Clear memory and show status
            clear_gpu_memory()
            get_gpu_memory_info()
        raise e
    
    logger.info("\nTraining complete!")
    logger.info(f"Outputs saved to: {output_dir}")
    
    # Final memory status
    logger.info("\nFinal GPU Memory:")
    get_gpu_memory_info()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train image captioning model on RTX 4050"
    )
    
    parser.add_argument(
        '--stage',
        type=int,
        required=True,
        choices=[1, 2, 3],
        help='Training stage',
    )
    
    parser.add_argument('--data-dir', type=str, required=True, help='Path to data directory')
    parser.add_argument('--batch-size', type=int, help='Override batch size')
    parser.add_argument('--rebuild-vocab', action='store_true', help='Rebuild vocabulary')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint')
    parser.add_argument('--estimate-batch-size', action='store_true', help='Estimate optimal batch size')
    
    args = parser.parse_args()
    
    main(args)