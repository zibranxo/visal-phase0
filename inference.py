# inference.py
import torch
import argparse
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

from configs.base_config import ExperimentConfig
from data.vocabulary import Vocabulary
from data.transforms import get_val_transforms
from models.captioning_model import ImageCaptioningModel


class CaptionGenerator:
    """Generate captions for images."""
    
    def __init__(
        self,
        checkpoint_path: str,
        vocab_path: str,
        config_path: str = None,
        device: str = 'cuda',
    ):
        """
        Initialize generator.
        
        Args:
            checkpoint_path: Path to model checkpoint
            vocab_path: Path to vocabulary file
            config_path: Path to config file (optional)
            device: Device to use
        """
        self.device = device
        
        # Load config
        if config_path:
            self.config = ExperimentConfig.load(config_path)
        else:
            # Load from checkpoint
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            self.config = ExperimentConfig.from_dict(checkpoint['config'])
        
        # Load vocabulary
        self.vocabulary = Vocabulary.load(vocab_path)
        print(f"Loaded vocabulary with {len(self.vocabulary)} words")
        
        # Build model
        self.model = ImageCaptioningModel(
            vocab_size=len(self.vocabulary),
            encoder_config=self.config.encoder,
            decoder_config=self.config.decoder,
        )
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Loaded model from {checkpoint_path}")
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
        if 'metrics' in checkpoint:
            print(f"Checkpoint metrics: {checkpoint['metrics']}")
        
        # Image transforms
        self.transform = get_val_transforms(self.config)
    
    @torch.no_grad()
    def generate_caption(
        self,
        image_path: str,
        max_length: int = 50,
        temperature: float = 1.0,
        num_captions: int = 1,
    ) -> list:
        """
        Generate caption for image.
        
        Args:
            image_path: Path to image
            max_length: Maximum caption length
            temperature: Sampling temperature
            num_captions: Number of captions to generate
            
        Returns:
            List of generated captions
        """
        # Load and preprocess image
        image = Image.open(image_path).convert('RGB')
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        # Repeat for multiple captions
        if num_captions > 1:
            image_tensor = image_tensor.repeat(num_captions, 1, 1, 1)
        
        # Generate captions
        generated, alphas = self.model.generate_caption(
            image_tensor,
            max_length=max_length,
            start_token=self.vocabulary.start_idx,
            end_token=self.vocabulary.end_idx,
            temperature=temperature,
        )
        
        # Decode captions
        captions = []
        for i in range(num_captions):
            words = self.vocabulary.decode(
                generated[i].cpu().tolist(),
                skip_special_tokens=True,
            )
            caption = ' '.join(words)
            captions.append(caption)
        
        return captions, alphas
    
    def visualize_attention(
        self,
        image_path: str,
        caption: str,
        attention_weights: torch.Tensor,
        save_path: str = None,
    ):
        """
        Visualize attention weights.
        
        Args:
            image_path: Path to image
            caption: Generated caption
            attention_weights: Attention weights (seq_len, num_pixels)
            save_path: Path to save visualization
        """
        # Load image
        image = Image.open(image_path).convert('RGB')
        image_np = np.array(image)
        
        # Get attention for each word
        words = caption.split()
        attention = attention_weights.cpu().numpy()
        
        # Reshape attention to spatial dimensions (14x14)
        spatial_size = int(np.sqrt(attention.shape[1]))
        
        # Create subplot for each word
        n_words = min(len(words), 8)  # Limit to 8 words
        fig, axes = plt.subplots(2, (n_words + 1) // 2, figsize=(15, 6))
        axes = axes.flatten()
        
        for idx, word in enumerate(words[:n_words]):
            # Get attention for this word
            att = attention[idx].reshape(spatial_size, spatial_size)
            
            # Resize attention to image size
            att_resized = np.array(Image.fromarray(att).resize(
                image.size, resample=Image.BILINEAR
            ))
            
            # Normalize
            att_resized = (att_resized - att_resized.min()) / (att_resized.max() - att_resized.min() + 1e-8)
            
            # Plot
            axes[idx].imshow(image_np)
            axes[idx].imshow(att_resized, alpha=0.6, cmap='jet')
            axes[idx].set_title(word)
            axes[idx].axis('off')
        
        # Hide unused subplots
        for idx in range(n_words, len(axes)):
            axes[idx].axis('off')
        
        plt.suptitle(f"Caption: {caption}")
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()


def main(args):
    """Main inference function."""
    # Initialize generator
    generator = CaptionGenerator(
        checkpoint_path=args.checkpoint,
        vocab_path=args.vocab,
        config_path=args.config,
        device=args.device,
    )
    
    # Process single image or directory
    if Path(args.image).is_file():
        # Single image
        print(f"\nGenerating caption for: {args.image}")
        
        captions, alphas = generator.generate_caption(
            args.image,
            max_length=args.max_length,
            temperature=args.temperature,
            num_captions=args.num_captions,
        )
        
        print("\nGenerated captions:")
        for i, caption in enumerate(captions):
            print(f"  {i + 1}. {caption}")
        
        # Visualize attention if requested
        if args.visualize_attention and alphas is not None:
            save_path = args.output if args.output else None
            generator.visualize_attention(
                args.image,
                captions[0],
                alphas[0],
                save_path=save_path,
            )
    
    elif Path(args.image).is_dir():
        # Directory of images
        image_dir = Path(args.image)
        image_files = list(image_dir.glob('*.jpg')) + list(image_dir.glob('*.png'))
        
        print(f"\nProcessing {len(image_files)} images from {args.image}")
        
        results = []
        for image_path in image_files:
            captions, _ = generator.generate_caption(
                str(image_path),
                max_length=args.max_length,
                temperature=args.temperature,
                num_captions=1,
            )
            
            results.append({
                'image': image_path.name,
                'caption': captions[0],
            })
            
            print(f"  {image_path.name}: {captions[0]}")
        
        # Save results if output specified
        if args.output:
            import pandas as pd
            df = pd.DataFrame(results)
            df.to_csv(args.output, index=False)
            print(f"\nSaved results to {args.output}")
    
    else:
        print(f"Error: {args.image} is not a valid file or directory")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate captions for images")
    
    # Model
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--vocab', type=str, required=True, help='Path to vocabulary')
    parser.add_argument('--config', type=str, help='Path to config file')
    
    # Input
    parser.add_argument('--image', type=str, required=True, help='Path to image or directory')
    
    # Generation
    parser.add_argument('--max-length', type=int, default=50, help='Maximum caption length')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--num-captions', type=int, default=1, help='Number of captions to generate')
    
    # Visualization
    parser.add_argument('--visualize-attention', action='store_true', help='Visualize attention')
    parser.add_argument('--output', type=str, help='Output path for visualization or results')
    
    # Device
    parser.add_argument('--device', type=str, default='cuda', help='Device to use')
    
    args = parser.parse_args()
    
    main(args)