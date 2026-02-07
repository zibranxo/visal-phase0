# utils/visualization.py
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import torchvision.transforms as T


class AttentionVisualizer:
    """Visualize attention weights on images."""
    
    def __init__(
        self,
        figsize: Tuple[int, int] = (15, 10),
        cmap: str = 'jet',
        alpha: float = 0.6,
    ):
        """
        Initialize visualizer.
        
        Args:
            figsize: Figure size for plots
            cmap: Colormap for attention heatmap
            alpha: Alpha blending for attention overlay
        """
        self.figsize = figsize
        self.cmap = cmap
        self.alpha = alpha
        
        # Set style
        sns.set_style("whitegrid")
    
    def visualize_single_attention(
        self,
        image: np.ndarray,
        attention: np.ndarray,
        word: str,
        ax=None,
        show_colorbar: bool = False,
    ):
        """
        Visualize attention for a single word.
        
        Args:
            image: Image array (H, W, 3)
            attention: Attention weights (spatial_h, spatial_w)
            word: Word corresponding to this attention
            ax: Matplotlib axis (if None, creates new figure)
            show_colorbar: Whether to show colorbar
        """
        if ax is None:
            fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        
        # Resize attention to match image size
        h, w = image.shape[:2]
        attention_resized = np.array(
            Image.fromarray(attention).resize((w, h), resample=Image.BILINEAR)
        )
        
        # Normalize attention
        att_min, att_max = attention_resized.min(), attention_resized.max()
        if att_max > att_min:
            attention_resized = (attention_resized - att_min) / (att_max - att_min)
        
        # Display image
        ax.imshow(image)
        
        # Overlay attention
        im = ax.imshow(attention_resized, cmap=self.cmap, alpha=self.alpha)
        
        # Set title
        ax.set_title(word, fontsize=14, fontweight='bold')
        ax.axis('off')
        
        # Add colorbar if requested
        if show_colorbar:
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        return ax
    
    def visualize_caption_attention(
        self,
        image_path: str,
        caption: str,
        attention_weights: torch.Tensor,
        save_path: Optional[str] = None,
        max_words: int = 12,
        denormalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        """
        Visualize attention for entire caption.
        
        Args:
            image_path: Path to image file
            caption: Generated caption
            attention_weights: Attention weights (seq_len, num_pixels)
            save_path: Path to save visualization
            max_words: Maximum number of words to visualize
            denormalize: Whether to denormalize image
            mean: Mean for denormalization
            std: Std for denormalization
        """
        # Load image
        if isinstance(image_path, str):
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
        else:
            # Assume it's already a numpy array or tensor
            if isinstance(image_path, torch.Tensor):
                image_np = image_path.cpu().numpy()
                if denormalize:
                    # Denormalize
                    mean = np.array(mean).reshape(3, 1, 1)
                    std = np.array(std).reshape(3, 1, 1)
                    image_np = image_np * std + mean
                    image_np = np.clip(image_np, 0, 1)
                
                # Convert from CHW to HWC
                if image_np.shape[0] == 3:
                    image_np = np.transpose(image_np, (1, 2, 0))
                
                # Scale to 0-255
                image_np = (image_np * 255).astype(np.uint8)
            else:
                image_np = image_path
        
        # Parse caption
        words = caption.split()
        n_words = min(len(words), max_words)
        
        # Get attention
        attention = attention_weights.cpu().numpy()
        
        # Determine spatial dimensions
        num_pixels = attention.shape[1]
        spatial_size = int(np.sqrt(num_pixels))
        
        # Create subplots
        n_cols = 4
        n_rows = (n_words + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=self.figsize)
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        # Visualize each word
        for idx in range(n_words):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            # Get attention for this word
            att = attention[idx].reshape(spatial_size, spatial_size)
            
            # Visualize
            self.visualize_single_attention(
                image_np,
                att,
                words[idx],
                ax=ax,
            )
        
        # Hide unused subplots
        for idx in range(n_words, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        # Add overall title
        fig.suptitle(
            f'Caption: "{caption}"',
            fontsize=16,
            fontweight='bold',
            y=0.98,
        )
        
        plt.tight_layout(rect=[0, 0.03, 1, 0.96])
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def visualize_attention_grid(
        self,
        image: np.ndarray,
        attention_weights: np.ndarray,
        words: List[str],
        save_path: Optional[str] = None,
    ):
        """
        Visualize attention as a grid of heatmaps.
        
        Args:
            image: Image array (H, W, 3)
            attention_weights: Attention weights (seq_len, spatial_h, spatial_w)
            words: List of words
            save_path: Path to save visualization
        """
        n_words = len(words)
        
        # Create figure with gridspec for better control
        fig = plt.figure(figsize=(self.figsize[0], self.figsize[1] * 0.8))
        
        # Original image
        ax_img = plt.subplot(2, n_words, range(1, n_words + 1))
        ax_img.imshow(image)
        ax_img.set_title("Original Image", fontsize=14, fontweight='bold')
        ax_img.axis('off')
        
        # Attention heatmaps
        for idx, word in enumerate(words):
            ax = plt.subplot(2, n_words, n_words + idx + 1)
            
            # Get attention
            att = attention_weights[idx]
            
            # Resize to image size
            h, w = image.shape[:2]
            att_resized = np.array(
                Image.fromarray(att).resize((w, h), resample=Image.BILINEAR)
            )
            
            # Normalize
            att_min, att_max = att_resized.min(), att_resized.max()
            if att_max > att_min:
                att_resized = (att_resized - att_min) / (att_max - att_min)
            
            # Show heatmap
            im = ax.imshow(att_resized, cmap=self.cmap)
            ax.set_title(word, fontsize=12)
            ax.axis('off')
            
            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved grid visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()


class TrainingVisualizer:
    """Visualize training metrics and progress."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize visualizer.
        
        Args:
            figsize: Figure size for plots
        """
        self.figsize = figsize
        sns.set_style("whitegrid")
    
    def plot_training_curves(
        self,
        train_losses: List[float],
        val_losses: List[float],
        train_metrics: Dict[str, List[float]],
        val_metrics: Dict[str, List[float]],
        save_path: Optional[str] = None,
    ):
        """
        Plot training curves.
        
        Args:
            train_losses: List of training losses per epoch
            val_losses: List of validation losses per epoch
            train_metrics: Dictionary of training metrics
            val_metrics: Dictionary of validation metrics
            save_path: Path to save plot
        """
        # Determine number of subplots
        n_metrics = len(train_metrics) + 1  # +1 for loss
        n_cols = 2
        n_rows = (n_metrics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=self.figsize)
        axes = axes.flatten()
        
        epochs = range(1, len(train_losses) + 1)
        
        # Plot loss
        ax = axes[0]
        ax.plot(epochs, train_losses, 'b-', label='Train', linewidth=2)
        ax.plot(epochs, val_losses, 'r-', label='Validation', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title('Training & Validation Loss', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot other metrics
        for idx, (metric_name, train_values) in enumerate(train_metrics.items(), 1):
            if idx >= len(axes):
                break
            
            ax = axes[idx]
            val_values = val_metrics.get(metric_name, [])
            
            ax.plot(epochs[:len(train_values)], train_values, 'b-', label='Train', linewidth=2)
            if val_values:
                ax.plot(epochs[:len(val_values)], val_values, 'r-', label='Validation', linewidth=2)
            
            ax.set_xlabel('Epoch', fontsize=12)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(metric_name, fontsize=14, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for idx in range(n_metrics, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved training curves to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_learning_rates(
        self,
        lr_history: Dict[str, List[float]],
        save_path: Optional[str] = None,
    ):
        """
        Plot learning rate schedule.
        
        Args:
            lr_history: Dictionary mapping param group name to LR history
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        for name, lrs in lr_history.items():
            epochs = range(1, len(lrs) + 1)
            ax.plot(epochs, lrs, label=name, linewidth=2, marker='o', markersize=4)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Learning Rate', fontsize=12)
        ax.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved LR schedule to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_gradient_norms(
        self,
        grad_norms: List[float],
        clip_value: Optional[float] = None,
        save_path: Optional[str] = None,
    ):
        """
        Plot gradient norms over training.
        
        Args:
            grad_norms: List of gradient norms
            clip_value: Gradient clipping value (to show threshold)
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        steps = range(1, len(grad_norms) + 1)
        ax.plot(steps, grad_norms, 'b-', alpha=0.6, linewidth=1)
        
        # Plot moving average
        window_size = min(100, len(grad_norms) // 10)
        if window_size > 1:
            moving_avg = np.convolve(
                grad_norms,
                np.ones(window_size) / window_size,
                mode='valid'
            )
            ax.plot(
                range(window_size, len(grad_norms) + 1),
                moving_avg,
                'r-',
                linewidth=2,
                label='Moving Average'
            )
        
        # Plot clipping threshold
        if clip_value is not None:
            ax.axhline(
                y=clip_value,
                color='g',
                linestyle='--',
                linewidth=2,
                label=f'Clip Value ({clip_value})'
            )
        
        ax.set_xlabel('Training Step', fontsize=12)
        ax.set_ylabel('Gradient Norm', fontsize=12)
        ax.set_title('Gradient Norms During Training', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved gradient norms to {save_path}")
        else:
            plt.show()
        
        plt.close()


class ComparisonVisualizer:
    """Visualize comparison between predicted and ground truth captions."""
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Initialize visualizer.
        
        Args:
            figsize: Figure size for plots
        """
        self.figsize = figsize
    
    def visualize_predictions(
        self,
        samples: List[Dict],
        save_path: Optional[str] = None,
        denormalize: bool = True,
        mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
        std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
    ):
        """
        Visualize predictions vs ground truth.
        
        Args:
            samples: List of dictionaries with 'image', 'prediction', 'reference'
            save_path: Path to save visualization
            denormalize: Whether to denormalize images
            mean: Mean for denormalization
            std: Std for denormalization
        """
        n_samples = len(samples)
        
        fig, axes = plt.subplots(n_samples, 1, figsize=(self.figsize[0], 4 * n_samples))
        
        if n_samples == 1:
            axes = [axes]
        
        for idx, sample in enumerate(samples):
            ax = axes[idx]
            
            # Get image
            image = sample['image']
            if isinstance(image, torch.Tensor):
                image = image.cpu().numpy()
                
                if denormalize:
                    # Denormalize
                    mean_arr = np.array(mean).reshape(3, 1, 1)
                    std_arr = np.array(std).reshape(3, 1, 1)
                    image = image * std_arr + mean_arr
                    image = np.clip(image, 0, 1)
                
                # Convert from CHW to HWC
                if image.shape[0] == 3:
                    image = np.transpose(image, (1, 2, 0))
            
            # Display image
            ax.imshow(image)
            ax.axis('off')
            
            # Add captions as text
            prediction = sample['prediction']
            reference = sample['reference']
            
            # Create text box
            text = f"Ground Truth: {reference}\n\nPrediction: {prediction}"
            
            # Add text below image
            ax.text(
                0.5, -0.1,
                text,
                transform=ax.transAxes,
                fontsize=12,
                verticalalignment='top',
                horizontalalignment='center',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                wrap=True,
            )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved predictions visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def create_comparison_grid(
        self,
        images: List[np.ndarray],
        predictions: List[str],
        references: List[str],
        scores: Optional[List[float]] = None,
        save_path: Optional[str] = None,
        n_cols: int = 3,
    ):
        """
        Create a grid comparing multiple predictions.
        
        Args:
            images: List of image arrays
            predictions: List of predicted captions
            references: List of reference captions
            scores: Optional list of scores (e.g., BLEU)
            save_path: Path to save visualization
            n_cols: Number of columns in grid
        """
        n_samples = len(images)
        n_rows = (n_samples + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 6))
        
        if n_rows == 1:
            axes = axes.reshape(1, -1)
        
        for idx in range(n_samples):
            row = idx // n_cols
            col = idx % n_cols
            ax = axes[row, col]
            
            # Display image
            ax.imshow(images[idx])
            ax.axis('off')
            
            # Create caption text
            ref_text = f"GT: {references[idx]}"
            pred_text = f"Pred: {predictions[idx]}"
            
            if scores is not None:
                score_text = f"Score: {scores[idx]:.3f}"
                caption_text = f"{ref_text}\n\n{pred_text}\n\n{score_text}"
            else:
                caption_text = f"{ref_text}\n\n{pred_text}"
            
            # Add text
            ax.set_title(
                caption_text,
                fontsize=10,
                wrap=True,
                verticalalignment='top',
            )
        
        # Hide unused subplots
        for idx in range(n_samples, n_rows * n_cols):
            row = idx // n_cols
            col = idx % n_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved comparison grid to {save_path}")
        else:
            plt.show()
        
        plt.close()


class MetricsVisualizer:
    """Visualize evaluation metrics."""
    
    def __init__(self):
        """Initialize visualizer."""
        sns.set_style("whitegrid")
    
    def plot_bleu_scores(
        self,
        bleu_scores: Dict[str, List[float]],
        epochs: List[int],
        save_path: Optional[str] = None,
    ):
        """
        Plot BLEU scores over epochs.
        
        Args:
            bleu_scores: Dictionary mapping BLEU-n to list of scores
            epochs: List of epoch numbers
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Sort BLEU scores
        bleu_keys = sorted(bleu_scores.keys())
        
        for bleu_n in bleu_keys:
            scores = bleu_scores[bleu_n]
            ax.plot(epochs[:len(scores)], scores, marker='o', linewidth=2, label=bleu_n)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('BLEU Score', fontsize=12)
        ax.set_title('BLEU Scores Over Training', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved BLEU scores plot to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def plot_metric_comparison(
        self,
        metrics: Dict[str, float],
        save_path: Optional[str] = None,
    ):
        """
        Create bar plot comparing different metrics.
        
        Args:
            metrics: Dictionary of metric names to values
            save_path: Path to save plot
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metric_names = list(metrics.keys())
        metric_values = list(metrics.values())
        
        colors = sns.color_palette("husl", len(metric_names))
        bars = ax.bar(metric_names, metric_values, color=colors)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.,
                height,
                f'{height:.3f}',
                ha='center',
                va='bottom',
                fontsize=10,
            )
        
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Evaluation Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(metric_values) * 1.1)
        plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved metrics comparison to {save_path}")
        else:
            plt.show()
        
        plt.close()


def denormalize_image(
    image_tensor: torch.Tensor,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """
    Denormalize image tensor to numpy array.
    
    Args:
        image_tensor: Normalized image tensor (C, H, W)
        mean: Mean used for normalization
        std: Std used for normalization
        
    Returns:
        Denormalized image as numpy array (H, W, C) in range [0, 255]
    """
    # Convert to numpy
    image = image_tensor.cpu().numpy()
    
    # Denormalize
    mean = np.array(mean).reshape(3, 1, 1)
    std = np.array(std).reshape(3, 1, 1)
    image = image * std + mean
    image = np.clip(image, 0, 1)
    
    # Convert from CHW to HWC
    if image.shape[0] == 3:
        image = np.transpose(image, (1, 2, 0))
    
    # Scale to 0-255
    image = (image * 255).astype(np.uint8)
    
    return image


def create_attention_animation(
    image_path: str,
    caption: str,
    attention_weights: torch.Tensor,
    save_path: str,
    fps: int = 2,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225),
):
    """
    Create animation showing attention over caption generation.
    
    Args:
        image_path: Path to image
        caption: Generated caption
        attention_weights: Attention weights (seq_len, num_pixels)
        save_path: Path to save animation (should end in .gif or .mp4)
        fps: Frames per second
        mean: Mean for denormalization
        std: Std for denormalization
    """
    try:
        import imageio
    except ImportError:
        print("imageio not installed. Install with: pip install imageio")
        return
    
    # Load image
    image = Image.open(image_path).convert('RGB')
    image_np = np.array(image)
    
    # Parse caption
    words = caption.split()
    
    # Get attention
    attention = attention_weights.cpu().numpy()
    spatial_size = int(np.sqrt(attention.shape[1]))
    
    # Create frames
    frames = []
    
    for idx, word in enumerate(words):
        # Create figure
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Get attention for this word
        att = attention[idx].reshape(spatial_size, spatial_size)
        
        # Resize to image size
        h, w = image_np.shape[:2]
        att_resized = np.array(
            Image.fromarray(att).resize((w, h), resample=Image.BILINEAR)
        )
        
        # Normalize
        att_min, att_max = att_resized.min(), att_resized.max()
        if att_max > att_min:
            att_resized = (att_resized - att_min) / (att_max - att_min)
        
        # Display
        ax.imshow(image_np)
        ax.imshow(att_resized, cmap='jet', alpha=0.6)
        
        # Add caption with current word highlighted
        caption_parts = []
        for i, w in enumerate(words):
            if i < idx:
                caption_parts.append(w)
            elif i == idx:
                caption_parts.append(f"[{w}]")
            else:
                caption_parts.append("_")
        
        ax.set_title(
            ' '.join(caption_parts),
            fontsize=14,
            fontweight='bold',
        )
        ax.axis('off')
        
        plt.tight_layout()
        
        # Convert to image
        fig.canvas.draw()
        frame = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        frame = frame.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        frames.append(frame)
        
        plt.close(fig)
    
    # Save animation
    if save_path.endswith('.gif'):
        imageio.mimsave(save_path, frames, fps=fps)
    elif save_path.endswith('.mp4'):
        imageio.mimsave(save_path, frames, fps=fps, codec='libx264')
    else:
        print(f"Unsupported format: {save_path}. Use .gif or .mp4")
        return
    
    print(f"Saved attention animation to {save_path}")


# Example usage functions
def visualize_training_progress(
    log_dir: str,
    save_dir: Optional[str] = None,
):
    """
    Load logs and create training visualizations.
    
    Args:
        log_dir: Directory containing training logs
        save_dir: Directory to save visualizations
    """
    # This is a placeholder - you would need to implement log parsing
    # based on your specific log format
    
    print("Training progress visualization - implement log parsing for your format")
    pass


if __name__ == "__main__":
    # Example usage
    print("Visualization utilities loaded successfully!")
    print("\nAvailable visualizers:")
    print("  - AttentionVisualizer: Visualize attention weights")
    print("  - TrainingVisualizer: Plot training curves and metrics")
    print("  - ComparisonVisualizer: Compare predictions vs ground truth")
    print("  - MetricsVisualizer: Visualize evaluation metrics")
    print("\nExample usage:")
    print("""
    from utils.visualization import AttentionVisualizer
    
    visualizer = AttentionVisualizer()
    visualizer.visualize_caption_attention(
        image_path='image.jpg',
        caption='a dog playing in the park',
        attention_weights=attention_tensor,
        save_path='attention_viz.png'
    )
    """)