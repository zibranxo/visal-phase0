# evaluation/evaluator.py
import torch
from tqdm import tqdm
from typing import Dict
from evaluation.metrics import compute_metrics


class Evaluator:
    """Evaluator for image captioning."""
    
    def __init__(self, model, vocabulary, device='cuda'):
        """
        Initialize evaluator.
        
        Args:
            model: Captioning model
            vocabulary: Vocabulary
            device: Device to use
        """
        self.model = model
        self.vocabulary = vocabulary
        self.device = device
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader,
        max_length: int = 50,
    ) -> Dict[str, float]:
        """
        Evaluate model on dataset.
        
        Args:
            dataloader: DataLoader
            max_length: Maximum caption length
            
        Returns:
            Dictionary of metrics
        """
        self.model.eval()
        
        all_predictions = []
        all_references = []
        
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            images = batch['images'].to(self.device)
            captions = batch['captions']  # Keep on CPU for processing
            
            # Generate captions
            generated, _ = self.model.generate_caption(
                images,
                max_length=max_length,
                start_token=self.vocabulary.start_idx,
                end_token=self.vocabulary.end_idx,
            )
            
            # Decode predictions and references
            for i in range(images.size(0)):
                # Decode prediction
                pred_words = self.vocabulary.decode(
                    generated[i].cpu().tolist(),
                    skip_special_tokens=True,
                )
                all_predictions.append(pred_words)
                
                # Decode reference (wrap in list since we typically have one reference per image in batch)
                ref_words = self.vocabulary.decode(
                    captions[i].tolist(),
                    skip_special_tokens=True,
                )
                all_references.append([ref_words])  # Wrap in list for BLEU computation
        
        # Compute metrics
        metrics = compute_metrics(all_predictions, all_references)
        
        return metrics
    
    @torch.no_grad()
    def generate_samples(
        self,
        dataloader,
        num_samples: int = 5,
        max_length: int = 50,
    ) -> list:
        """
        Generate sample captions for visualization.
        
        Args:
            dataloader: DataLoader
            num_samples: Number of samples to generate
            max_length: Maximum caption length
            
        Returns:
            List of dictionaries containing images, predictions, and references
        """
        self.model.eval()
        
        samples = []
        
        for batch in dataloader:
            if len(samples) >= num_samples:
                break
            
            images = batch['images'].to(self.device)
            captions = batch['captions']
            
            # Generate captions
            generated, alphas = self.model.generate_caption(
                images,
                max_length=max_length,
                start_token=self.vocabulary.start_idx,
                end_token=self.vocabulary.end_idx,
            )
            
            for i in range(min(images.size(0), num_samples - len(samples))):
                # Decode prediction
                pred_words = self.vocabulary.decode(
                    generated[i].cpu().tolist(),
                    skip_special_tokens=True,
                )
                pred_sentence = ' '.join(pred_words)
                
                # Decode reference
                ref_words = self.vocabulary.decode(
                    captions[i].tolist(),
                    skip_special_tokens=True,
                )
                ref_sentence = ' '.join(ref_words)
                
                samples.append({
                    'image': images[i].cpu(),
                    'prediction': pred_sentence,
                    'reference': ref_sentence,
                    'attention': alphas[i].cpu() if alphas is not None else None,
                })
        
        return samples