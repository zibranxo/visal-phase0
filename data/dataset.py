# data/dataset.py
import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from typing import List, Dict, Tuple, Optional
import pandas as pd
from pathlib import Path


class CaptioningDataset(Dataset):
    """Dataset for image captioning."""
    
    def __init__(
        self,
        image_dir: str,
        captions_df: pd.DataFrame,
        vocabulary,
        transform=None,
        max_caption_length: int = 50,
    ):
        """
        Initialize dataset.
        
        Args:
            image_dir: Directory containing images
            captions_df: DataFrame with columns ['image', 'caption']
            vocabulary: Vocabulary object
            transform: Image transformations
            max_caption_length: Maximum caption length (truncate if longer)
        """
        self.image_dir = Path(image_dir)
        self.captions_df = captions_df
        self.vocabulary = vocabulary
        self.transform = transform
        self.max_caption_length = max_caption_length
        
        # Verify all images exist
        self._verify_images()
    
    def _verify_images(self):
        """Verify that all images exist."""
        missing_images = []
        for image_name in self.captions_df['image'].unique():
            image_path = self.image_dir / image_name
            if not image_path.exists():
                missing_images.append(image_name)
        
        if missing_images:
            print(f"Warning: {len(missing_images)} images not found")
            # Remove missing images from dataset
            self.captions_df = self.captions_df[
                ~self.captions_df['image'].isin(missing_images)
            ]
    
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.captions_df)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get item by index.
        
        Returns:
            Dictionary containing:
                - image: Tensor of shape (3, H, W)
                - caption: Tensor of shape (max_length,)
                - caption_length: Actual caption length (before padding)
        """
        row = self.captions_df.iloc[idx]
        image_name = row['image']
        caption = row['caption']
        
        # Load image
        image_path = self.image_dir / image_name
        image = Image.open(image_path).convert('RGB')
        
        if self.transform is not None:
            image = self.transform(image)
        
        # Tokenize caption (assuming it's already tokenized or is a string)
        if isinstance(caption, str):
            # Simple whitespace tokenization
            tokens = caption.lower().split()
        else:
            tokens = caption
        
        # Encode caption
        caption_indices = self.vocabulary.encode(tokens, add_special_tokens=True)
        
        # Truncate if too long
        if len(caption_indices) > self.max_caption_length:
            caption_indices = caption_indices[:self.max_caption_length]
            # Ensure END token is at the end
            caption_indices[-1] = self.vocabulary.end_idx
        
        # Store original length
        caption_length = len(caption_indices)
        
        # Pad caption to max_caption_length
        caption_padded = caption_indices + [self.vocabulary.pad_idx] * (
            self.max_caption_length - len(caption_indices)
        )
        
        return {
            'image': image,
            'caption': torch.LongTensor(caption_padded),
            'caption_length': caption_length,
        }


def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for DataLoader.
    
    Args:
        batch: List of samples from dataset
        
    Returns:
        Batched dictionary
    """
    images = torch.stack([item['image'] for item in batch])
    captions = torch.stack([item['caption'] for item in batch])
    caption_lengths = torch.LongTensor([item['caption_length'] for item in batch])
    
    return {
        'images': images,
        'captions': captions,
        'caption_lengths': caption_lengths,
    }


def load_flickr_dataset(
    captions_file: str,
    image_dir: str,
    vocabulary,
    transform=None,
    max_caption_length: int = 50,
    split: str = 'train',
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> CaptioningDataset:
    """
    Load Flickr dataset.
    
    Args:
        captions_file: Path to captions file (format: "image,caption" per line)
        image_dir: Directory containing images
        vocabulary: Vocabulary object
        transform: Image transformations
        max_caption_length: Maximum caption length
        split: 'train', 'val', or 'test'
        train_ratio: Ratio of training data
        val_ratio: Ratio of validation data
        seed: Random seed for splitting
        
    Returns:
        CaptioningDataset
    """
    # Load captions
    df = pd.read_csv(captions_file)
    
    # Ensure correct column names
    if 'image' not in df.columns or 'caption' not in df.columns:
        # Try to infer from first two columns
        df.columns = ['image', 'caption'] + list(df.columns[2:])
    
    # Split by images (not by captions) to avoid data leakage
    unique_images = df['image'].unique()
    
    # Shuffle images
    import numpy as np
    np.random.seed(seed)
    np.random.shuffle(unique_images)
    
    # Split indices
    n_images = len(unique_images)
    n_train = int(n_images * train_ratio)
    n_val = int(n_images * val_ratio)
    
    train_images = unique_images[:n_train]
    val_images = unique_images[n_train:n_train + n_val]
    test_images = unique_images[n_train + n_val:]
    
    # Filter dataframe by split
    if split == 'train':
        df_split = df[df['image'].isin(train_images)]
    elif split == 'val':
        df_split = df[df['image'].isin(val_images)]
    elif split == 'test':
        df_split = df[df['image'].isin(test_images)]
    else:
        raise ValueError(f"Invalid split: {split}")
    
    print(f"{split.upper()} split: {len(df_split)} captions from {len(df_split['image'].unique())} images")
    
    return CaptioningDataset(
        image_dir=image_dir,
        captions_df=df_split.reset_index(drop=True),
        vocabulary=vocabulary,
        transform=transform,
        max_caption_length=max_caption_length,
    )