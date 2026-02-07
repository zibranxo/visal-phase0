# models/captioning_model.py
import torch
import torch.nn as nn
from models.encoder import EfficientNetEncoder
from models.decoder import LSTMDecoder


class ImageCaptioningModel(nn.Module):
    """Complete image captioning model."""
    
    def __init__(
        self,
        vocab_size: int,
        encoder_config,
        decoder_config,
    ):
        """
        Initialize model.
        
        Args:
            vocab_size: Size of vocabulary
            encoder_config: Encoder configuration
            decoder_config: Decoder configuration
        """
        super().__init__()
        
        # Encoder
        self.encoder = EfficientNetEncoder(
            pretrained=encoder_config.pretrained,
            frozen_blocks=encoder_config.frozen_blocks,
            dropout=encoder_config.dropout,
        )
        
        # Decoder
        self.decoder = LSTMDecoder(
            attention_dim=decoder_config.attention_dim,
            embed_dim=decoder_config.embed_dim,
            decoder_dim=decoder_config.hidden_dim,
            vocab_size=vocab_size,
            encoder_dim=self.encoder.get_feature_dim(),
            num_layers=decoder_config.num_layers,
            dropout=decoder_config.dropout,
            recurrent_dropout=decoder_config.recurrent_dropout,
        )
    
    def forward(self, images, captions, caption_lengths):
        """
        Forward pass.
        
        Args:
            images: Images of shape (batch_size, 3, H, W)
            captions: Captions of shape (batch_size, max_length)
            caption_lengths: Caption lengths of shape (batch_size,)
            
        Returns:
            predictions: Predictions of shape (batch_size, max_length, vocab_size)
            alphas: Attention weights
        """
        # Encode
        encoder_out = self.encoder(images)  # (batch_size, encoder_dim, 14, 14)
        
        # Reshape for decoder: (batch_size, num_pixels, encoder_dim)
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(1)
        encoder_out = encoder_out.view(batch_size, encoder_dim, -1).permute(0, 2, 1)
        
        # Decode
        predictions, alphas = self.decoder(encoder_out, captions, caption_lengths)
        
        return predictions, alphas
    
    def generate_caption(
        self,
        images,
        max_length=50,
        start_token=1,
        end_token=2,
        temperature=1.0,
    ):
        """Generate captions for images."""
        # Encode
        encoder_out = self.encoder(images)
        
        # Reshape
        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(1)
        encoder_out = encoder_out.view(batch_size, encoder_dim, -1).permute(0, 2, 1)
        
        # Generate
        captions, alphas = self.decoder.sample(
            encoder_out,
            max_length=max_length,
            start_token=start_token,
            end_token=end_token,
            temperature=temperature,
        )
        
        return captions, alphas