# models/attention.py
import torch
import torch.nn as nn
import torch.nn.functional as F


class BahdanauAttention(nn.Module):
    """Bahdanau (additive) attention mechanism."""
    
    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        attention_dim: int,
    ):
        """
        Initialize attention.
        
        Args:
            encoder_dim: Dimension of encoder features
            decoder_dim: Dimension of decoder hidden state
            attention_dim: Dimension of attention space
        """
        super().__init__()
        
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.attention_dim = attention_dim
        
        # Linear layers for attention
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)
        
    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_hidden: torch.Tensor,
    ) -> tuple:
        """
        Forward pass.
        
        Args:
            encoder_out: Encoder features of shape (batch_size, num_pixels, encoder_dim)
            decoder_hidden: Decoder hidden state of shape (batch_size, decoder_dim)
            
        Returns:
            context: Context vector of shape (batch_size, encoder_dim)
            attention_weights: Attention weights of shape (batch_size, num_pixels)
        """
        # Project encoder features: (batch_size, num_pixels, attention_dim)
        att1 = self.encoder_att(encoder_out)
        
        # Project decoder hidden state: (batch_size, attention_dim)
        att2 = self.decoder_att(decoder_hidden)
        
        # Add and apply tanh: (batch_size, num_pixels, attention_dim)
        att = torch.tanh(att1 + att2.unsqueeze(1))
        
        # Calculate attention scores: (batch_size, num_pixels)
        attention_scores = self.full_att(att).squeeze(2)
        
        # Softmax to get attention weights
        attention_weights = F.softmax(attention_scores, dim=1)
        
        # Calculate context vector: (batch_size, encoder_dim)
        context = (encoder_out * attention_weights.unsqueeze(2)).sum(dim=1)
        
        return context, attention_weights