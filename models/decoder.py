# models/decoder.py
import torch
import torch.nn as nn
from typing import Optional


class LSTMDecoder(nn.Module):
    """LSTM decoder with Bahdanau attention for image captioning."""
    
    def __init__(
        self,
        attention_dim: int,
        embed_dim: int,
        decoder_dim: int,
        vocab_size: int,
        encoder_dim: int,
        num_layers: int = 1,
        dropout: float = 0.3,
        recurrent_dropout: float = 0.2,
    ):
        """
        Initialize decoder.
        
        Args:
            attention_dim: Dimension of attention space
            embed_dim: Dimension of word embeddings
            decoder_dim: Dimension of decoder LSTM
            vocab_size: Size of vocabulary
            encoder_dim: Dimension of encoder features
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            recurrent_dropout: Recurrent dropout probability
        """
        super().__init__()
        
        self.attention_dim = attention_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size
        self.encoder_dim = encoder_dim
        self.num_layers = num_layers
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        
        # Attention
        from models.attention import BahdanauAttention
        self.attention = BahdanauAttention(encoder_dim, decoder_dim, attention_dim)
        
        # LSTM (input: embedding + context)
        self.lstm = nn.LSTM(
            input_size=embed_dim + encoder_dim,
            hidden_size=decoder_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=recurrent_dropout if num_layers > 1 else 0,
        )
        
        # Dropout layers
        self.dropout = nn.Dropout(dropout)
        self.embedding_dropout = nn.Dropout(dropout)
        
        # Output layers
        self.fc = nn.Linear(decoder_dim, vocab_size)
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights."""
        # Embedding
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        
        # Output layer
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)
    
    def init_hidden_state(self, encoder_out: torch.Tensor) -> tuple:
        """
        Initialize LSTM hidden state.
        
        Args:
            encoder_out: Encoder features of shape (batch_size, num_pixels, encoder_dim)
            
        Returns:
            h: Hidden state of shape (num_layers, batch_size, decoder_dim)
            c: Cell state of shape (num_layers, batch_size, decoder_dim)
        """
        batch_size = encoder_out.size(0)
        
        # Mean pool over spatial dimensions
        mean_encoder_out = encoder_out.mean(dim=1)  # (batch_size, encoder_dim)
        
        # Initialize with a learned transformation
        h = torch.zeros(self.num_layers, batch_size, self.decoder_dim).to(encoder_out.device)
        c = torch.zeros(self.num_layers, batch_size, self.decoder_dim).to(encoder_out.device)
        
        return h, c
    
    def forward(
        self,
        encoder_out: torch.Tensor,
        captions: torch.Tensor,
        caption_lengths: torch.Tensor,
    ) -> tuple:
        """
        Forward pass for training.
        
        Args:
            encoder_out: Encoder features of shape (batch_size, num_pixels, encoder_dim)
            captions: Caption indices of shape (batch_size, max_length)
            caption_lengths: Actual caption lengths of shape (batch_size,)
            
        Returns:
            predictions: Predictions of shape (batch_size, max_length, vocab_size)
            alphas: Attention weights of shape (batch_size, max_length, num_pixels)
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)
        max_length = captions.size(1)
        
        # Flatten encoder output: (batch_size, num_pixels, encoder_dim)
        encoder_out = encoder_out.view(batch_size, num_pixels, -1)
        
        # Embedding: (batch_size, max_length, embed_dim)
        embeddings = self.embedding(captions)
        embeddings = self.embedding_dropout(embeddings)
        
        # Initialize LSTM state
        h, c = self.init_hidden_state(encoder_out)
        
        # We won't decode at the <end> position
        decode_lengths = (caption_lengths - 1).tolist()
        
        # Tensors to store outputs
        predictions = torch.zeros(batch_size, max_length, self.vocab_size).to(encoder_out.device)
        alphas = torch.zeros(batch_size, max_length, num_pixels).to(encoder_out.device)
        
        # Decode
        for t in range(max(decode_lengths)):
            # Find batch indices where we still need to decode
            batch_size_t = sum([l > t for l in decode_lengths])
            
            # Attention
            context, alpha = self.attention(
                encoder_out[:batch_size_t],
                h[-1][:batch_size_t]  # Use last layer's hidden state
            )
            
            # LSTM input: concatenate embedding and context
            lstm_input = torch.cat([
                embeddings[:batch_size_t, t, :],
                context
            ], dim=1).unsqueeze(1)  # (batch_size_t, 1, embed_dim + encoder_dim)
            
            # LSTM step
            lstm_out, (h, c) = self.lstm(
                lstm_input,
                (h[:, :batch_size_t, :], c[:, :batch_size_t, :])
            )
            
            # Apply dropout
            lstm_out = self.dropout(lstm_out.squeeze(1))  # (batch_size_t, decoder_dim)
            
            # Predict
            preds = self.fc(lstm_out)  # (batch_size_t, vocab_size)
            
            # Store
            predictions[:batch_size_t, t, :] = preds
            alphas[:batch_size_t, t, :] = alpha
        
        return predictions, alphas
    
    def sample(
        self,
        encoder_out: torch.Tensor,
        max_length: int = 50,
        start_token: int = 1,
        end_token: int = 2,
        temperature: float = 1.0,
    ) -> tuple:
        """
        Sample captions (greedy decoding).
        
        Args:
            encoder_out: Encoder features of shape (batch_size, num_pixels, encoder_dim)
            max_length: Maximum caption length
            start_token: Start token index
            end_token: End token index
            temperature: Sampling temperature (1.0 = greedy)
            
        Returns:
            captions: Generated captions of shape (batch_size, max_length)
            alphas: Attention weights of shape (batch_size, max_length, num_pixels)
        """
        batch_size = encoder_out.size(0)
        num_pixels = encoder_out.size(1)
        
        # Flatten encoder output
        encoder_out = encoder_out.view(batch_size, num_pixels, -1)
        
        # Initialize LSTM state
        h, c = self.init_hidden_state(encoder_out)
        
        # Start with <START> token
        input_word = torch.LongTensor([start_token] * batch_size).to(encoder_out.device)
        
        # Storage
        captions = torch.zeros(batch_size, max_length, dtype=torch.long).to(encoder_out.device)
        alphas = torch.zeros(batch_size, max_length, num_pixels).to(encoder_out.device)
        
        # Track which sequences have finished
        finished = torch.zeros(batch_size, dtype=torch.bool).to(encoder_out.device)
        
        for t in range(max_length):
            # Embedding
            embeddings = self.embedding(input_word)  # (batch_size, embed_dim)
            
            # Attention
            context, alpha = self.attention(encoder_out, h[-1])
            
            # LSTM input
            lstm_input = torch.cat([embeddings, context], dim=1).unsqueeze(1)
            
            # LSTM step
            lstm_out, (h, c) = self.lstm(lstm_input, (h, c))
            lstm_out = lstm_out.squeeze(1)
            
            # Predict
            preds = self.fc(lstm_out)  # (batch_size, vocab_size)
            
            # Sample next word (greedy for temperature=1.0)
            if temperature == 1.0:
                predicted = preds.argmax(dim=1)
            else:
                preds = preds / temperature
                predicted = torch.multinomial(torch.softmax(preds, dim=1), 1).squeeze(1)
            
            # Store
            captions[:, t] = predicted
            alphas[:, t, :] = alpha
            
            # Check for end tokens
            finished = finished | (predicted == end_token)
            
            # If all sequences have finished, break
            if finished.all():
                break
            
            # Next input
            input_word = predicted
        
        return captions, alphas