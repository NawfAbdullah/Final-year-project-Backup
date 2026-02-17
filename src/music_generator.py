"""Music generation model conditioned on dance features"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class DanceConditionEncoder(nn.Module):
    """Encodes dance motion features into a compact condition vector"""
    
    def __init__(self, feature_dim: int, hidden_dim: int = 256, condition_dim: int = 128):
        """
        Args:
            feature_dim: Dimension of input dance features
            hidden_dim: Hidden layer dimension
            condition_dim: Output condition dimension
        """
        super().__init__()
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        
        # Temporal encoder
        self.temporal_encoder = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        # Attention mechanism for temporal aggregation
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        # Condition projection
        self.condition_proj = nn.Linear(hidden_dim, condition_dim)
    
    def forward(self, dance_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode dance features to music conditioning.
        
        Args:
            dance_features: (batch_size, seq_len, feature_dim)
            
        Returns:
            Tuple of:
                - condition: (batch_size, condition_dim) - global condition
                - temporal_conditions: (batch_size, seq_len, condition_dim) - frame-wise conditions
        """
        # Encode each frame
        temporal_encoded = self.temporal_encoder(dance_features)  # (B, T, hidden_dim)
        
        # Apply attention to get global context
        attended, _ = self.attention(
            temporal_encoded, temporal_encoded, temporal_encoded
        )  # (B, T, hidden_dim)
        
        # Global condition (mean pooling)
        global_condition = torch.mean(attended, dim=1)  # (B, hidden_dim)
        condition = self.condition_proj(global_condition)  # (B, condition_dim)
        
        # Frame-wise conditions
        temporal_conditions = self.condition_proj(attended)  # (B, T, condition_dim)
        
        return condition, temporal_conditions


class MusicTransformer(nn.Module):
    """Transformer-based music generation model with dance conditioning"""
    
    def __init__(
        self,
        vocab_size: int = 128,
        embedding_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 4,
        num_heads: int = 8,
        condition_dim: int = 128,
        max_seq_len: int = 2048
    ):
        """
        Args:
            vocab_size: Size of music token vocabulary
            embedding_dim: Token embedding dimension
            hidden_dim: Transformer hidden dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            condition_dim: Dance condition dimension
            max_seq_len: Maximum sequence length
        """
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.condition_dim = condition_dim
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Condition projection to embedding space
        self.condition_proj = nn.Linear(condition_dim, embedding_dim)
        
        # Positional encoding
        self.register_buffer(
            'positional_encoding',
            self._create_positional_encoding(max_seq_len, embedding_dim)
        )
        
        # Transformer decoder
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
            dropout=0.1
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )
        
        # Output projection
        self.output_proj = nn.Linear(embedding_dim, vocab_size)
        
    def _create_positional_encoding(self, max_len: int, d_model: int) -> torch.Tensor:
        """Create positional encoding"""
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe.unsqueeze(0)
    
    def forward(
        self,
        token_ids: torch.Tensor,
        condition: torch.Tensor,
        temporal_conditions: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Generate music logits conditioned on dance.
        
        Args:
            token_ids: (batch_size, seq_len) - input music tokens
            condition: (batch_size, condition_dim) - global dance condition
            temporal_conditions: (batch_size, seq_len, condition_dim) - optional frame-wise conditions
            
        Returns:
            logits: (batch_size, seq_len, vocab_size)
        """
        batch_size, seq_len = token_ids.shape
        
        # Token embedding
        token_embeds = self.token_embedding(token_ids)  # (B, T, embed_dim)
        
        # Add positional encoding
        token_embeds = token_embeds + self.positional_encoding[:, :seq_len, :]
        
        # Create condition memory
        if temporal_conditions is not None:
            # Use temporal conditions as memory
            condition_memory = self.condition_proj(temporal_conditions)  # (B, T, embed_dim)
        else:
            # Broadcast global condition
            condition_embed = self.condition_proj(condition)  # (B, embed_dim)
            condition_memory = condition_embed.unsqueeze(1).expand(
                batch_size, seq_len, -1
            )  # (B, T, embed_dim)
        
        # Causal mask for autoregressive generation
        causal_mask = torch.triu(
            torch.ones(seq_len, seq_len, device=token_ids.device) * float('-inf'),
            diagonal=1
        )
        
        # Transformer forward pass
        output = self.transformer_decoder(
            token_embeds,
            condition_memory,
            tgt_mask=causal_mask
        )  # (B, T, embed_dim)
        
        # Output projection
        logits = self.output_proj(output)  # (B, T, vocab_size)
        
        return logits
    
    def generate(
        self,
        condition: torch.Tensor,
        temporal_conditions: Optional[torch.Tensor] = None,
        start_token: int = 0,
        max_length: int = 512,
        temperature: float = 1.0,
        top_k: int = 40,
        top_p: float = 0.95
    ) -> torch.Tensor:
        """
        Autoregressive music generation with improved sampling.
        
        Args:
            condition: (batch_size, condition_dim)
            temporal_conditions: (batch_size, seq_len, condition_dim)
            start_token: Starting token ID
            max_length: Maximum generation length
            temperature: Sampling temperature (>1 more random, <1 more deterministic)
            top_k: Top-k filtering (0 = disabled)
            top_p: Top-p (nucleus) filtering (0 = disabled)
            
        Returns:
            generated_tokens: (batch_size, max_length)
        """
        batch_size = condition.shape[0]
        device = condition.device
        
        generated_tokens = torch.full(
            (batch_size, max_length),
            start_token,
            dtype=torch.long,
            device=device
        )
        
        with torch.no_grad():
            for step in range(1, max_length):
                # Forward pass
                logits = self.forward(
                    generated_tokens[:, :step],
                    condition,
                    temporal_conditions[:, :step] if temporal_conditions is not None else None
                )
                
                # Get logits for next token (last position)
                next_token_logits = logits[:, -1, :]  # (batch_size, vocab_size)
                
                # Apply temperature scaling (before filtering)
                next_token_logits = next_token_logits / max(temperature, 0.1)
                
                # Top-k filtering
                if top_k > 0:
                    top_k_actual = min(top_k, next_token_logits.shape[-1])
                    top_k_values, top_k_indices = torch.topk(next_token_logits, top_k_actual, dim=-1)
                    # Mask out tokens that are not in top-k
                    mask = torch.full_like(next_token_logits, float('-inf'))
                    mask.scatter_(-1, top_k_indices, top_k_values)
                    next_token_logits = mask
                
                # Top-p (nucleus) filtering
                if top_p > 0 and top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
                    cumsum_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    # Find tokens to remove (those where cumsum exceeds top_p)
                    sorted_indices_to_remove = cumsum_probs > top_p
                    # Always keep at least one token
                    sorted_indices_to_remove[..., 0] = False
                    # Scatter removal mask back to original order
                    removal_mask = torch.zeros_like(next_token_logits, dtype=torch.bool)
                    removal_mask.scatter_(-1, sorted_indices, sorted_indices_to_remove)
                    next_token_logits[removal_mask] = float('-inf')
                
                # Convert logits to probabilities
                probs = torch.softmax(next_token_logits, dim=-1)
                
                # Handle NaN/Inf values that may result from filtering
                probs = torch.where(torch.isfinite(probs), probs, 0.0)
                # Re-normalize to sum to 1
                prob_sum = probs.sum(dim=-1, keepdim=True)
                prob_sum = torch.where(prob_sum > 0, prob_sum, 1.0)  # Avoid division by zero
                probs = probs / prob_sum
                
                # Sample next token
                try:
                    next_token = torch.multinomial(probs, num_samples=1)  # (batch_size, 1)
                    generated_tokens[:, step] = next_token.squeeze(-1)
                except RuntimeError:
                    # If sampling fails (e.g., all -inf), use argmax instead
                    next_token = torch.argmax(next_token_logits, dim=-1)
                    generated_tokens[:, step] = next_token
        
        return generated_tokens


class DanceToMusicModel(nn.Module):
    """Complete pipeline: dance features -> music generation"""
    
    def __init__(
        self,
        dance_feature_dim: int,
        vocab_size: int = 128,
        condition_dim: int = 128,
        **music_transformer_kwargs
    ):
        """
        Args:
            dance_feature_dim: Dimension of dance features
            vocab_size: Size of music token vocabulary
            condition_dim: Dance condition embedding dimension
            **music_transformer_kwargs: Additional args for MusicTransformer
        """
        super().__init__()
        
        self.dance_encoder = DanceConditionEncoder(
            feature_dim=dance_feature_dim,
            condition_dim=condition_dim
        )
        
        self.music_generator = MusicTransformer(
            vocab_size=vocab_size,
            condition_dim=condition_dim,
            **music_transformer_kwargs
        )
    
    def forward(
        self,
        dance_features: torch.Tensor,
        music_tokens: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            dance_features: (batch_size, seq_len, feature_dim)
            music_tokens: (batch_size, music_seq_len)
            
        Returns:
            logits: (batch_size, music_seq_len, vocab_size)
        """
        condition, temporal_conditions = self.dance_encoder(dance_features)
        logits = self.music_generator(music_tokens, condition, temporal_conditions)
        return logits
    
    def generate(
        self,
        dance_features: torch.Tensor,
        max_length: int = 512,
        temperature: float = 1.0,
        top_k: int = 40
    ) -> torch.Tensor:
        """Generate music from dance features"""
        condition, temporal_conditions = self.dance_encoder(dance_features)
        generated = self.music_generator.generate(
            condition,
            temporal_conditions,
            max_length=max_length,
            temperature=temperature,
            top_k=top_k
        )
        return generated
