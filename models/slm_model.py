"""
BookMind — Decoder-Only Causal Transformer (SLM) Architecture
Built from scratch with PyTorch for local training on Apple Silicon M2.
Features:
- Causal Multi-Head Self-Attention with scaled dot-product attention
- Pre-LayerNorm residual blocks
- Feed-Forward network with GELU activation
- Tied token embeddings and output projection (lm_head)
- Full support for Apple MPS with CPU fallback
"""

import math
from dataclasses import asdict, dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SLMConfig:
    """Hyperparameters for BookMind-SLM-Tiny."""
    vocab_size: int = 2048
    max_seq_len: int = 256
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    d_ff: int = 768
    dropout: float = 0.1
    tie_weights: bool = True
    pad_token_id: int = 0
    eos_token_id: int = 3


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Self-Attention using optimized scaled dot-product attention."""

    def __init__(self, config: SLMConfig):
        super().__init__()
        assert config.d_model % config.n_head == 0, "d_model must be divisible by n_head"
        self.d_model = config.d_model
        self.n_head = config.n_head
        self.head_dim = config.d_model // config.n_head

        # Key, Query, Value projections in a single linear layer
        self.qkv_proj = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.attn_dropout = config.dropout
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.size()

        # Compute Q, K, V
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)

        # Reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # Causal scaled dot-product attention
        dropout_p = self.attn_dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=dropout_p,
            is_causal=True,
        )

        # Re-assemble heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.out_proj(y))


class FeedForward(nn.Module):
    """Two-layer MLP with GELU non-linearity and residual dropout."""

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Linear(config.d_ff, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Single Transformer Decoder Block with Pre-LayerNorm residual connections."""

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.d_model)
        self.ffn = FeedForward(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-LN residuals: x + Sublayer(LayerNorm(x))
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class BookMindTransformer(nn.Module):
    """
    BookMind Small Language Model (SLM).
    Compact decoder-only causal Transformer with tied token embeddings.
    """

    def __init__(self, config: SLMConfig):
        super().__init__()
        self.config = config

        # Token and Positional Embeddings
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_embeddings = nn.Embedding(config.max_seq_len, config.d_model)
        self.drop = nn.Dropout(config.dropout)

        # Transformer Decoder Stack
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.d_model)

        # Language Model Output Head
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: share embedding and output projection matrix
        if config.tie_weights:
            self.lm_head.weight = self.tok_embeddings.weight

        # Initialize all weights randomly according to standard scaled normal
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        """Randomly initializes weights using Gaussian distribution."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)

    def get_num_params(self, exclude_embeddings: bool = False) -> int:
        """Returns total parameter count of the model."""
        total = sum(p.numel() for p in self.parameters())
        if exclude_embeddings:
            total -= self.tok_embeddings.weight.numel()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass. Computes causal logits and cross-entropy loss if targets provided.
        """
        device = input_ids.device
        B, T = input_ids.size()
        assert T <= self.config.max_seq_len, f"Sequence length {T} exceeds max_seq_len {self.config.max_seq_len}"

        # Positions tensor: [0, 1, ..., T-1]
        positions = torch.arange(0, T, dtype=torch.long, device=device)

        # Embeddings: Token + Positional
        tok_emb = self.tok_embeddings(input_ids)
        pos_emb = self.pos_embeddings(positions)
        x = self.drop(tok_emb + pos_emb)

        # Pass through Transformer blocks
        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Shifted causal cross-entropy loss
            loss = F.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=self.config.pad_token_id,
            )

        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        eos_token_id: Optional[int] = None,
        repetition_penalty: float = 1.0,
    ) -> torch.Tensor:
        """
        Autoregressive text generation with temperature, top-k filtering, and repetition penalty.
        """
        eos_id = eos_token_id if eos_token_id is not None else self.config.eos_token_id

        for _ in range(max_new_tokens):
            # Crop to context window if needed
            idx_cond = input_ids if input_ids.size(1) <= self.config.max_seq_len else input_ids[:, -self.config.max_seq_len:]
            logits, _ = self(idx_cond)
            # Take logits at the final timestep
            next_logits = logits[:, -1, :].clone()

            # Apply repetition penalty to already-generated tokens
            if repetition_penalty > 1.0:
                for b in range(input_ids.size(0)):
                    prev_tokens = torch.unique(input_ids[b])
                    for t in prev_tokens:
                        if next_logits[b, t] > 0:
                            next_logits[b, t] /= repetition_penalty
                        else:
                            next_logits[b, t] *= repetition_penalty

            next_logits = next_logits / max(temperature, 1e-5)

            # Optional top-k sampling
            if top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = -float("Inf")

            probs = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat((input_ids, next_token), dim=1)
            if next_token.item() == eos_id:
                break

        return input_ids
