import torch
from torch import nn
from torch.nn import Module, ModuleList
import torch.nn.functional as F

from einops import einsum, rearrange
from einops.layers.torch import EinMix as Mix, Rearrange

# helpers

def exists(v):
    pass

def default(v, d):
    pass

# start accumulating some types of compression networks

class ConvLinearCompress(Module):
    """
    used successfully in an old google brain paper, https://github.com/lucidrains/memory-efficient-attention-pytorch
    grouped convolutions so each head get its own parameters
    """

    def __init__(
        self,
        heads,
        dim_head,
        compress_window_size
    ):
        pass

    def forward(
        self,
        kv # Float['b h w n d']
    ):

        pass

# attention pool used by enformer, deepmind's genetic attention network

class AttentionPool(Module):
    def __init__(
        self,
        dim_head,
        compress_window_size
    ):
        pass

    def forward(
        self,
        kv
    ):

        pass

# mlp per head

class GroupedMLP(Module):
    def __init__(
        self,
        dim_head,
        compress_window_size,
        heads,
        expand_factor = 1.,
    ):
        pass

    def forward(
        self,
        kv
    ):
        pass

# single projection "mlp"

class SingleProjection(Module):
    def __init__(
        self,
        dim_head,
        compress_window_size,
        heads = 1
    ):
        pass

    def forward(
        self,
        kv
    ):
        pass

# simple transformer compressor, pull requested by Eric Pasewark

class SimpleMultiheadSelfAttention(Module):
    def __init__(self, dim, num_heads, dropout=0.0):
        pass

    def forward(self, x):
        pass

class SimpleTransformerFeedForward(Module):
    def __init__(self, dim, hidden_dim, dropout=0.0):
        """Two-layer feed-forward network with GELU activation."""
        pass

    def forward(self, x):
        pass

class SimpleTransformerLayer(Module):
    def __init__(self, dim, num_heads, ff_hidden_dim=None, dropout=0.0):
        """Single Transformer layer: RMSNorm + Multi-head attention + RMSNorm + FeedForward."""
        pass

    def forward(self, x):
        pass

class CompressTransformer(Module):
    def __init__(self, num_layers, dim, num_heads, ff_hidden_dim=None, dropout=0.0):
        """
        Stacked Transformer encoder layers.
        Args:
          num_layers: number of TransformerLayer to stack.
          dim: hidden dimension of the model (and input embeddings).
          num_heads: number of attention heads.
          ff_hidden_dim: hidden size of feed-forward network (defaults to 4*dim).
          dropout: dropout rate for attention weights and feed-forward (if any).
        """
        pass

    def forward(self, x):
        # x shape: [b, h, w, n, d]
        pass
