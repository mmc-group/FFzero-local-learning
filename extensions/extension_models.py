"""Residual and Transformer blocks with local readouts."""

import torch
from torch import nn
from torch.nn import functional as F
from core.simplex_training import apply_activation, make_simplex_etf


class ResidualBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        stride: int,
        activation: str,
    ) -> None:
        super().__init__()
        self.activation = activation
        self.conv1 = nn.Conv2d(
            input_channels, output_channels, 3, stride, 1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(output_channels)
        self.shortcut = (
            nn.Identity()
            if stride == 1 and input_channels == output_channels
            else nn.Sequential(
                nn.Conv2d(input_channels, output_channels, 1, stride, bias=False),
                nn.BatchNorm2d(output_channels),
            )
        )

    def forward_maps(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = apply_activation(self.bn1(self.conv1(values)), self.activation)
        preactivation = self.bn2(self.conv2(hidden)) + self.shortcut(values)
        return preactivation, apply_activation(preactivation, self.activation)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.forward_maps(values)[1]

class SmallVisionTransformerBlock(nn.Module):
    """Pre-norm ViT block exposing attention and MLP residual states."""

    def __init__(
        self,
        embedding_dimension: int,
        num_heads: int,
        mlp_ratio: float,
        activation: str,
        dropout: float,
    ) -> None:
        super().__init__()
        mlp_dimension = int(embedding_dimension * mlp_ratio)
        self.attention = nn.MultiheadAttention(
            embedding_dimension,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(embedding_dimension)
        self.mlp_norm = nn.LayerNorm(embedding_dimension)
        self.mlp_in = nn.Linear(embedding_dimension, mlp_dimension)
        self.mlp_out = nn.Linear(mlp_dimension, embedding_dimension)
        self.activation = activation
        self.dropout = nn.Dropout(dropout)

    def attention_features(self, tokens):
        normalized = self.attention_norm(tokens)
        update, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return tokens + self.dropout(update)

    def mlp_hidden(self, attention):
        hidden = self.mlp_in(self.mlp_norm(attention))
        return hidden

    def forward_maps(
        self,
        tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        after_attention = self.attention_features(tokens)
        hidden = self.mlp_hidden(after_attention)
        mlp_update = self.mlp_out(self.dropout(apply_activation(hidden, self.activation)))
        after_mlp = after_attention + self.dropout(mlp_update)
        return after_attention, after_mlp


class PatchEmbedding(nn.Module):
    def __init__(self, dimension, input_channels=1, image_size=28, patch_size=7):
        super().__init__()
        if min(input_channels, image_size, patch_size) < 1 or image_size % patch_size:
            raise ValueError('Image size must be divisible by a positive patch size')
        self.input_channels, self.image_size = input_channels, image_size
        self.projection = nn.Conv2d(input_channels, dimension, patch_size, stride=patch_size)
        self.position = nn.Parameter(torch.zeros(1, (image_size//patch_size)**2, dimension))
        nn.init.trunc_normal_(self.position, std=.02)

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (self.input_channels, self.image_size, self.image_size):
            raise ValueError('Input shape does not match patch embedding configuration')
        return self.projection(images).flatten(2).transpose(1, 2) + self.position


class ToyFF(nn.Module):
    """One local objective per stem/block/output; no trainable local heads."""
    def __init__(self, architecture, seed, base=16, dimension=32, depth=2, heads=4):
        super().__init__()
        self.architecture = architecture
        if architecture == 'resnet5':
            stages = [nn.Sequential(nn.Conv2d(1, base, 3, padding=1, bias=False), nn.BatchNorm2d(base))]
            widths = [base]
            current = base
            for index, width in enumerate([base, 2*base, 4*base, 8*base]):
                stages.append(ResidualBlock(current, width, 1 if index == 0 else 2, 'relu'))
                widths.append(width)
                current = width
            stages.append(nn.Linear(current, 10))
        elif architecture == 'transformer':
            stages = [PatchEmbedding(dimension)]
            stages += [SmallVisionTransformerBlock(dimension, heads, 2., 'gelu', 0.)
                       for _ in range(depth)]
            stages.append(nn.Linear(dimension, 10))
            widths = [dimension] * (depth + 1)
        else:
            raise ValueError(architecture)
        self.stages = nn.ModuleList(stages)
        for index, width in enumerate(widths+[10]):
            self.register_buffer(f'references_{index}', make_simplex_etf(10, width, seed+1009*(index+1)))

    def stage_forward(self, values, index):
        stage = self.stages[index]
        if index == len(self.stages)-1:
            pooled = values.mean(dim=(2, 3)) if values.ndim == 4 else values.mean(dim=1)
            output = stage(pooled)
            return output, output
        if self.architecture == 'resnet5':
            pre = stage(values) if index == 0 else stage.forward_maps(values)[0]
            return pre.mean(dim=(2, 3)), F.relu(pre)
        tokens = stage(values) if index == 0 else stage.forward_maps(values)[1]
        # A pre-norm transformer has no ReLU after its residual addition.
        return tokens.mean(dim=1), tokens

    def stage_input(self, images, index):
        with torch.no_grad():
            for previous in range(index):
                _, images = self.stage_forward(images, previous)
        return images.detach()

    def select_stage(self, index):
        self.eval()
        self.requires_grad_(False)
        self.stages[index].train()
        self.stages[index].requires_grad_(True)
        return list(self.stages[index].parameters())

    def local(self, inputs, labels, index):
        features, _ = self.stage_forward(inputs, index)
        logits = F.normalize(features, dim=1) @ getattr(self, f'references_{index}').T
        correct = logits.gather(1, labels[:, None])
        # Same summed cosine margin objective as the original FFzero solver.
        loss = F.relu(.3 + logits-correct).sum()
        return loss, logits


def model_from_config(config):
    return ToyFF(config['architecture'], config['seed'], config['base'], config['dimension'],
                 config['depth'], config['heads'])
