"""
models.py

A collection of models and wrappers for text classification
"""

import torch
from torch import nn


class SimpleClassifier(nn.Module):
    """Simple classification model using pooled embeddings"""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        pooling: str = "mean",
        dropout=None,
    ):
        super(SimpleClassifier, self).__init__()
        self.pooling = pooling
        self.dense = nn.Linear(embedding_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_embeddings, attention_mask=None):
        # TODO handle case when data are passed in single embedding
        # Pool the sequence embeddings
        if self.pooling == "mean":
            if attention_mask is not None:
                # Masked mean pooling
                mask_expanded = attention_mask.unsqueeze(-1).expand(
                    input_embeddings.size()
                )
                sum_embeddings = torch.sum(input_embeddings * mask_expanded, dim=1)
                sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
                pooled = sum_embeddings / sum_mask
            else:
                pooled = torch.mean(input_embeddings, dim=1)
        elif self.pooling == "max":
            pooled = torch.max(input_embeddings, dim=1)[0]
        elif self.pooling == "none":
            pooled = input_embeddings
        else:
            pooled = input_embeddings[:, 0, :]  # Use first token

        x = self.dropout(pooled)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        logits = self.out_proj(x)

        return logits


class HFClassificationHead(nn.Module):
    """Head for sentence-level classification tasks."""

    def __init__(
        self,
        embedding_dim: int,
        hidden_dim: int,
        num_classes: int,
        pooling: str = "mean",
        dropout=None,
        # config
    ):
        super().__init__()
        # self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.dense = nn.Linear(embedding_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.out_proj = nn.Linear(hidden_dim, num_classes)

    def forward(self, features, **kwargs):
        print(features.shape)
        raise
        x = features[:, 0, :]  # take <s> token (equiv. to [CLS])
        x = self.dropout(x)
        x = self.dense(x)
        x = torch.tanh(x)
        x = self.dropout(x)
        x = self.out_proj(x)
        return x
