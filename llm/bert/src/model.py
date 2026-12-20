"""Custom BERT model implemented with pure PyTorch (no transformers dependency)."""

from typing import Any, Dict, Optional

import torch
import torch.nn as nn


class BERTEmbeddings(nn.Module):
    """
    Construct embeddings from token, position and segment embeddings.
    Mirrors the embedding layer from BERT-base.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 768,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_position_embeddings, hidden_size)
        self.token_type_embedding = nn.Embedding(type_vocab_size, hidden_size)
        self.LayerNorm = nn.LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # input_ids: (batch_size, seq_len)
        seq_len = input_ids.size(1)
        # Create position ids on the same device as input_ids
        position_ids = (
            torch.arange(seq_len, dtype=torch.long, device=input_ids.device)
            .unsqueeze(0)
            .expand_as(input_ids)
        )  # (batch_size, seq_len)

        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        token_embeds = self.token_embedding(input_ids)  # (batch, seq, hidden)
        position_embeds = self.position_embedding(position_ids)  # (batch, seq, hidden)
        token_type_embeds = self.token_type_embedding(token_type_ids)  # (batch, seq, hidden)

        embeddings = token_embeds + position_embeds + token_type_embeds
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class BERTEncoder(nn.Module):
    """
    Transformer encoder stack using PyTorch's nn.TransformerEncoder.
    Implements the 12-layer encoder from BERT-base.
    """

    def __init__(
        self,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.1,
    ):
        super().__init__()
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dropout=dropout,
            batch_first=True,
            dim_feedforward=hidden_size * 4,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (batch_size, seq_len, hidden_size)
            attention_mask: (batch_size, seq_len), 1 = keep, 0 = padding
        """
        # Convert attention mask to key_padding_mask (True = masked)
        if attention_mask is not None:
            key_padding_mask = ~attention_mask.bool()
        else:
            key_padding_mask = None

        encoder_output = self.encoder(
            hidden_states,
            src_key_padding_mask=key_padding_mask,
        )
        return encoder_output


class BERTModel(nn.Module):
    """
    Full BERT model consisting of embeddings + encoder.
    Returns both sequence output and [CLS] token representation.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embeddings = BERTEmbeddings(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=type_vocab_size,
            dropout=dropout,
        )
        self.encoder = BERTEncoder(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch_size, seq_len) token ids
            attention_mask: (batch_size, seq_len), 1 = real token, 0 = padding
            token_type_ids: (batch_size, seq_len) segment ids

        Returns:
            Dict with:
                - "last_hidden_state": (batch, seq, hidden)
                - "cls_last_hidden": (batch, hidden) [CLS] token
        """
        # Embeddings
        embedding_output = self.embeddings(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
        )  # (batch, seq, hidden)

        # Encoder
        encoder_output = self.encoder(
            embedding_output, attention_mask=attention_mask
        )  # (batch, seq, hidden)

        # Extract [CLS] token (first token)
        cls_token_output = encoder_output[:, 0, :]  # (batch, hidden)

        return {
            "last_hidden_state": encoder_output,
            "cls_last_hidden": cls_token_output,
        }


class BERTForTask(nn.Module):
    """
    BERT wrapper with task-specific head.
    Supports:
        - "classification": sentence-level classification
        - "ner": token-level NER
    """

    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        task: str = "classification",
        max_position_embeddings: int = 512,
        type_vocab_size: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.task = task
        self.num_labels = num_labels

        # Shared BERT backbone
        self.bert = BERTModel(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            max_position_embeddings=max_position_embeddings,
            type_vocab_size=type_vocab_size,
            dropout=dropout,
        )

        # Task-specific heads
        if task == "classification":
            self.classifier = nn.Linear(hidden_size, num_labels)
        elif task == "ner":
            self.ner_classifier = nn.Linear(hidden_size, num_labels)
        else:
            raise ValueError(
                f"Unsupported task: {task}. Choose 'classification' or 'ner'."
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            input_ids: (batch_size, seq_len)
            attention_mask: (batch_size, seq_len)
            token_type_ids: (batch_size, seq_len)
            labels: (batch_size,) for classification or (batch_size, seq_len) for NER

        Returns:
            Dict with:
                - "loss": Optional scalar loss
                - "logits": task-specific predictions
        """
        # Pass through BERT backbone
        bert_outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )

        if self.task == "classification":
            # Use [CLS] token for classification
            cls_output = bert_outputs["cls_last_hidden"]  # (batch, hidden)
            logits = self.classifier(cls_output)  # (batch, num_labels)

            loss = None
            if labels is not None:
                # Cross-entropy loss
                loss_fct = nn.CrossEntropyLoss()
                loss = loss_fct(logits, labels)

            return {"loss": loss, "logits": logits}

        elif self.task == "ner":
            # Per-token logits: (batch, seq_len, num_labels)
            token_logits = self.ner_classifier(
                bert_outputs["last_hidden_state"]
            )  # (batch, seq, num_labels)

            loss = None
            if labels is not None:
                # labels: (batch, seq_len), -100 = ignore
                loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
                # Reshape: (batch * seq, num_labels) and (batch * seq)
                loss = loss_fct(
                    token_logits.reshape(-1, self.num_labels),
                    labels.reshape(-1),
                )

            return {"loss": loss, "logits": token_logits}

        else:
            # Should never reach here due to __init__ validation
            raise ValueError(f"Unsupported task: {self.task}")