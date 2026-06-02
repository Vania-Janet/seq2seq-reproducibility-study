"""Modelo Seq2Seq con LSTM.

El flujo es:
1. Encoder: lee la oracion fuente.
2. Estado final: resume la oracion como (hidden, cell).
3. Decoder: genera la oracion objetivo token por token.
"""

from typing import Tuple

import torch
import torch.nn as nn
from torch import Tensor


class Encoder(nn.Module):
    """LSTM que convierte una secuencia fuente en un estado final."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0.2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

    def forward(self, src: Tensor) -> Tuple[Tensor, Tensor]:
        """Devuelve los estados finales `hidden` y `cell`."""
        embedded = self.embedding(src)
        embedded = self.dropout(embedded)

        _, (hidden, cell) = self.lstm(embedded)
        return hidden, cell


class Decoder(nn.Module):
    """LSTM que predice el siguiente token de la traduccion."""

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0.2,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_idx)
        self.dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.fc_out = nn.Linear(hidden_dim, vocab_size)

    def forward(
        self, token: Tensor, hidden: Tensor, cell: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Procesa un token y devuelve logits para el siguiente token."""
        token = token.unsqueeze(1)  # (batch) -> (batch, 1)
        embedded = self.embedding(token)
        embedded = self.dropout(embedded)

        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.fc_out(output.squeeze(1))
        return logits, hidden, cell


class Seq2Seq(nn.Module):
    """Modelo encoder-decoder completo."""

    def __init__(self, encoder: Encoder, decoder: Decoder) -> None:
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(
        self,
        src: Tensor,
        tgt: Tensor,
        teacher_forcing_ratio: float = 0.5,
    ) -> Tensor:
        """Genera logits para toda la secuencia objetivo.

        En entrenamiento, `teacher_forcing_ratio` controla si el decoder recibe:
        - el token correcto anterior;
        - o el token que el modelo acaba de predecir.
        """
        batch_size, target_len = tgt.shape
        target_vocab_size = self.decoder.fc_out.out_features

        outputs = torch.zeros(
            batch_size, target_len, target_vocab_size, device=src.device
        )
        hidden, cell = self.encoder(src)

        # El primer token del decoder siempre es <SOS>.
        current_token = tgt[:, 0]

        for step in range(1, target_len):
            logits, hidden, cell = self.decoder(current_token, hidden, cell)
            outputs[:, step] = logits

            predicted_token = logits.argmax(dim=-1)
            use_teacher = torch.rand(1).item() < teacher_forcing_ratio
            current_token = tgt[:, step] if use_teacher else predicted_token

        return outputs


def build_model(
    cfg: dict, src_vocab_size: int, tgt_vocab_size: int
) -> Seq2Seq:
    """Construye el modelo usando un diccionario de configuracion."""
    encoder = Encoder(
        vocab_size=src_vocab_size,
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    decoder = Decoder(
        vocab_size=tgt_vocab_size,
        embed_dim=cfg["embed_dim"],
        hidden_dim=cfg["hidden_dim"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    return Seq2Seq(encoder, decoder)
