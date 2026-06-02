"""Funciones para preparar datos de traduccion.

Este modulo contiene:
1. tokens especiales;
2. vocabularios;
3. Dataset de pares fuente/objetivo;
4. DataLoader con padding por batch.
"""

import re
from collections import Counter
from typing import Dict, List, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

# Indices fijos usados por el modelo y la perdida.
PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN = "<PAD>", "<UNK>", "<SOS>", "<EOS>"
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3


class Vocabulary:
    """Convierte palabras a indices y luego indices a palabras."""

    def __init__(self, min_freq: int = 2) -> None:
        self.min_freq = min_freq
        self.token2idx: Dict[str, int] = {
            PAD_TOKEN: PAD_IDX,
            UNK_TOKEN: UNK_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
        }
        self.idx2token: Dict[int, str] = {
            idx: token for token, idx in self.token2idx.items()
        }
        self._freq: Counter = Counter()

    def build(self, tokenized_sentences: List[List[str]]) -> None:
        """Agrega tokens que aparecen al menos `min_freq` veces."""
        for tokens in tokenized_sentences:
            self._freq.update(tokens)

        for token, freq in self._freq.items():
            if freq < self.min_freq or token in self.token2idx:
                continue

            next_index = len(self.token2idx)
            self.token2idx[token] = next_index
            self.idx2token[next_index] = token

    def encode(self, tokens: List[str]) -> List[int]:
        """Convierte tokens a indices. Los tokens no vistos usan <UNK>."""
        return [self.token2idx.get(token, UNK_IDX) for token in tokens]

    def decode(self, indices: List[int], skip_special: bool = True) -> List[str]:
        """Convierte indices a tokens."""
        special_indices = {PAD_IDX, SOS_IDX, EOS_IDX}
        return [
            self.idx2token.get(index, UNK_TOKEN)
            for index in indices
            if not (skip_special and index in special_indices)
        ]

    def __len__(self) -> int:
        return len(self.token2idx)


def tokenize(text: str) -> List[str]:
    """Tokenizador simple: minusculas y puntuacion separada."""
    return re.sub(r"([.!?,'\"()])", r" \1 ", text.lower()).split()


class TranslationDataset(Dataset):
    """Dataset de pares de traduccion guardados en CSV.

    El CSV debe tener dos columnas:
    - src: oracion fuente;
    - tgt: oracion objetivo.
    """

    def __init__(
        self,
        csv_path: str,
        src_vocab: Vocabulary,
        tgt_vocab: Vocabulary,
        max_len: int = 50,
        reverse_src: bool = True,
    ) -> None:
        data = pd.read_csv(csv_path)
        self.source_sentences: List[str] = data["src"].astype(str).tolist()
        self.target_sentences: List[str] = data["tgt"].astype(str).tolist()
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.max_len = max_len
        self.reverse_src = reverse_src

    def __len__(self) -> int:
        return len(self.source_sentences)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        source_tokens = tokenize(self.source_sentences[index])[: self.max_len]
        target_tokens = tokenize(self.target_sentences[index])[: self.max_len]

        # Truco del paper: invertir solo la oracion fuente.
        if self.reverse_src:
            source_tokens = source_tokens[::-1]

        source_ids = self.src_vocab.encode(source_tokens)
        target_ids = [SOS_IDX] + self.tgt_vocab.encode(target_tokens) + [EOS_IDX]

        return (
            torch.tensor(source_ids, dtype=torch.long),
            torch.tensor(target_ids, dtype=torch.long),
        )


def collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor]],
    pad_idx: int = PAD_IDX,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Agrega padding hasta la longitud maxima dentro del batch."""
    source_batch, target_batch = zip(*batch)
    source_padded = torch.nn.utils.rnn.pad_sequence(
        source_batch, batch_first=True, padding_value=pad_idx
    )
    target_padded = torch.nn.utils.rnn.pad_sequence(
        target_batch, batch_first=True, padding_value=pad_idx
    )
    return source_padded, target_padded


def build_vocab_from_csv(
    train_csv: str, min_freq: int = 2
) -> Tuple[Vocabulary, Vocabulary]:
    """Construye vocabularios usando solo el split de entrenamiento."""
    data = pd.read_csv(train_csv)
    source_vocab = Vocabulary(min_freq)
    target_vocab = Vocabulary(min_freq)

    source_sentences = [tokenize(text) for text in data["src"].astype(str)]
    target_sentences = [tokenize(text) for text in data["tgt"].astype(str)]

    source_vocab.build(source_sentences)
    target_vocab.build(target_sentences)
    return source_vocab, target_vocab


def get_dataloader(
    csv_path: str,
    src_vocab: Vocabulary,
    tgt_vocab: Vocabulary,
    batch_size: int = 64,
    shuffle: bool = True,
    reverse_src: bool = True,
    max_len: int = 50,
    num_workers: int = 0,
) -> DataLoader:
    """Crea un DataLoader listo para entrenamiento o evaluacion."""
    dataset = TranslationDataset(csv_path, src_vocab, tgt_vocab, max_len, reverse_src)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=lambda batch: collate_fn(batch, PAD_IDX),
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
