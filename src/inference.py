"""Funciones de inferencia para traducir oraciones."""

from typing import List, Tuple

import torch
import torch.nn as nn

from src.data import EOS_IDX, SOS_IDX


@torch.no_grad()
def greedy_decode(
    model: nn.Module,
    src: torch.Tensor,
    max_len: int,
    device: torch.device,
) -> List[int]:
    """Genera una traduccion eligiendo el token mas probable en cada paso."""
    model.eval()

    source = src.unsqueeze(0).to(device)  # una oracion -> batch de tamano 1
    hidden, cell = model.encoder(source)

    current_token = torch.tensor([SOS_IDX], device=device)
    predicted_tokens: List[int] = []

    for _ in range(max_len):
        logits, hidden, cell = model.decoder(current_token, hidden, cell)
        current_token = logits.argmax(dim=-1)

        if current_token.item() == EOS_IDX:
            break

        predicted_tokens.append(current_token.item())

    return predicted_tokens


@torch.no_grad()
def beam_search(
    model: nn.Module,
    src: torch.Tensor,
    max_len: int,
    beam_size: int,
    device: torch.device,
) -> List[int]:
    """Beam search para mantener varias traducciones candidatas."""
    model.eval()

    source = src.unsqueeze(0).to(device)
    hidden, cell = model.encoder(source)

    # beam = (tokens_generados, log_probabilidad, hidden, cell)
    Beam = Tuple[List[int], float, torch.Tensor, torch.Tensor]
    active_beams: List[Beam] = [([SOS_IDX], 0.0, hidden, cell)]
    finished_beams: List[Tuple[List[int], float]] = []

    for _ in range(max_len):
        candidates: List[Beam] = []

        for tokens, score, beam_hidden, beam_cell in active_beams:
            last_token = torch.tensor([tokens[-1]], device=device)
            logits, next_hidden, next_cell = model.decoder(
                last_token, beam_hidden, beam_cell
            )
            log_probs = torch.log_softmax(logits, dim=-1).squeeze(0)

            top_scores, top_indices = log_probs.topk(beam_size)
            for token_score, token_index in zip(top_scores.tolist(), top_indices.tolist()):
                new_tokens = tokens + [token_index]
                new_score = score + token_score

                if token_index == EOS_IDX:
                    finished_beams.append((new_tokens[1:-1], new_score))
                else:
                    candidates.append((new_tokens, new_score, next_hidden, next_cell))

        if not candidates:
            break

        candidates.sort(key=lambda beam: beam[1], reverse=True)
        active_beams = candidates[:beam_size]

    if finished_beams:
        return _best_finished_beam(finished_beams)

    # Si no aparece <EOS>, devolvemos la mejor secuencia activa sin <SOS>.
    return active_beams[0][0][1:]


def _best_finished_beam(finished_beams: List[Tuple[List[int], float]]) -> List[int]:
    """Escoge la mejor secuencia terminada, normalizando por longitud."""
    best_tokens, _ = max(
        finished_beams,
        key=lambda beam: beam[1] / max(len(beam[0]), 1),
    )
    return best_tokens


def translate_corpus(
    model: nn.Module,
    src_tensors: List[torch.Tensor],
    tgt_vocab,
    max_len: int,
    beam_size: int,
    device: torch.device,
) -> List[str]:
    """Traduce una lista de oraciones ya convertidas a tensores."""
    translations: List[str] = []

    for source_tensor in src_tensors:
        if beam_size == 1:
            token_ids = greedy_decode(model, source_tensor, max_len, device)
        else:
            token_ids = beam_search(model, source_tensor, max_len, beam_size, device)

        tokens = tgt_vocab.decode(token_ids, skip_special=True)
        translations.append(" ".join(tokens))

    return translations
