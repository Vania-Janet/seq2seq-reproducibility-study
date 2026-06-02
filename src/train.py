"""Entrenamiento, evaluacion y checkpoints."""

import os
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _flatten_for_loss(
    logits: torch.Tensor, target: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Prepara tensores para CrossEntropyLoss.

    Se ignora la posicion 0 porque ahi esta <SOS>.
    """
    logits_flat = logits[:, 1:].reshape(-1, logits.shape[-1])
    target_flat = target[:, 1:].reshape(-1)
    return logits_flat, target_flat


def _gradient_norms(model: nn.Module) -> Dict[str, float]:
    """Devuelve la norma L2 del gradiente de cada parametro."""
    norms: Dict[str, float] = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            norms[name] = parameter.grad.norm(2).item()
    return norms


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    clip: float,
    device: torch.device,
    teacher_forcing_ratio: float = 0.5,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> Tuple[float, List[Dict[str, float]]]:
    """Entrena una epoca y devuelve perdida promedio + normas de gradiente."""
    model.train()
    total_loss = 0.0
    gradient_log: List[Dict[str, float]] = []

    for source_batch, target_batch in loader:
        source_batch = source_batch.to(device)
        target_batch = target_batch.to(device)

        # 1. Forward pass.
        optimizer.zero_grad()
        if scaler is not None:
            with torch.autocast(device_type=device.type if device.type != 'cpu' else 'cuda', dtype=torch.float16):
                logits = model(source_batch, target_batch, teacher_forcing_ratio)
                logits_flat, target_flat = _flatten_for_loss(logits, target_batch)
                loss = criterion(logits_flat, target_flat)
        else:
            logits = model(source_batch, target_batch, teacher_forcing_ratio)
            logits_flat, target_flat = _flatten_for_loss(logits, target_batch)
            loss = criterion(logits_flat, target_flat)

        # 3. Backward pass.
        if scaler is not None:
            scaler.scale(loss).backward()
            if clip > 0.0:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            
            # gradient_log missing values if unscaled here, but let's record them.
            gradient_log.append(_gradient_norms(model))
            
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            gradient_log.append(_gradient_norms(model))
            if clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip)
            optimizer.step()

        total_loss += loss.item()

    average_loss = total_loss / len(loader)
    return average_loss, gradient_log


@torch.no_grad()
def evaluate_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Calcula la perdida promedio sin actualizar pesos."""
    model.eval()
    total_loss = 0.0

    for source_batch, target_batch in loader:
        source_batch = source_batch.to(device)
        target_batch = target_batch.to(device)

        logits = model(source_batch, target_batch, teacher_forcing_ratio=0.0)
        logits_flat, target_flat = _flatten_for_loss(logits, target_batch)
        total_loss += criterion(logits_flat, target_flat).item()

    return total_loss / len(loader)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_loss: float,
    path: str,
) -> None:
    """Guarda modelo, optimizador y metadatos de entrenamiento."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)

    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": val_loss,
        },
        path,
    )


def load_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    path: str,
    device: torch.device,
) -> Tuple[int, float]:
    """Carga un checkpoint y devuelve (epoca, val_loss)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return checkpoint["epoch"], checkpoint["val_loss"]
