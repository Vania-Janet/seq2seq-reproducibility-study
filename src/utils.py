"""Utilidades generales del proyecto."""

import logging
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fija semillas para que los resultados sean mas reproducibles."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Hace CUDA mas determinista cuando esta disponible.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Escoge el mejor dispositivo disponible: CUDA, MPS o CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_logger(name: str) -> logging.Logger:
    """Crea un logger simple para mensajes de entrenamiento."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def count_parameters(model: torch.nn.Module) -> int:
    """Cuenta solo parametros entrenables."""
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)


def parameter_breakdown(model: torch.nn.Module) -> None:
    """Imprime parametros entrenables por capa."""
    print(f"{'Capa':<55} {'Parametros':>12}")
    print("-" * 70)

    total = 0
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        count = parameter.numel()
        total += count
        print(f"  {name:<53} {count:>12,}")

    print("-" * 70)
    print(f"  {'TOTAL':<53} {total:>12,}")
