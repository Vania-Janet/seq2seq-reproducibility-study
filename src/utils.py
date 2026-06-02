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


def set_plot_style() -> None:
    """Configura un estilo moderno, limpio y muy profesional para publicacion/reporte."""
    import matplotlib.pyplot as plt
    try:
        import seaborn as sns
        sns.set_theme(style="whitegrid")
    except ImportError:
        pass

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "axes.labelweight": "bold",
        "axes.labelpad": 8,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "grid.color": "#e2e2e2",
        "grid.linestyle": "--",
        "grid.linewidth": 0.8,
        "grid.alpha": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.2,
        "axes.edgecolor": "#333333",
        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.edgecolor": "#d3d3d3",
        "legend.facecolor": "#ffffff",
        "legend.framealpha": 0.9,
        "figure.facecolor": "#ffffff",
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.facecolor": "#ffffff"
    })
