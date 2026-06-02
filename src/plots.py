"""Graficas usadas en entrenamiento y analisis."""

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def _finish_figure(fig: plt.Figure, save_path: Optional[str]) -> plt.Figure:
    """Ajusta la figura y la guarda si se pasa una ruta."""
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def plot_training_curves(
    train_losses: List[float],
    val_losses: List[float],
    title: str = "Curvas de entrenamiento",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grafica train loss y val loss por epoca."""
    from src.utils import set_plot_style
    set_plot_style()
    
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(epochs, train_losses, "o-", label="Train Loss", markersize=4)
    ax.plot(epochs, val_losses, "s--", label="Val Loss", markersize=4)
    ax.set_xlabel("Epoca")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)

    return _finish_figure(fig, save_path)


def plot_gradient_norms(
    grad_norms_log: List[Dict[str, float]],
    layers: Optional[List[str]] = None,
    title: str = "Norma L2 de gradientes por capa",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grafica normas L2 de gradiente durante los primeros pasos."""
    from src.utils import set_plot_style
    set_plot_style()
    
    if not grad_norms_log:
        raise ValueError("grad_norms_log esta vacio.")

    if layers is None:
        layers = list(grad_norms_log[0].keys())[:8]

    steps = range(1, len(grad_norms_log) + 1)
    fig, ax = plt.subplots(figsize=(10, 5))

    for layer_name in layers:
        values = [step.get(layer_name, 0.0) for step in grad_norms_log]
        short_name = layer_name.split(".")[-1]
        ax.plot(steps, values, linewidth=1.2, label=short_name)

    ax.set_xlabel("Paso de entrenamiento")
    ax.set_ylabel("Norma L2")
    ax.set_title(title)
    ax.legend(fontsize=7, ncol=2, loc="upper right")
    ax.grid(True, alpha=0.3)

    return _finish_figure(fig, save_path)


def plot_bleu_by_length(
    bleu_by_len: Dict[str, float],
    title: str = "BLEU por longitud de referencia",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grafica BLEU por grupos de longitud."""
    from src.utils import set_plot_style
    set_plot_style()
    
    labels = list(bleu_by_len.keys())
    values = list(bleu_by_len.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, values, color="steelblue", edgecolor="white", width=0.6)
    ax.set_xlabel("Longitud (tokens)")
    ax.set_ylabel("BLEU")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)

    return _finish_figure(fig, save_path)


def plot_length_ratio(
    ratios: List[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grafica len(hipotesis) / len(referencia)."""
    from src.utils import set_plot_style
    set_plot_style()
    
    mean_ratio = float(np.mean(ratios))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(ratios, bins=40, color="darkorange", edgecolor="white", alpha=0.8)
    ax.axvline(1.0, color="red", linestyle="--", label="ratio ideal = 1")
    ax.axvline(
        mean_ratio,
        color="blue",
        linestyle="-",
        label=f"media = {mean_ratio:.3f}",
    )
    ax.set_xlabel("Longitud generada / referencia")
    ax.set_ylabel("Frecuencia")
    ax.set_title("Ratio de longitud")
    ax.legend()
    ax.grid(True, alpha=0.3)

    return _finish_figure(fig, save_path)


def plot_pareto(
    configs: List[str],
    bleu: List[float],
    latency_ms: List[float],
    params_m: List[float],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Grafica calidad contra costo: BLEU, latencia y parametros."""
    from src.utils import set_plot_style
    set_plot_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    marker_sizes = [max(param_count * 10, 30) for param_count in params_m]

    # Panel 1: calidad vs velocidad.
    ax_latency = axes[0]
    ax_latency.scatter(
        latency_ms,
        bleu,
        s=marker_sizes,
        alpha=0.75,
        c="steelblue",
        edgecolors="black",
        linewidths=0.8,
    )
    for name, latency, score in zip(configs, latency_ms, bleu):
        ax_latency.annotate(
            name,
            (latency, score),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax_latency.set_xlabel("Latencia (ms/oracion)")
    ax_latency.set_ylabel("BLEU")
    ax_latency.set_title("BLEU vs Latencia")
    ax_latency.grid(True, alpha=0.3)

    # Panel 2: calidad vs tamano.
    ax_params = axes[1]
    efficiency = [score / max(params, 0.01) for score, params in zip(bleu, params_m)]
    ax_params.scatter(
        params_m,
        bleu,
        s=50,
        alpha=0.75,
        c="darkorange",
        edgecolors="black",
        linewidths=0.8,
    )
    for name, params, score, eff in zip(configs, params_m, bleu, efficiency):
        label = f"{name}\neff={eff:.1f}"
        ax_params.annotate(
            label,
            (params, score),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=7,
        )
    ax_params.set_xlabel("Parametros (M)")
    ax_params.set_ylabel("BLEU")
    ax_params.set_title("BLEU vs Parametros")
    ax_params.grid(True, alpha=0.3)

    return _finish_figure(fig, save_path)
