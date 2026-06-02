"""Metricas y analisis de errores para traduccion."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import sacrebleu


def compute_bleu(hypotheses: List[str], references: List[str]) -> float:
    """Calcula BLEU de corpus con sacrebleu."""
    return sacrebleu.corpus_bleu(hypotheses, [references]).score


def bootstrap_bleu(
    hypotheses: List[str],
    references: List[str],
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Estima un intervalo de confianza para BLEU con bootstrap."""
    rng = np.random.default_rng(seed)
    sample_size = len(hypotheses)
    sampled_bleu_scores: List[float] = []

    for _ in range(n_bootstrap):
        indices = rng.integers(0, sample_size, size=sample_size)
        sampled_hypotheses = [hypotheses[index] for index in indices]
        sampled_references = [references[index] for index in indices]
        sampled_bleu = compute_bleu(sampled_hypotheses, sampled_references)
        sampled_bleu_scores.append(sampled_bleu)

    alpha = (1.0 - confidence) / 2.0
    scores = np.array(sampled_bleu_scores)
    bleu = compute_bleu(hypotheses, references)
    lower = float(np.quantile(scores, alpha))
    upper = float(np.quantile(scores, 1.0 - alpha))
    return bleu, lower, upper


def bleu_by_length(
    hypotheses: List[str],
    references: List[str],
    bins: Optional[List[int]] = None,
) -> Dict[str, float]:
    """Calcula BLEU por grupos de longitud de la referencia."""
    if bins is None:
        bins = [10, 20, 30]

    results: Dict[str, float] = {}
    edges = [0] + bins + [10**9]

    for lower_edge, upper_edge in zip(edges, edges[1:]):
        selected_hypotheses: List[str] = []
        selected_references: List[str] = []

        for hypothesis, reference in zip(hypotheses, references):
            reference_len = len(reference.split())
            in_bin = lower_edge < reference_len <= upper_edge
            if in_bin:
                selected_hypotheses.append(hypothesis)
                selected_references.append(reference)

        label = (
            f"{lower_edge + 1}-{upper_edge}"
            if upper_edge < 10**9
            else f">{lower_edge}"
        )
        results[label] = (
            compute_bleu(selected_hypotheses, selected_references)
            if selected_hypotheses
            else 0.0
        )

    return results


def unk_rate(hypotheses: List[str], unk_token: str = "<UNK>") -> float:
    """Porcentaje de tokens <UNK> generados."""
    tokens = " ".join(hypotheses).split()
    unknown_count = sum(1 for token in tokens if token == unk_token)
    return 100.0 * unknown_count / max(len(tokens), 1)


def length_ratios(
    hypotheses: List[str], references: List[str]
) -> List[float]:
    """Calcula len(hipotesis) / len(referencia) para cada oracion."""
    ratios: List[float] = []
    for hypothesis, reference in zip(hypotheses, references):
        hypothesis_len = len(hypothesis.split())
        reference_len = max(len(reference.split()), 1)
        ratios.append(hypothesis_len / reference_len)
    return ratios


def sentence_bleu_scores(
    hypotheses: List[str], references: List[str]
) -> List[float]:
    """Calcula BLEU por oracion usando suavizado de NLTK."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    smoothing = SmoothingFunction().method1
    scores: List[float] = []

    for hypothesis, reference in zip(hypotheses, references):
        score = sentence_bleu(
            [reference.split()],
            hypothesis.split(),
            smoothing_function=smoothing,
        )
        scores.append(score)

    return scores


def best_worst_cases(
    hypotheses: List[str],
    references: List[str],
    n: int = 5,
) -> Tuple[List[Tuple[float, str, str]], List[Tuple[float, str, str]]]:
    """Devuelve los mejores y peores casos: (score, referencia, hipotesis)."""
    scores = sentence_bleu_scores(hypotheses, references)
    ranked_cases = sorted(zip(scores, references, hypotheses))
    best_cases = ranked_cases[-n:]
    worst_cases = ranked_cases[:n]
    return best_cases, worst_cases
