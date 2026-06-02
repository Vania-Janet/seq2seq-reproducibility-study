# Seq2Seq — Proyecto Final · Aprendizaje Profundo

Implementación en PyTorch de:

> Sutskever, I., Vinyals, O., & Le, Q. V. (2014).
> **Sequence to Sequence Learning with Neural Networks**.
> *Advances in Neural Information Processing Systems (NeurIPS)*, 27.

**Autora:** Vania Janet Raya Rios  
**Curso:** Aprendizaje Profundo — Licenciatura en Ciencia de Datos, Junio 2026

---

## Estructura del proyecto

```
proyecto_seq2seq/
├── notebooks/                          # Flujo principal en tres cuadernos
│   ├── 01_datos_y_arquitectura.ipynb
│   ├── 02_entrenamiento_y_ablaciones.ipynb
│   └── 03_inferencia_metricas_y_analisis.ipynb
├── src/                                # Módulos reutilizables
│   ├── data.py       Vocabulary, Dataset, DataLoader, collate_fn
│   ├── model.py      Encoder, Decoder, Seq2Seq
│   ├── train.py      train_epoch, evaluate_epoch, checkpointing
│   ├── inference.py  greedy_decode, beam_search
│   ├── metrics.py    BLEU, bootstrap CI, análisis de errores
│   ├── plots.py      curvas de entrenamiento, norma L2, Pareto
│   └── utils.py      set_seed, get_device, logger, count_parameters
├── configs/                            # Configuraciones por experimento
│   ├── baseline_forward.yaml           Ablación A1: entrada normal
│   ├── baseline_reversed.yaml          Configuración principal (paper)
│   ├── reversed_no_clip.yaml           Ablación A3: sin gradient clipping
│   └── reversed_beam.yaml              Ablación A4: beam search sizes
├── data/
│   ├── raw/          Dataset original descargado
│   ├── processed/    Datos limpios/tokenizados
│   └── splits/       train.csv, val.csv, test.csv
├── checkpoints/      Pesos del modelo (.pt)
├── results/          Tablas CSV de métricas y ablaciones
├── figures/          Gráficas generadas (.png)
└── report/           Reporte final
```

---

## Instalación

```bash
pip install -r requirements.txt
```

## Flujo de trabajo

| Cuaderno | Contenido | Rúbrica |
|---|---|---|
| `01_datos_y_arquitectura.ipynb` | Descarga, preprocesamiento, vocabulario, arquitectura | Pasos 1–2 |
| `02_entrenamiento_y_ablaciones.ipynb` | Entrenamiento, norma L2, ablaciones A1–A5, Pareto | Pasos 3, 5 |
| `03_inferencia_metricas_y_analisis.ipynb` | Inferencia, BLEU, análisis de errores, análisis crítico | Pasos 4, 6 |

---

## Configuraciones de ablación

| Config | Descripción | Hipótesis |
|---|---|---|
| `baseline_forward` | Entrada en orden normal | Control (A1) |
| `baseline_reversed` | Entrada invertida (paper) | Mejor BLEU |
| `reversed_no_clip` | Sin gradient clipping | Exploding gradients |
| `reversed_beam` | Beam sizes 1/2/5/12 | Trade-off calidad/latencia |

---

## Referencia

Sutskever, I., Vinyals, O., & Le, Q. V. (2014). Sequence to Sequence Learning
with Neural Networks. *NeurIPS*, 27. https://arxiv.org/abs/1409.3215
