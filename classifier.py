"""DistilBERT-GreyAttention · Inferencia sobre cuasioraciones en inglés."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_DIR = Path(__file__).resolve().parent / "model"
MAX_LENGTH = 96
THRESHOLD = 0.80
BATCH_SIZE = 64


@lru_cache(maxsize=1)
def _load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, local_files_only=True, use_safetensors=True
    )
    model.eval()
    return tokenizer, model


def _predictions(logits):
    # La clase 1 representa Atención Gris. Se conserva el umbral de validación.
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_logits = np.exp(shifted)
    probabilities = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    positive = probabilities[:, 1]
    labels = (positive >= THRESHOLD).astype(int)
    return [
        {"label": int(label), "probability": float(probability)}
        for label, probability in zip(labels, positive)
    ]


@torch.inference_mode()
def classify_many(texts):
    """Clasifica una lista de cuasioraciones en inglés y conserva su orden."""
    if not isinstance(texts, (list, tuple)):
        raise TypeError("Se esperaba una lista o tupla de cuasioraciones.")
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Cada cuasioración debe ser una cadena con texto.")
    if not texts:
        return []

    tokenizer, model = _load_model()
    results = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        inputs = tokenizer(
            list(batch), truncation=True, max_length=MAX_LENGTH,
            padding="longest", return_tensors="pt", return_token_type_ids=False,
        )
        logits = model(**inputs).logits.cpu().numpy()
        results.extend(_predictions(logits))
    return results


def classify(text):
    """Devuelve la etiqueta binaria y la probabilidad de Atención Gris."""
    return classify_many([text])[0]
