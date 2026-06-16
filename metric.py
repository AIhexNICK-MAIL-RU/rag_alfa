"""Метрика Recall-L (BERT-Recall) из условия задачи.

Recall_L(q) = R_BERT(q) * L(q), где
  R_BERT(q) — recall-компонента BERTScore между ответом и эталоном;
  L(q)      — штраф за длину:
              1,                        если l_a <= 1.5 * l_r
              -2/3 * (l_a / l_r) + 2,   если 1.5*l_r < l_a < 3*l_r
              0,                        если l_a >= 3 * l_r
Итог по набору: среднее Recall_L(q) по всем вопросам.

Используется только для локальной валидации (если есть эталонные ответы).
Для самого пайплайна не требуется.
"""

from __future__ import annotations

import numpy as np


def length_coef(l_a: int, l_r: int) -> float:
    if l_r <= 0:
        return 1.0 if l_a == 0 else 0.0
    ratio = l_a / l_r
    if ratio <= 1.5:
        return 1.0
    if ratio >= 3.0:
        return 0.0
    return -2.0 / 3.0 * ratio + 2.0


def recall_l(predictions: list[str], references: list[str],
             model_type: str = "bert-base-multilingual-cased") -> float:
    """Считает средний Recall-L. Требует пакет bert_score (open-source)."""
    from bert_score import score as bert_score
    from transformers import AutoTokenizer

    P, R, F = bert_score(predictions, references, model_type=model_type,
                         lang="ru", rescale_with_baseline=False, verbose=True)
    R = R.cpu().numpy()

    tok = AutoTokenizer.from_pretrained(model_type)
    coefs = []
    for pred, ref in zip(predictions, references):
        l_a = len(tok.encode(pred, add_special_tokens=False))
        l_r = len(tok.encode(ref, add_special_tokens=False))
        coefs.append(length_coef(l_a, l_r))
    coefs = np.array(coefs)
    return float(np.mean(R * coefs))
