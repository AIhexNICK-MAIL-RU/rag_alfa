"""Генеративный модуль: локальная LLM Qwen2.5-Instruct.

Отвечает строго по переданному контексту (grounding), кратко, на русском.
Если контекста недостаточно — возвращает «Нет ответа.».
"""

from __future__ import annotations

import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from rag_pipeline import Config, NO_ANSWER


SYSTEM_PROMPT = (
    "Ты — ассистент службы поддержки Альфа-Банка. "
    "Отвечай на вопрос пользователя кратко, по делу и на русском языке, "
    "опираясь ИСКЛЮЧИТЕЛЬНО на приведённые фрагменты базы знаний. "
    "Не придумывай факты, которых нет в контексте. "
    "Не упоминай слова «контекст» или «фрагмент» в ответе. "
    "Дай связный ответ из 1–4 предложений. "
    "Если в контексте нет информации для ответа, напиши ровно: «Нет ответа.»"
)


def build_user_prompt(query: str, passages: list[str], max_chars: int) -> str:
    ctx_parts, total = [], 0
    for i, p in enumerate(passages, 1):
        piece = f"[{i}] {p}"
        if total + len(piece) > max_chars:
            piece = piece[: max(0, max_chars - total)]
        ctx_parts.append(piece)
        total += len(piece)
        if total >= max_chars:
            break
    context = "\n\n".join(ctx_parts)
    return (
        f"Фрагменты базы знаний:\n{context}\n\n"
        f"Вопрос пользователя: {query}\n\n"
        f"Ответ:"
    )


class Generator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(cfg.gen_model)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.tok.padding_side = "left"  # для батч-генерации decoder-only
        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.gen_model, dtype=torch.float16,
        ).to(cfg.device).eval()

    def _format(self, query: str, passages: list[str]) -> str:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(
                query, passages, self.cfg.max_context_chars)},
        ]
        return self.tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def generate_batch(self, items: list[tuple[str, list[str]]]) -> list[str]:
        """items: список (query, passages). Возвращает список ответов."""
        prompts = [self._format(q, ps) for q, ps in items]
        enc = self.tok(
            prompts, return_tensors="pt", padding=True, truncation=True,
            max_length=2048,
        ).to(self.cfg.device)
        out = self.model.generate(
            **enc,
            max_new_tokens=self.cfg.max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=self.tok.pad_token_id,
            repetition_penalty=1.3,        # сильнее против зацикливаний малой модели
            no_repeat_ngram_size=3,        # запрет повтора 3-грамм (убирает «ru/ru/ru…»)
        )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = self.tok.batch_decode(gen, skip_special_tokens=True)
        return [self._postprocess(t) for t in texts]

    @staticmethod
    def _postprocess(text: str) -> str:
        text = text.strip()
        # уберём возможные ведущие маркеры
        text = text.lstrip("«\"' ").strip()
        # защита от вырожденных повторов (напр. «ru/ru/ru…»): схлопываем
        # любой короткий фрагмент, повторённый подряд 3+ раз.
        text = re.sub(r"(.{1,15}?)\1{3,}", r"\1", text)
        # обрезаем «хвост» из >40 неразрывных не-пробельных символов (склеенные URL/мусор)
        text = re.sub(r"\S{40,}", "", text).strip()
        if not text:
            return NO_ANSWER
        return text
