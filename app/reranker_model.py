from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class PairScore:
    score: float
    relevance: int


class RerankerModel:
    def __init__(
        self,
        model_dir: str,
        base_model: str = "distilbert-base-multilingual-cased",
        max_length: int = 256,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.base_model = base_model
        self.max_length = max_length
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = None
        self.model = None
        self.loaded_from = "lexical-fallback"

    @property
    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def load(self) -> None:
        if self._model_dir_ready(self.model_dir):
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.model_dir)
            self.model.to(self.device)
            self.model.eval()
            self.loaded_from = str(self.model_dir)
            return

        allow_base_model = os.getenv("RERANKER_ALLOW_BASE_MODEL", "false").lower() == "true"
        if allow_base_model:
            self.tokenizer = AutoTokenizer.from_pretrained(self.base_model)
            self.model = AutoModelForSequenceClassification.from_pretrained(self.base_model)
            self.model.to(self.device)
            self.model.eval()
            self.loaded_from = self.base_model

    def score_pairs(self, query: str, texts: Iterable[str]) -> list[PairScore]:
        text_list = list(texts)
        if not text_list:
            return []

        if not self.is_loaded:
            return self._score_lexical(query, text_list)

        encoded = self.tokenizer(
            [query] * len(text_list),
            text_list,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        with torch.no_grad():
            logits = self.model(**encoded).logits

        if logits.size(-1) == 1:
            probs = torch.sigmoid(logits.squeeze(-1)).detach().cpu().tolist()
            return [PairScore(score=float(prob), relevance=int(round(float(prob) * 3))) for prob in probs]

        probs = torch.softmax(logits, dim=-1).detach().cpu()
        label_count = probs.size(-1)
        label_values = torch.arange(label_count).float()
        expected = (probs * label_values).sum(dim=-1)
        normalized = expected / max(label_count - 1, 1)
        predicted = torch.argmax(probs, dim=-1)

        scores: list[PairScore] = []
        for idx in range(len(text_list)):
            score = float(normalized[idx].item())
            relevance = int(predicted[idx].item())
            scores.append(PairScore(score=max(0.0, min(1.0, score)), relevance=max(0, relevance)))
        return scores

    def _score_lexical(self, query: str, texts: list[str]) -> list[PairScore]:
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return [PairScore(score=0.0, relevance=0) for _ in texts]

        scores: list[PairScore] = []
        for text in texts:
            candidate_tokens = self._tokenize(text)
            overlap = query_tokens & candidate_tokens
            union = query_tokens | candidate_tokens
            jaccard = (len(overlap) / len(union)) if union else 0.0
            score = max(0.0, min(1.0, jaccard))
            relevance = min(3, max(0, int(math.floor(score * 4))))
            scores.append(PairScore(score=score, relevance=relevance))
        return scores

    def _tokenize(self, text: str) -> set[str]:
        tokens = re.findall(r"[0-9a-zA-Z가-힣]+", (text or "").lower())
        return {token for token in tokens if len(token) > 1}

    def _model_dir_ready(self, model_dir: Path) -> bool:
        return model_dir.exists() and (model_dir / "config.json").exists()
