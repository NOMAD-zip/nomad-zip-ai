from __future__ import annotations

import os
from typing import List

from fastapi import FastAPI
from pydantic import BaseModel, Field

from app.reranker_model import RerankerModel


class RerankCandidate(BaseModel):
    lodging_id: int = Field(..., ge=1)
    text: str


class RerankRequest(BaseModel):
    query: str
    candidates: List[RerankCandidate]


class RerankScore(BaseModel):
    lodging_id: int
    score: float
    relevance: int


class RerankResponse(BaseModel):
    scores: List[RerankScore]


app = FastAPI(title="NOMAD.zip Reranker", version="1.0.0")

reranker = RerankerModel(
    model_dir=os.getenv("RERANKER_MODEL_DIR", "app/models/reranker"),
    base_model=os.getenv("RERANKER_BASE_MODEL", "distilbert-base-multilingual-cased"),
    max_length=int(os.getenv("RERANKER_MAX_LENGTH", "256")),
)


@app.on_event("startup")
def _startup() -> None:
    reranker.load()


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": reranker.is_loaded,
        "model_source": reranker.loaded_from,
    }


@app.post("/rerank", response_model=RerankResponse)
def rerank_scores(request: RerankRequest) -> RerankResponse:
    if not request.candidates:
        return RerankResponse(scores=[])

    scores = reranker.score_pairs(request.query, [candidate.text for candidate in request.candidates])

    results = []
    for idx, candidate in enumerate(request.candidates):
        pair_score = scores[idx]
        results.append(
            RerankScore(
                lodging_id=candidate.lodging_id,
                score=round(float(pair_score.score), 6),
                relevance=int(pair_score.relevance),
            )
        )

    return RerankResponse(scores=results)
