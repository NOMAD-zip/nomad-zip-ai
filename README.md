# nomad-zip-ai

NOMAD.zip 추천용 SFT 재랭커(FastAPI) 프로젝트입니다.

## 1) 학습

기본적으로 `manual_labels_1200.csv`를 읽어 `query + lodging_text -> relevance(0~3)` 분류 모델을 학습합니다.

```bash
cd /Users/psy_dev/hanwha-system_bootcamp/project/nomad/nomad-zip-ai
pip install -r requirements.txt

python -m app.train_reranker \
  --labels-csv ../nomad-zip-be/src/main/resources/recommendation/manual_labels_1200.csv \
  --output-dir app/models/reranker \
  --base-model distilbert-base-multilingual-cased \
  --epochs 2
```

옵션:
- `--lodging-csv`: `lodging_id,text` 형태 CSV를 주면 숙소 텍스트로 사용
- 환경변수 `DB_HOST/DB_PORT/DB_USER/DB_PASSWORD/DB_NAME`이 있으면 DB에서 숙소 텍스트를 읽어 학습

## 2) 추론 서버 실행

```bash
cd /Users/psy_dev/hanwha-system_bootcamp/project/nomad/nomad-zip-ai
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

환경변수:
- `RERANKER_MODEL_DIR` (기본값: `app/models/reranker`)
- `RERANKER_BASE_MODEL` (기본값: `distilbert-base-multilingual-cased`)
- `RERANKER_ALLOW_BASE_MODEL` (`true`면 저장된 모델이 없어도 base model로 기동)

## 3) API

- `GET /health`
- `POST /rerank`

요청 예시:

```json
{
  "query": "제주 바다 근처 와이파이 좋은 숙소",
  "candidates": [
    {"lodging_id": 1, "text": "숙소 설명 텍스트"},
    {"lodging_id": 2, "text": "숙소 설명 텍스트"}
  ]
}
```

응답 예시:

```json
{
  "scores": [
    {"lodging_id": 1, "score": 0.82, "relevance": 3},
    {"lodging_id": 2, "score": 0.44, "relevance": 1}
  ]
}
```
