from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


@dataclass
class TrainingRecord:
    query: str
    text: str
    label: int


class PairDataset(Dataset):
    def __init__(self, encodings: Dict[str, torch.Tensor], labels: List[int]):
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {key: value[idx] for key, value in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def load_labels(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"query", "lodging_id", "relevance"}
    if not required.issubset(df.columns):
        raise ValueError(f"labels csv must include columns: {required}")
    return df


def load_lodging_text_map(args: argparse.Namespace) -> Dict[int, str]:
    if args.lodging_csv:
        csv_path = Path(args.lodging_csv)
        lodging_df = pd.read_csv(csv_path)
        if not {"lodging_id", "text"}.issubset(lodging_df.columns):
            raise ValueError("lodging csv must include columns: lodging_id, text")
        return {
            int(row["lodging_id"]): str(row["text"])
            for _, row in lodging_df.iterrows()
        }

    db_host = os.getenv("DB_HOST")
    db_port = int(os.getenv("DB_PORT", "3306"))
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")
    db_name = os.getenv("DB_NAME", "nomadzip_db")

    if db_host and db_user and db_password:
        try:
            import pymysql

            conn = pymysql.connect(
                host=db_host,
                port=db_port,
                user=db_user,
                password=db_password,
                database=db_name,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT l.lodging_id,
                           l.lodging_name,
                           l.summary,
                           l.description,
                           l.address_basic,
                           l.address_detail,
                           COALESCE(GROUP_CONCAT(a.amenity_name SEPARATOR ' '), '') AS amenities
                    FROM lodging l
                    LEFT JOIN lodging_amenity la ON la.lodging_id = l.lodging_id
                    LEFT JOIN amenity a ON a.amenity_id = la.amenity_id
                    GROUP BY l.lodging_id
                    """
                )
                rows = cursor.fetchall()
            conn.close()

            return {
                int(row["lodging_id"]): " ".join(
                    [
                        str(row.get("lodging_name") or ""),
                        str(row.get("summary") or ""),
                        str(row.get("description") or ""),
                        str(row.get("address_basic") or ""),
                        str(row.get("address_detail") or ""),
                        str(row.get("amenities") or ""),
                    ]
                ).strip()
                for row in rows
            }
        except Exception as exc:
            print(f"[WARN] DB lookup failed. fallback to synthetic lodging text. reason={exc}")

    return {}


def build_records(labels_df: pd.DataFrame, lodging_text_map: Dict[int, str]) -> List[TrainingRecord]:
    records: List[TrainingRecord] = []
    for _, row in labels_df.iterrows():
        lodging_id = int(row["lodging_id"])
        text = lodging_text_map.get(lodging_id, f"lodging_id {lodging_id}")
        records.append(
            TrainingRecord(
                query=str(row["query"]),
                text=text,
                label=int(row["relevance"]),
            )
        )
    return records


def tokenize(tokenizer, records: List[TrainingRecord], max_length: int) -> PairDataset:
    queries = [record.query for record in records]
    texts = [record.text for record in records]
    labels = [record.label for record in records]

    encodings = tokenizer(
        queries,
        texts,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    return PairDataset(encodings=encodings, labels=labels)


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train NOMAD.zip reranker with 1,200 manual labels")
    parser.add_argument(
        "--labels-csv",
        type=str,
        default="../nomad-zip-be/src/main/resources/recommendation/manual_labels_1200.csv",
    )
    parser.add_argument("--lodging-csv", type=str, default="")
    parser.add_argument("--output-dir", type=str, default="app/models/reranker")
    parser.add_argument("--base-model", type=str, default="distilbert-base-multilingual-cased")
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--eval-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    labels_path = Path(args.labels_csv)
    labels_df = load_labels(labels_path)

    lodging_text_map = load_lodging_text_map(args)
    records = build_records(labels_df, lodging_text_map)

    labels = [record.label for record in records]
    train_records, eval_records = train_test_split(
        records,
        test_size=args.eval_ratio,
        random_state=args.seed,
        stratify=labels,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=4,
    )

    train_dataset = tokenize(tokenizer, train_records, args.max_length)
    eval_dataset = tokenize(tokenizer, eval_records, args.max_length)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        seed=args.seed,
        logging_steps=20,
        save_total_limit=1,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "label_rows": int(labels_df.shape[0]),
        "distinct_queries": int(labels_df["query"].nunique()),
        "distinct_lodgings": int(labels_df["lodging_id"].nunique()),
        "train_rows": len(train_records),
        "eval_rows": len(eval_records),
        "base_model": args.base_model,
        "output_dir": str(output_dir),
        "eval_metrics": eval_metrics,
    }

    metrics_path = output_dir / "train_metrics.json"
    metrics_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
