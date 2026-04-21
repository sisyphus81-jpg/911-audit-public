from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..features.ml_matrix import INDEX_TO_PAIR
from ..generate.hard_exclusions import serialize_pairs
from ..generate.topk_pairs import marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores
from ..types import ModelPrediction


class BackGRUPredictor(nn.Module):
    def __init__(self, input_size: int = 12, hidden_size: int = 64, dropout: float = 0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 66),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(x)
        hidden = hidden[-1]
        hidden = self.dropout(hidden)
        return self.head(hidden)


@dataclass(slots=True)
class TorchTrainConfig:
    sequence_length: int = 30
    hidden_size: int = 64
    dropout: float = 0.1
    batch_size: int = 64
    epochs: int = 12
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    max_train_rows: int = 1200
    retrain_every: int = 100
    min_train_rows: int = 200


def train_gru_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    *,
    config: TorchTrainConfig,
    device: str,
    random_seed: int,
) -> BackGRUPredictor:
    torch.manual_seed(int(random_seed))
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(int(random_seed))

    model = BackGRUPredictor(
        input_size=12,
        hidden_size=int(config.hidden_size),
        dropout=float(config.dropout),
    ).to(device)

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    y_tensor = torch.tensor(y_train, dtype=torch.long)
    dataset = TensorDataset(X_tensor, y_tensor)
    loader = DataLoader(
        dataset,
        batch_size=int(config.batch_size),
        shuffle=True,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config.learning_rate),
        weight_decay=float(config.weight_decay),
    )
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for _ in range(int(config.epochs)):
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x)
            loss = loss_fn(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def predict_from_trained_gru(
    model: BackGRUPredictor,
    feature_row: np.ndarray,
    *,
    topk: int,
    device: str,
    meta: dict[str, object],
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> ModelPrediction:
    with torch.no_grad():
        x = torch.tensor(feature_row[None, ...], dtype=torch.float32, device=device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    pair_scores = {
        INDEX_TO_PAIR[index]: float(prob)
        for index, prob in enumerate(probs)
    }
    pair_scores = normalize_pair_scores(pair_scores, excluded_pairs=excluded_pairs)
    top_scores = topk_pair_scores(pair_scores, topk, excluded_pairs=excluded_pairs)
    number_scores = marginal_number_scores_from_pair_scores(pair_scores)

    return ModelPrediction(
        model_name="torch_gru_pair",
        top1_pair=top_scores[0].pair,
        topk_pairs=top_scores,
        number_scores=number_scores,
        pair_scores=pair_scores,
        meta={
            **meta,
            "hard_excluded_pairs": serialize_pairs(excluded_pairs or []),
        },
    )
