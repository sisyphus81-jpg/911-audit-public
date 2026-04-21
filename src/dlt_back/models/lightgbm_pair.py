from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier

from ..features.ml_matrix import INDEX_TO_PAIR
from ..generate.hard_exclusions import serialize_pairs
from ..generate.topk_pairs import marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores
from ..types import ModelPrediction


def build_lightgbm_classifier(
    *,
    random_state: int,
    n_estimators: int,
    learning_rate: float,
    num_leaves: int,
    max_depth: int,
    subsample: float,
    colsample_bytree: float,
    reg_lambda: float,
    num_classes: int,
) -> LGBMClassifier:
    return LGBMClassifier(
        objective="multiclass",
        num_class=int(num_classes),
        n_estimators=int(n_estimators),
        learning_rate=float(learning_rate),
        num_leaves=int(num_leaves),
        max_depth=int(max_depth),
        subsample=float(subsample),
        colsample_bytree=float(colsample_bytree),
        reg_lambda=float(reg_lambda),
        random_state=int(random_state),
        n_jobs=10,
        verbosity=-1,
    )


def predict_from_trained_lightgbm(
    model: LGBMClassifier,
    feature_row: np.ndarray,
    *,
    topk: int,
    class_index_map: dict[int, int],
    meta: dict[str, object],
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> ModelPrediction:
    probs = model.predict_proba(feature_row.reshape(1, -1))[0]
    pair_scores = {pair: 0.0 for pair in INDEX_TO_PAIR.values()}
    for local_index, prob in enumerate(probs):
        original_index = class_index_map[local_index]
        pair_scores[INDEX_TO_PAIR[original_index]] = float(prob)
    pair_scores = normalize_pair_scores(pair_scores, excluded_pairs=excluded_pairs)
    top_scores = topk_pair_scores(pair_scores, topk, excluded_pairs=excluded_pairs)
    number_scores = marginal_number_scores_from_pair_scores(pair_scores)

    return ModelPrediction(
        model_name="lightgbm_pair",
        top1_pair=top_scores[0].pair,
        topk_pairs=top_scores,
        number_scores=number_scores,
        pair_scores=pair_scores,
        meta={
            **meta,
            "hard_excluded_pairs": serialize_pairs(excluded_pairs or []),
        },
    )
