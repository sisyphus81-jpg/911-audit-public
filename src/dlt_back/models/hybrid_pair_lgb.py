from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier

from ..features.ml_matrix import build_next_feature_row, build_xgb_feature_rows
from ..generate.hard_exclusions import build_back_hard_exclusions, coerce_pair_set, serialize_pairs
from ..generate.topk_pairs import ALL_BACK_PAIRS, marginal_number_scores_from_pair_scores, normalize_pair_scores, topk_pair_scores
from ..types import BackDraw, ModelPrediction
from .lightgbm_pair import build_lightgbm_classifier, predict_from_trained_lightgbm
from .pair_dirichlet import predict_pair_dirichlet


DEFAULT_HYBRID_PAIR_PARAMS = {
    "window": 300,
    "decay": 0.01,
    "gamma": 1.0,
}

DEFAULT_HYBRID_LGB_PARAMS = {
    "n_estimators": 80,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 6,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 2.0,
    "retrain_every": 100,
    "min_train_rows": 200,
}


def fit_lightgbm_pair_model(
    X: np.ndarray,
    y: np.ndarray,
    *,
    random_state: int,
    lgb_params: dict[str, int | float],
) -> tuple[LGBMClassifier, dict[int, int]]:
    unique_classes = sorted(set(int(item) for item in y.tolist()))
    local_to_original = {local_index: original_index for local_index, original_index in enumerate(unique_classes)}
    original_to_local = {original_index: local_index for local_index, original_index in local_to_original.items()}
    encoded_y = np.asarray([original_to_local[int(item)] for item in y.tolist()], dtype=np.int32)

    model = build_lightgbm_classifier(
        random_state=int(random_state),
        n_estimators=int(lgb_params["n_estimators"]),
        learning_rate=float(lgb_params["learning_rate"]),
        num_leaves=int(lgb_params["num_leaves"]),
        max_depth=int(lgb_params["max_depth"]),
        subsample=float(lgb_params["subsample"]),
        colsample_bytree=float(lgb_params["colsample_bytree"]),
        reg_lambda=float(lgb_params["reg_lambda"]),
        num_classes=len(unique_classes),
    )
    model.fit(X, encoded_y)
    return model, local_to_original


def mix_pair_predictions(
    pair_prediction: ModelPrediction,
    lgb_prediction: ModelPrediction,
    *,
    blend: float,
    topk: int,
    meta: dict[str, object] | None = None,
    excluded_pairs: set[tuple[int, int]] | tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> ModelPrediction:
    normalized_excluded_pairs = coerce_pair_set(excluded_pairs)
    if not normalized_excluded_pairs:
        normalized_excluded_pairs = coerce_pair_set(pair_prediction.meta.get("hard_excluded_pairs"))
    if not normalized_excluded_pairs:
        normalized_excluded_pairs = coerce_pair_set(lgb_prediction.meta.get("hard_excluded_pairs"))

    mixed_raw_scores = {
        pair: (1.0 - blend) * pair_prediction.pair_scores.get(pair, 0.0) + blend * lgb_prediction.pair_scores.get(pair, 0.0)
        for pair in ALL_BACK_PAIRS
    }
    mixed_pair_scores = normalize_pair_scores(mixed_raw_scores, excluded_pairs=normalized_excluded_pairs)
    top_scores = topk_pair_scores(mixed_pair_scores, topk, excluded_pairs=normalized_excluded_pairs)
    number_scores = marginal_number_scores_from_pair_scores(mixed_pair_scores)

    return ModelPrediction(
        model_name="hybrid_pair_lgb",
        top1_pair=top_scores[0].pair,
        topk_pairs=top_scores,
        number_scores=number_scores,
        pair_scores=mixed_pair_scores,
        meta={
            **(meta or {}),
            "hard_excluded_pairs": serialize_pairs(normalized_excluded_pairs),
        },
    )


def build_hybrid_pair_lgb_prediction(
    draws: list[BackDraw],
    *,
    min_train_draws: int,
    topk: int,
    random_state: int,
    blend: float,
    pair_params: dict[str, int | float],
    lgb_params: dict[str, int | float],
) -> ModelPrediction:
    excluded_pairs = build_back_hard_exclusions([draw.back_numbers for draw in draws])
    X, y, _issue_ids, _feature_names = build_xgb_feature_rows(draws, min_train_draws=min_train_draws)
    min_train_rows = int(lgb_params.get("min_train_rows", 1))
    if len(X) < max(1, min_train_rows):
        raise ValueError("not enough feature rows for hybrid_pair_lgb prediction")

    model, class_index_map = fit_lightgbm_pair_model(
        X,
        y,
        random_state=random_state,
        lgb_params=lgb_params,
    )
    next_feature_row, _feature_names, next_draw_date = build_next_feature_row(draws)
    lgb_prediction = predict_from_trained_lightgbm(
        model,
        next_feature_row,
        topk=topk,
        class_index_map=class_index_map,
        meta={"source": "lightgbm_pair"},
        excluded_pairs=excluded_pairs,
    )

    pair_prediction = predict_pair_dirichlet(
        [draw.back_numbers for draw in draws],
        window=int(pair_params["window"]),
        decay=float(pair_params["decay"]),
        gamma=float(pair_params["gamma"]),
        topk=topk,
    )
    return mix_pair_predictions(
        pair_prediction,
        lgb_prediction,
        blend=blend,
        topk=topk,
        excluded_pairs=excluded_pairs,
        meta={
            "blend": blend,
            "pair_params": dict(pair_params),
            "lgb_params": dict(lgb_params),
            "estimated_next_draw_date": next_draw_date,
        },
    )
