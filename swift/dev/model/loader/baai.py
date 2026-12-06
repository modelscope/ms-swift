# Copyright (c) ModelScope Contributors. All rights reserved.
"""Loaders for the BAAI families; ``bge_reranker`` pins ``task_type='reranker'`` (a user
``--task_type`` still overrides)."""

from __future__ import annotations

from .base import ModelLoader, register_model


@register_model
class BgeRerankerLoader(ModelLoader):
    model_type = "bge_reranker"
    model_cls = "transformers:AutoModelForSequenceClassification"
    architectures = ["XLMRobertaForSequenceClassification"]
    template = "bge_reranker"
    task_type = "reranker"
    tags = ["reranker"]
    models = [
        "BAAI/bge-reranker-base",
        "BAAI/bge-reranker-v2-m3",
        "BAAI/bge-reranker-large",
    ]
