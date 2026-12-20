"""Training script for custom PyTorch BERT model.

Task-agnostic: reads config.yaml to determine task (classification or NER),
loads the appropriate dataset, and trains using the custom BERTForTask model.
"""
from __future__ import annotations

import os
import random
import yaml
from typing import Any, Dict

import numpy as np
import torch
from datasets import load_metric
from transformers import (
    TrainingArguments,
    set_seed,
    DataCollatorWithPadding,
)
from transformers.modeling_utils import PreTrainedModel

from .data import get_datasets, get_tokenizer
from .model import BERTForTask


def load_config(path: str = "config.yaml") -> Dict[str, Any]:
    """Load configuration from a YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def compute_metrics_evaluation(
    eval_pred: Any,
    metric_name: str = "accuracy",
) -> Dict[str, float]:
    """Compute evaluation metrics (currently only accuracy)."""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=-1)

    if metric_name == "accuracy":
        metric = load_metric("accuracy")
        return metric.compute(predictions=predictions, references=labels)
    else:
        # fallback
        return {"accuracy": float(np.mean(predictions == labels))}


def main(config_path: str = "config.yaml") -> None:
    """Run the training pipeline."""
    # Load and merge config
    config = load_config(config_path)

    task = config.get("task", "classification")
    model_name = config.get("model_name", "bert-base-uncased")
    max_length = config.get("max_length", 128)
    batch_size = config.get("batch_size", 16)
    learning_rate = config.get("learning_rate", 2e-5)
    epochs = config.get("epochs", 3)
    output_dir = config.get("output_dir", "./output")
    seed = config.get("seed", 42)

    # Set seed for reproducibility
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load datasets and label mappings
    train_dataset, eval_dataset, num_labels, label2id, id2label = get_datasets(
        config
    )

    # Adjust num_labels if dataset provided none (fallback)
    if num_labels is None or num_labels <= 0:
        num_labels = 2  # default binary

    # Build custom PyTorch BERT model
    model = BERTForTask(
        vocab_size=len(get_tokenizer(model_name)),  # will be overridden below
        num_labels=num_labels,
        hidden_size=768,
        num_layers=12,
        num_heads=12,
        task=task,
    )

    # The tokenizer is needed for the data collator
    tokenizer = get_tokenizer(model_name)

    # Update model's tokenizer embedding size to match the HF tokenizer vocab
    # Our model's embeddings are initialized with vocab_size, but we need to
    # resize/adjust them. For simplicity, we'll re-initialize the token embeddings
    # using the HF tokenizer's vocab size.
    model.bert.embeddings.token_embedding = nn.Embedding(
        len(tokenizer), model.bert.embeddings.hidden_size
    ).to(model.bert.embeddings.token_embedding.weight.device)

    # Data collator for padding
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_middle=False,
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        seed=seed,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        report_to=["tensorboard"],
    )

    # Compute metrics function closure
    def compute_metrics(eval_pred):
        return compute_metrics_evaluation(eval_pred, metric_name="accuracy")

    # Note: HuggingFace Trainer works with nn.Module models that have
    # a forward() returning {"loss": ..., "logits": ...} dict,
    # which our BERTForTask already does.
    from transformers import Trainer

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # Train
    trainer.train()

    # Evaluate
    eval_results = trainer.evaluate()
    print("\nEvaluation results:", eval_results)

    # Save model
    os.makedirs(output_dir, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(output_dir, "pytorch_model.bin"))
    print(f"Model saved to {output_dir}")


if __name__ == "__main__":
    main()