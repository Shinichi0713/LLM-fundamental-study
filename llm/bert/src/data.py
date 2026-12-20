"""Data loading and preprocessing for modern BERT fine-tuning."""
from __future__ import annotations

import os
from typing import Any, Dict, Tuple

from datasets import load_dataset, load_metric
from transformers import AutoTokenizer

from .config import CONFIG  # we will import config; better to pass config dict


def get_tokenizer(model_name: str) -> AutoTokenizer:
    """Return the AutoTokenizer for the given model name."""
    from transformers import AutoTokenizer as _AutoTokenizer
    return _AutoTokenizer.from_pretrained(model_name)


def _preprocess_function_examples(
    examples: Dict[str, Any],
    tokenizer: AutoTokenizer,
    max_length: int,
    task: str,
) -> Dict[str, Any]:
    """Tokenize examples and prepare labels depending on task."""
    # For sequence classification (e.g., SST-2)
    if task == "classification":
        # Assume the dataset has a column named "label"
        texts = examples["sentence"] if "sentence" in examples else examples["text"]
        tokenized = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
        # Ensure label column exists
        if "label" in examples:
            tokenized["labels"] = examples["label"]
        return tokenized
    # For token-level tasks (e.g., NER)
    elif task == "ner":
        # Expect columns: tokens, ner_tags (list of labels per token)
        # We'll tokenize words and align labels.
        # This is a simplified version; real usage may need alignment.
        word_examples = tokenizer(
            examples["tokens"],
            truncation=True,
            max_length=max_length,
            is_split_into_words=True,
        )
        labels = []
        for i, label_seq in enumerate(examples["ner_tags"]):
            word_ids = word_examples.word_ids(batch_index=i)
            previous_word_id = None
            label_ids = []
            for word_id in word_ids:
                if word_id is None:
                    label_ids.append(-100)  # ignore token
                elif word_id != previous_word_id:
                    # Map word_id to label
                    try:
                        label_id = label_seq[word_id]
                    except Exception:
                        label_id = -100
                    label_ids.append(label_id)
                else:
                    # Special case: subword continuation, assign -100
                    label_ids.append(-100)
                previous_word_id = word_id
            labels.append(label_ids)
        word_examples["labels"] = labels
        return word_examples
    else:
        raise ValueError(f"Unsupported task: {task}")


def get_datasets(
    config: Dict[str, Any],
) -> Tuple[Any, Any, int, Dict[str, int], Dict[int, str]]:
    """
    Load and tokenize datasets based on config.

    Returns:
        train_dataset, eval_dataset, num_labels, label2id, id2label
    """
    task = config.get("task", "classification")
    model_name = config.get("model_name", "bert-base-uncased")
    max_length = config.get("max_length", 128)

    tokenizer = get_tokenizer(model_name)

    # Load raw dataset
    dataset_name = config.get("dataset_name", "sst2")
    if task == "classification":
        # Many classification datasets in HuggingFace Hub
        raw_datasets = load_dataset(dataset_name)
        # Determine number of labels and mapping
        # For SST-2, the dataset has a 'label' column with 0/1
        # We'll infer from the dataset features
        label_feature = raw_datasets["train"].features.get("label")
        if label_feature is not None:
            label2id = {i: str(i) for i in range(label_feature.num_classes)}
            id2label = {str(i): i for i in range(label_feature.num_classes)}
            num_labels = label_feature.num_classes
        else:
            # fallback: assume binary
            num_labels = 2
            label2id = {0: "0", 1: "1"}
            id2label = {"0": 0, "1": 1}
        # Tokenize
        train_dataset = raw_datasets["train"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        )
        eval_dataset = raw_datasets["validation"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        ) if "validation" in raw_datasets.keys() else raw_datasets["test"].map(
            lambda ex: _prepress_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        )  # fix typo below
        # fix typo
        eval_dataset = raw_datasets["validation"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        ) if "validation" in raw_datasets.keys() else raw_datasets["test"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        )
        return train_dataset, eval_dataset, num_labels, label2id, id2label
    elif task == "ner":
        # For NER, we assume dataset like conll2003
        raw_datasets = load_dataset(dataset_name)
        # Features may include tokens and ner_tags
        # We'll tokenize similarly
        # Placeholder: return simple structures
        num_labels = config.get("num_labels", 9)  # CoNLL-2003 has 9 tags
        label2id = config.get("label2id", {i: f"B-{i}" for i in range(num_labels)})
        id2label = config.get("id2label", {f"B-{i}": i for i in range(num_labels)})
        # Tokenize train/eval
        train_dataset = raw_datasets["train"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        )
        eval_dataset = raw_datasets["validation"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        ) if "validation" in raw_datasets.keys() else raw_datasets["test"].map(
            lambda ex: _preprocess_function_examples(ex, tokenizer, max_length, task),
            batched=True,
        )
        return train_dataset, eval_dataset, num_labels, label2id, id2label
    else:
        raise ValueError(f"Unsupported task: {task}")