"""Fine-tune plain pretrained RoBERTa using only the coursework train/dev split.

Run from the repository root: .venv/bin/python experiments/p3_transformer.py
Reference MPS run (seed 0): dev macro-F1 0.681657, 0.718705, 0.720653;
final train macro-F1 0.869253; training plus dev evaluation took 561.2 seconds.
The saved checkpoint is always epoch 3, and test data is never loaded.
"""

import csv
import random
import sys
import time
from pathlib import Path

# Import the coursework helpers before libraries that may import Python's `code`.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import code as cw

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)


SEED = 0
CHECKPOINT = "roberta-base"  # Pretraining only; no sentiment fine-tuning.
LABELS = ["positive", "negative", "neutral"]
BATCH_SIZE = 32
MAX_LENGTH = 128
EPOCHS = 3
CACHE_DIR = ROOT / "experiments" / "cache"
MODEL_DIR = CACHE_DIR / "roberta_sentiment"


def set_seeds():
    """Fix the random seeds, including the shuffled training batches."""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def print_scores(name, gold, predictions):
    """Use the coursework's own precision, recall and F1 implementation."""
    scores = cw.per_class_scores(gold, predictions)
    print(f"{name}: macro-F1={scores['macro'][2]:.6f}", flush=True)
    for label in LABELS + ["macro"]:
        precision, recall, f1 = scores[label]
        print(f"  {label:8s} P={precision:.6f} R={recall:.6f} F1={f1:.6f}",
              flush=True)
    return scores


def predict_roberta(model, tokenizer, texts):
    """Predict labels in input order, without gradients or dropout."""
    device = next(model.parameters()).device
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BATCH_SIZE):
            batch = tokenizer(
                texts[start:start + BATCH_SIZE], padding=True,
                truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
            )
            batch = {key: value.to(device) for key, value in batch.items()}
            ids = model(**batch).logits.argmax(dim=1).cpu().tolist()
            predictions.extend(model.config.id2label[index] for index in ids)
    return predictions


def finetune_roberta(train_texts, train_labels, dev_texts=None, dev_labels=None):
    """Train for three epochs and return the final model and tokenizer.

    Dev labels are used only for reporting: they never enter the optimiser or
    select a checkpoint. All model parameters, including the new head, are trained.
    """
    if (dev_texts is None) != (dev_labels is None):
        raise ValueError("Supply both dev texts and dev labels, or neither.")
    set_seeds()
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Checkpoint: {CHECKPOINT}; device: {device}; seed: {SEED}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT)
    label2id = {label: index for index, label in enumerate(LABELS)}
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, num_labels=len(LABELS), label2id=label2id,
        id2label={index: label for label, index in label2id.items()},
    ).to(device)

    # Tokenise once; the small dataset fits comfortably in host memory.
    encoded = tokenizer(train_texts, padding="max_length", truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt")
    targets = torch.tensor([label2id[label] for label in train_labels])
    dataset = TensorDataset(encoded["input_ids"], encoded["attention_mask"], targets)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True,
                        generator=generator, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = EPOCHS * len(loader)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps,
    )
    print(f"Training: {len(dataset)} sentences, {EPOCHS} epochs, "
          f"{total_steps} steps, batch size {BATCH_SIZE}, max length {MAX_LENGTH}",
          flush=True)
    start_time = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model.train()  # Evaluation below disables dropout; re-enable each epoch.
        loss_sum = 0.0
        for step, (input_ids, attention_mask, labels) in enumerate(loader, start=1):
            optimizer.zero_grad(set_to_none=True)
            loss = model(input_ids=input_ids.to(device),
                         attention_mask=attention_mask.to(device),
                         labels=labels.to(device)).loss
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item()
            if step % 25 == 0 or step == len(loader):
                elapsed = time.perf_counter() - start_time
                print(f"Epoch {epoch}/{EPOCHS}, step {step}/{len(loader)}, "
                      f"mean loss={loss_sum / step:.4f}, elapsed={elapsed:.1f}s",
                      flush=True)
        if dev_texts is not None:
            predictions = predict_roberta(model, tokenizer, dev_texts)
            print_scores(f"Dev epoch {epoch}", dev_labels, predictions)

    elapsed = time.perf_counter() - start_time
    print(f"Total training time (including dev evaluation): {elapsed:.1f}s "
          f"({elapsed / 60:.2f} minutes)", flush=True)
    if elapsed > 40 * 60:
        print("roberta-base exceeded 40 minutes; consider distilroberta-base.",
              flush=True)
    return model, tokenizer


def main():
    start_time = time.perf_counter()
    rows = cw.load_tsv(cw.TRAIN_FILE)
    train, dev = cw.split_train_dev(rows)
    print(f"Split: {len(train)} train / {len(dev)} dev; test data is not loaded.",
          flush=True)
    train_texts = [row[1] for row in train]
    train_labels = [row[2] for row in train]
    dev_texts = [row[1] for row in dev]
    dev_labels = [row[2] for row in dev]
    model, tokenizer = finetune_roberta(train_texts, train_labels,
                                      dev_texts, dev_labels)

    # Always save epoch 3, regardless of the dev scores of earlier epochs.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    predictions = predict_roberta(model, tokenizer, dev_texts)
    prediction_path = CACHE_DIR / "roberta_dev_preds.tsv"
    with prediction_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["id", "gold", "pred"])
        for row, prediction in zip(dev, predictions):
            writer.writerow([row[0], row[2], prediction])
    print_scores("Train (final epoch)", train_labels,
                 predict_roberta(model, tokenizer, train_texts))
    print(f"Saved final model: {MODEL_DIR}", flush=True)
    print(f"Saved dev predictions: {prediction_path}", flush=True)
    print(f"Total experiment time: {time.perf_counter() - start_time:.1f}s",
          flush=True)


if __name__ == "__main__":
    main()
