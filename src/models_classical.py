"""Shared Hugging Face helpers."""
import numpy as np
import torch
from datasets import Dataset
from transformers import TrainingArguments


def tokenize_frame(tokenizer, df, max_length: int) -> Dataset:
    ds = Dataset.from_dict({"text": df["text"].tolist(), "label": df["y"].tolist()})
    return ds.map(lambda b: tokenizer(b["text"], padding="max_length",
                                      truncation=True, max_length=max_length),
                  batched=True)


def trainer_probs(trainer, dataset) -> np.ndarray:
    logits = torch.tensor(trainer.predict(dataset).predictions)
    return torch.softmax(logits, dim=1)[:, 1].numpy()


def make_args(out_dir: str, epochs: int, seed: int, batch_size: int,
              lr: float, grad_accum: int = 1) -> TrainingArguments:
    return TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        save_strategy="no",
        logging_strategy="epoch",
        fp16=torch.cuda.is_available(),
        seed=seed,
        report_to="none",
    )
