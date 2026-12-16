"""Full fine-tuning of encoder models."""
import gc
import shutil
import tempfile

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer

from .config import Config
from .hf_utils import make_args, tokenize_frame, trainer_probs


def run_encoder(name: str, checkpoint: str, train, val, test, cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)
    tmp_dir = tempfile.mkdtemp()
    args = make_args(tmp_dir, cfg.epochs, cfg.seed, batch_size=16, lr=5e-5)

    trainer = Trainer(model=model, args=args,
                      train_dataset=tokenize_frame(tokenizer, train, cfg.max_length))
    trainer.train()

    val_p = trainer_probs(trainer, tokenize_frame(tokenizer, val, cfg.max_length))
    test_p = trainer_probs(trainer, tokenize_frame(tokenizer, test, cfg.max_length))

    del model, trainer
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[encoder] {name} done")
    return val_p, test_p
