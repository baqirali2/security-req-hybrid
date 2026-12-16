"""QLoRA fine-tuning of LLMs as binary sequence classifiers."""
import gc
import shutil
import tempfile

import numpy as np
import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          BitsAndBytesConfig, Trainer)

from .config import Config
from .hf_utils import make_args, tokenize_frame


def _bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )


@torch.no_grad()
def predict_proba(model, tokenizer, texts, max_length: int, batch_size: int = 16) -> np.ndarray:
    model.eval()
    probs = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True,
                        truncation=True, max_length=max_length).to(model.device)
        logits = model(**enc).logits.float()
        probs.extend(torch.softmax(logits, dim=-1)[:, 1].cpu().tolist())
    return np.array(probs)


def run_llm(name: str, checkpoint: str, target_modules, train, val, test, cfg: Config):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, quantization_config=_bnb_config(), num_labels=2, device_map="auto")
    model.config.pad_token_id = tokenizer.pad_token_id
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
        task_type="SEQ_CLS", target_modules=target_modules))
    model.print_trainable_parameters()

    tmp_dir = tempfile.mkdtemp()
    args = make_args(tmp_dir, cfg.epochs, cfg.seed, batch_size=8, lr=2e-4, grad_accum=2)
    Trainer(model=model, args=args,
            train_dataset=tokenize_frame(tokenizer, train, cfg.max_length)).train()

    val_p = predict_proba(model, tokenizer, val["text"].tolist(), cfg.max_length)
    test_p = predict_proba(model, tokenizer, test["text"].tolist(), cfg.max_length)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"[llm] {name} done")
    return val_p, test_p
