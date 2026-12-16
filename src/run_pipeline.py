"""Post-hoc explanation generation and automatic scoring.

The explainer receives a label that was ALREADY decided by the hybrid model.
It justifies that label; it does not predict again. Explanations are post-hoc
and do not reveal the classifier's internal reasoning.
"""
import gc

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# Template-based reference sentences (NOT human-written gold explanations).
REFERENCE = {
    1: "This involves protecting data, access, or system integrity.",
    0: "This does not involve security, access control, or data protection.",
}


def build_prompt(requirement: str, label: str) -> str:
    return (
        "You are a software requirements analyst. 'SR' stands for Security Requirement "
        "and 'NSR' stands for Non-Security Requirement.\n"
        f"Explain why the following requirement is classified as {label}.\n"
        f'Requirement: "{requirement}"\nExplanation:'
    )


def generate_explanations(checkpoint: str, texts, labels, max_new_tokens: int = 150):
    """labels are the hybrid model's predictions (1 = SR, 0 = NSR)."""
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, quantization_config=bnb, device_map="auto")
    model.eval()

    outputs = []
    for text, label in zip(texts, labels):
        prompt = build_prompt(text, "SR" if label == 1 else "NSR")
        enc = tokenizer(prompt, return_tensors="pt", truncation=True,
                        max_length=256).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False)
        new_tokens = out[0][enc["input_ids"].shape[1]:]
        outputs.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return outputs


def score_explanations(explanations, y_true, y_pred) -> dict:
    """Automatic scores. Definitions are deliberately simple and documented:
      semantic_similarity  cosine similarity to the template reference of the TRUE class
      label_correctness    hybrid prediction equals ground truth
      completeness         explanation contains more than three words
    """
    encoder = SentenceTransformer("all-MiniLM-L6-v2")
    refs = [REFERENCE[int(y)] for y in y_true]
    sims = util.cos_sim(encoder.encode(explanations, convert_to_tensor=True),
                        encoder.encode(refs, convert_to_tensor=True)).diagonal()
    return {
        "semantic_similarity": float(sims.mean()),
        "label_correctness": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "completeness": float(np.mean([len(e.split()) > 3 for e in explanations])),
    }
