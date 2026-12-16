"""Central configuration for the experiment."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Config:
    # Data
    data_path: str = "data/DOSSPRE_2.0_Binary.csv"
    output_dir: str = "outputs"
    text_col: str = "Requirement"
    label_col: str = "Class"
    positive_label: str = "SR"
    seed: int = 42
    val_size: float = 0.15
    test_size: float = 0.15

    # Training
    max_length: int = 128
    epochs: int = 16
    tfidf_features: int = 3000

    # Transformer encoders (full fine-tuning)
    encoders: dict = field(default_factory=lambda: {
        "DistilBERT": "distilbert-base-uncased",
        "SecureBERT2.0": "cisco-ai/SecureBERT2.0-base",
    })

    # LLMs (QLoRA): name -> (checkpoint, LoRA target modules)
    llms: dict = field(default_factory=lambda: {
        "Phi-3-mini": ("microsoft/Phi-3-mini-4k-instruct", ["qkv_proj", "o_proj"]),
        "Gemma-3-1B": ("google/gemma-3-1b-it", ["q_proj", "v_proj"]),
        "Llama-3.2-3B": ("meta-llama/Llama-3.2-3B-Instruct", ["q_proj", "v_proj"]),
    })

    # Fusion: (ensemble weight, LLM weight), selected on validation only
    fusion_grid: tuple = ((0.5, 0.5), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8))
