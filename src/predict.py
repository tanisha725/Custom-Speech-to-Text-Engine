"""
Load the trained checkpoint and regenerate predictions for the 15 samples.

    python -m src.predict

Requires outputs/checkpoints/model.pt (created by `python -m src.train`).
"""

import os

import torch
import torch.nn as nn

from src.model import SpeechRecognitionModel
from src.tokenizer import BLANK_INDEX
from src.train import (CHECKPOINT_PATH, evaluate, format_results_table,
                       get_device, load_full_batch, save_predictions)


def main():
    if not os.path.exists(CHECKPOINT_PATH):
        raise FileNotFoundError(f"{CHECKPOINT_PATH} not found. Train first with `python -m src.train`.")
    device = get_device()
    model = SpeechRecognitionModel().to(device)
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location=device))
    batch = load_full_batch(device)
    rows, metrics = evaluate(model, batch, nn.CTCLoss(blank=BLANK_INDEX, reduction="mean"))
    save_predictions(rows, metrics)
    print(format_results_table(rows, metrics))
    print("\nSaved to outputs/predictions/")


if __name__ == "__main__":
    main()
