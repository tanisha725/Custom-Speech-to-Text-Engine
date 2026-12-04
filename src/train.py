"""
Custom training loop with torch.nn.CTCLoss, plus evaluation and output saving.

Run from the project root:

    python -m src.train                     # train, evaluate, save logs/predictions/checkpoint
    python -m src.train --max-epochs 300    # change the epoch budget
"""

import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data_loader import PROJECT_ROOT, SpeechDataset, collate_batch, download_librispeech_subset
from src.decoder import character_error_rate, greedy_decode
from src.model import SpeechRecognitionModel, count_parameters
from src.tokenizer import BLANK_INDEX

OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
LOG_DIR = os.path.join(OUTPUT_DIR, "training_logs")
PREDICTION_DIR = os.path.join(OUTPUT_DIR, "predictions")
CHECKPOINT_PATH = os.path.join(OUTPUT_DIR, "checkpoints", "model.pt")


def set_seed(seed=42):
    """Fix all random number generators so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    # CTCLoss is not implemented on Apple's MPS backend, so Macs use the CPU.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_full_batch(device):
    """The whole tiny dataset (15 samples) is used as one padded batch."""
    dataset = SpeechDataset()
    batch = collate_batch([dataset[i] for i in range(len(dataset))])
    for key in ("features", "feature_lengths", "targets", "target_lengths"):
        batch[key] = batch[key].to(device)
    return batch


def min_ctc_frames(token_ids):
    """
    Minimum number of output frames CTC needs for a target: one frame per character,
    plus one extra (blank) frame between every pair of identical neighbours
    (e.g. "ll" needs l _ l = 3 frames).
    """
    repeats = sum(1 for a, b in zip(token_ids, token_ids[1:]) if a == b)
    return len(token_ids) + repeats


def check_ctc_lengths(output_lengths, targets, target_lengths):
    """Raise a clear error if any sample has too few output frames for its transcript."""
    start = 0
    for i, (out_len, tgt_len) in enumerate(zip(output_lengths.tolist(), target_lengths.tolist())):
        needed = min_ctc_frames(targets[start:start + tgt_len].tolist())
        if out_len < needed:
            raise ValueError(f"Sample {i}: {out_len} output frames < {needed} required by CTC. "
                             "Reduce the downsampling factor.")
        start += tgt_len


def compute_ctc_loss(model, batch, ctc_loss_fn):
    """
    Forward pass + CTC loss.

    CTCLoss expects:
        log_probs      [T', B, vocab]  log-probabilities, time-major
        targets        [sum(target_lengths)]  flattened label ids (no blanks)
        input_lengths  [B]  valid output frames per sample (after downsampling!)
        target_lengths [B]  characters per sample
    """
    logits, output_lengths = model(batch["features"], batch["feature_lengths"])  # [B, T', V], [B]
    log_probs = F.log_softmax(logits, dim=-1)        # shape: [B, T', V], normalized over vocab
    log_probs = log_probs.permute(1, 0, 2)           # shape: [T', B, V] (CTCLoss wants time first)
    loss = ctc_loss_fn(log_probs, batch["targets"], output_lengths, batch["target_lengths"])
    return loss, logits, output_lengths


def evaluate(model, batch, ctc_loss_fn):
    """Decode every sample and compute exact-match accuracy, CER and the CTC loss."""
    model.eval()
    with torch.no_grad():
        loss, logits, output_lengths = compute_ctc_loss(model, batch, ctc_loss_fn)
    predictions = greedy_decode(logits, output_lengths)
    references = batch["transcripts"]
    rows = [{
        "sample": i + 1,
        "utterance_id": utt_id,
        "ground_truth": ref,
        "prediction": pred,
        "exact_match": ref == pred,
    } for i, (utt_id, ref, pred) in enumerate(zip(batch["utterance_ids"], references, predictions))]
    metrics = {
        "num_samples": len(rows),
        "exact_match_count": sum(r["exact_match"] for r in rows),
        "exact_match_accuracy": sum(r["exact_match"] for r in rows) / len(rows),
        "character_error_rate": character_error_rate(references, predictions),
        "ctc_loss_eval": loss.item(),
    }
    return rows, metrics


def train(max_epochs=1000, learning_rate=1e-3, log_every=25, stop_loss=0.05, seed=42, verbose=True):
    """
    Train on the full batch until every transcript is reproduced exactly and the
    CTC loss is below `stop_loss`, or until `max_epochs` is reached.

    Returns (model, batch, history, ctc_loss_fn) where history is a list of dicts.
    """
    set_seed(seed)
    device = get_device()
    batch = load_full_batch(device)
    model = SpeechRecognitionModel().to(device)

    # blank=0 matches tokenizer.BLANK_INDEX. reduction="mean": each sample's loss is
    # divided by its target length, then averaged over the batch.
    # zero_infinity=False on purpose: an impossible alignment should fail loudly.
    ctc_loss_fn = nn.CTCLoss(blank=BLANK_INDEX, reduction="mean", zero_infinity=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    output_lengths = model.compute_output_lengths(batch["feature_lengths"])
    check_ctc_lengths(output_lengths, batch["targets"], batch["target_lengths"])

    log_lines = []

    def log(message):
        log_lines.append(message)
        if verbose:
            print(message)

    log(f"Device: {device} | samples: {len(batch['transcripts'])} | parameters: {count_parameters(model):,}")
    log(f"Padded feature batch: {tuple(batch['features'].shape)}  [batch, max_frames, n_mels]")
    log(f"Feature lengths: {batch['feature_lengths'].tolist()}")
    log(f"CTC input lengths (after x4 downsampling): {output_lengths.tolist()}")
    log(f"Target lengths: {batch['target_lengths'].tolist()}")

    history, start_time = [], time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        optimizer.zero_grad()                         # 1. clear old gradients
        loss, logits, out_lens = compute_ctc_loss(model, batch, ctc_loss_fn)  # 2. forward + loss
        loss.backward()                               # 3. backpropagation: d(loss)/d(weights)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)  # keep LSTM stable
        optimizer.step()                              # 4. Adam weight update

        # Training-time greedy decode (no extra forward pass) to track exact matches.
        predictions = greedy_decode(logits.detach(), out_lens)
        exact = sum(p == t for p, t in zip(predictions, batch["transcripts"]))
        history.append({"epoch": epoch, "ctc_loss": loss.item(), "grad_norm": grad_norm.item(),
                        "exact_matches": exact, "elapsed_sec": time.time() - start_time})

        if epoch == 1 or epoch % log_every == 0:
            log(f"Epoch {epoch:4d} | CTC loss {loss.item():8.4f} | exact matches {exact:2d}/{len(predictions)}"
                f" | {time.time() - start_time:6.1f}s")
        # `predictions` came from the weights BEFORE optimizer.step(). Before stopping, confirm
        # with a fresh evaluation of the UPDATED weights, which are the weights we keep.
        if exact == len(predictions) and loss.item() < stop_loss:
            _, eval_metrics = evaluate(model, batch, ctc_loss_fn)
            if eval_metrics["exact_match_accuracy"] == 1.0 and eval_metrics["ctc_loss_eval"] < stop_loss:
                log(f"Epoch {epoch:4d} | CTC loss {loss.item():8.4f} | exact matches {exact:2d}/{len(predictions)}"
                    f" | {time.time() - start_time:6.1f}s")
                log(f"Stopping: updated model reproduces all transcripts exactly "
                    f"(eval CTC loss {eval_metrics['ctc_loss_eval']:.4f} < {stop_loss}).")
                break

    log(f"Initial loss: {history[0]['ctc_loss']:.4f} | Final loss: {history[-1]['ctc_loss']:.4f}"
        f" | epochs run: {len(history)}")
    return model, batch, history, ctc_loss_fn, log_lines


def save_training_logs(history, log_lines):
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "loss_history.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    with open(os.path.join(LOG_DIR, "training_log.txt"), "w") as f:
        f.write("\n".join(log_lines) + "\n")
    save_loss_plot(history, os.path.join(LOG_DIR, "loss_curve.png"))


def save_loss_plot(history, path):
    # matplotlib.figure.Figure renders to a file without touching the global backend,
    # so it also works inside a notebook without breaking inline plots.
    from matplotlib.figure import Figure

    epochs = [h["epoch"] for h in history]
    losses = [h["ctc_loss"] for h in history]
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    ax.plot(epochs, losses, color="#1f77b4")
    ax.set_yscale("log")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CTC loss (log scale)")
    ax.set_title("Training CTC loss on 15 LibriSpeech dev-clean samples")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def save_predictions(rows, metrics, history=None):
    os.makedirs(PREDICTION_DIR, exist_ok=True)
    metrics_path = os.path.join(PREDICTION_DIR, "metrics.json")
    if not history and os.path.exists(metrics_path):  # predict.py: keep the training-loss fields
        with open(metrics_path) as f:
            previous = json.load(f)
        metrics = dict(metrics, **{k: previous[k] for k in ("initial_train_loss", "final_train_loss", "epochs_run")
                                   if k in previous})
    if history:
        metrics = dict(metrics, initial_train_loss=history[0]["ctc_loss"],
                       final_train_loss=history[-1]["ctc_loss"], epochs_run=len(history))
    with open(os.path.join(PREDICTION_DIR, "predictions.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(PREDICTION_DIR, "predictions.md"), "w") as f:
        f.write(format_results_table(rows, metrics) + "\n")


def format_results_table(rows, metrics):
    lines = ["| Sample | Ground Truth | Predicted Text | Exact Match |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['sample']} | {r['ground_truth']} | {r['prediction']} | {'Yes' if r['exact_match'] else 'No'} |")
    lines += ["",
              f"Exact-match accuracy: {metrics['exact_match_count']}/{metrics['num_samples']}"
              f" ({100 * metrics['exact_match_accuracy']:.1f}%)",
              f"Character error rate: {100 * metrics['character_error_rate']:.2f}%",
              f"CTC loss (eval mode): {metrics['ctc_loss_eval']:.4f}"]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Overfit a CNN+BiLSTM CTC model on 15 LibriSpeech samples.")
    parser.add_argument("--max-epochs", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    download_librispeech_subset()
    model, batch, history, ctc_loss_fn, log_lines = train(
        max_epochs=args.max_epochs, learning_rate=args.lr, log_every=args.log_every, seed=args.seed)
    rows, metrics = evaluate(model, batch, ctc_loss_fn)

    save_training_logs(history, log_lines)
    save_predictions(rows, metrics, history)
    os.makedirs(os.path.dirname(CHECKPOINT_PATH), exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)

    print("\n" + format_results_table(rows, metrics))
    print(f"\nSaved logs to {os.path.relpath(LOG_DIR, PROJECT_ROOT)}, predictions to "
          f"{os.path.relpath(PREDICTION_DIR, PROJECT_ROOT)}, checkpoint to {os.path.relpath(CHECKPOINT_PATH, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
