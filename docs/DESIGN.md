# Design Document: CNN + BiLSTM + CTC Speech-to-Text (Overfit Test)

**Result.** On 15 LibriSpeech dev-clean utterances (2.5–3.0 s each), the CTC loss fell from 4.416 to 0.024 in 260
full-batch epochs. Greedy decoding reproduces **15/15 transcripts exactly** (CER 0.00 %).

## 1. Architecture
```
log-Mel [B, T, 80] → permute → Conv1d(80→256, k=5, s=2, p=2)+ReLU → Conv1d(256→256, k=5, s=2, p=2)+ReLU
→ permute → 2-layer BiLSTM (256 per direction) [B, T', 512] → Linear [B, T', 29]
```
- **Features:** 16 kHz audio → 80-bin log-Mel (25 ms window, 10 ms hop, 100 frames/s), normalized per Mel bin.
- **CNN:** learns local acoustic patterns and shortens the time axis.
- **BiLSTM:** gives every step context from both directions.
- **Linear:** scores 29 symbols: `[BLANK]`=0, a–z, space, apostrophe.
- **Size:** 3.08 M parameters, all trained from scratch.
- **Padding:** batches are zero-padded and the true lengths kept. After each conv, steps past a sample's valid length
  are masked to zero, and the LSTM input is packed. We verified that each sample gives identical logits alone and
  inside the padded batch.

## 2. Downsampling factor and CTC input lengths
Each conv follows PyTorch's formula `L_out = floor((L_in + 2p − d(k−1) − 1)/s) + 1`. With k=5, p=2, s=2, d=1 this is
`floor((L_in − 1)/2) + 1`. Two layers give a **downsampling factor of 4**: one output step = 40 ms. Example: the longest
clip goes 302 → 151 → 76 steps.

**Why ×4:** CTC needs at least `target_length + #identical adjacent characters` output steps, because a blank must
separate double letters (`l _ l`). Speech runs at about 15 characters/s, and ×4 gives 25 steps/s. The tightest
sample needs 57 steps and gets 74. With ×8, **12 of the 15 samples would be impossible**. Downsampling also makes the
LSTM sequence 4× shorter.

**How the lengths reach CTCLoss:** `model.compute_output_lengths(feature_lengths)` applies the formula above layer by
layer. It reads kernel, stride and padding from the `nn.Conv1d` modules, so it always matches the architecture.
A naive `T // 4` would be off by one for odd lengths (275 → 69, not 68). These per-sample lengths are used as:
- CTC `input_lengths`, so CTC never aligns text to padding;
- the conv masks and the LSTM packing;
- the cut-off for greedy decoding.

A check before training confirms every sample is feasible.

## 3. CTC loss and decoding
```python
log_probs = F.log_softmax(logits, dim=-1).permute(1, 0, 2)   # [T', B, 29]: log-probs, time-major
loss = nn.CTCLoss(blank=0, zero_infinity=False)(log_probs, targets, output_lengths, target_lengths)
```
- `targets` holds all transcripts concatenated (`[648]`, no blanks); `target_lengths` marks the boundaries.
- `zero_infinity=False` makes an impossible alignment fail loudly.
- Training uses Adam (lr 1e-3), gradient clipping at 5.0, seed 42, and stops once the updated model decodes all 15 exactly.
- The **greedy decoder** takes the argmax per step, cuts to the valid length, collapses repeats, *then* removes blanks.
  Real output: `beginn_niing` → "beginning".

## 4. Limitations and next steps
This model memorizes and does not generalize (15 sentences). Next steps:
- train on train-clean-100 with a held-out set;
- add SpecAugment, dropout and LayerNorm;
- use beam search with a language model;
- for on-device use: a streaming (unidirectional) encoder and int8 quantization.
