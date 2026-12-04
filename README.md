# Speech-to-Text From Scratch: CNN + BiLSTM + CTC

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tanisha725/Custom-Speech-to-Text-Engine/blob/main/notebooks/speech_to_text.ipynb)

A small end-to-end speech recognition pipeline written from scratch in PyTorch. It turns raw 16 kHz audio into
log-Mel spectrograms, shortens the sequence with strided 1D convolutions, models it with a bidirectional LSTM, trains
with **CTC loss**, and decodes with a hand-written **greedy CTC decoder**. It uses no pretrained weights and no
high-level speech APIs.

**Verified result:** the model overfits 15 real LibriSpeech dev-clean utterances and reproduces **15/15 transcripts
exactly** (CER 0.00 %). The CTC loss falls from **4.416 to 0.024** in **260 epochs** (~25 s on a laptop CPU).

---

## 1. Problem Statement and Objective

Speech recognition maps a long sequence of audio frames (100 per second) to a much shorter sequence of characters,
**without knowing which frame belongs to which character**. CTC (Connectionist Temporal Classification) solves this
alignment problem.

The assignment is an **"overfit test"**: build the architecture yourself and make it memorize 10–20 samples
perfectly. Generalization is not the goal. A perfect overfit shows that the data pipeline, padding, temporal
downsampling, sequence lengths and loss function are all mathematically correct. If any of them were wrong
(e.g. wrong `input_lengths`, wrong blank index, wrong tensor layout), the loss would not reach ~0 or the decoded
text would not match.

## 2. Key Features

- Reproducible download of a 15-utterance LibriSpeech dev-clean subset (streams the archive, ~few MB)
- Log-Mel spectrogram features with per-utterance normalization
- Character tokenizer: `[BLANK]`, `a–z`, space, apostrophe (29 classes)
- Custom 1D-CNN (×4 temporal downsampling) + 2-layer BiLSTM + Linear model (3.08 M parameters)
- Exact output-length calculation from the Conv1d formula, used as CTC `input_lengths`
- Padding-safe model: conv-output masking + packed LSTM sequences (verified: padded and unpadded outputs are identical)
- Custom full-batch training loop with `nn.CTCLoss`, gradient clipping and a fixed seed
- Hand-written greedy CTC decoder, exact-match accuracy and character error rate (CER)
- Saved logs, loss curve, predictions table and metrics
- A **self-contained Colab/Jupyter notebook**, executed with real outputs: upload the single `.ipynb` to Colab and click *Run all*

## 3. Technologies Used

| Purpose | Library |
|---|---|
| Model, training, CTC loss | PyTorch (`torch.nn.Conv1d`, `nn.LSTM`, `nn.CTCLoss`) |
| Mel-spectrogram | torchaudio (`transforms.MelSpectrogram`) |
| Reading FLAC audio | soundfile |
| Plots | matplotlib |
| Notebook | Jupyter |

Python 3.13 and torch 2.15 were used for the results below. Any recent Python 3.10+ / torch 2.x should work.

## 4. Project Structure

```
.
├── data/
│   └── README.md               # dataset source and the exact 15 utterances (audio is downloaded, not committed)
├── notebooks/
│   └── speech_to_text.ipynb    # main deliverable: self-contained walkthrough (runs alone in Colab), executed with real outputs
├── src/
│   ├── __init__.py
│   ├── data_loader.py          # download subset, load audio, log-Mel features, Dataset, padding collate_fn
│   ├── tokenizer.py            # vocabulary, text_to_tokens(), tokens_to_text(), normalize_text()
│   ├── model.py                # CNN + BiLSTM + Linear model and exact output-length formula
│   ├── decoder.py              # greedy CTC decoder, edit distance, CER
│   ├── train.py                # training loop with CTCLoss, evaluation, saving logs/predictions
│   └── predict.py              # reload the saved checkpoint and regenerate predictions
├── outputs/
│   ├── training_logs/          # training_log.txt, loss_history.csv (every epoch), loss_curve.png
│   ├── predictions/            # predictions.md / .csv (table), metrics.json
│   └── checkpoints/            # model.pt (created by training, git-ignored)
├── docs/
│   ├── DESIGN.md               # one-page design document
│   └── INTERVIEW_GUIDE.md      # explanations and likely interview questions
├── requirements.txt
├── .gitignore
└── README.md
```

## 5. Dataset

- **Source:** [LibriSpeech](https://www.openslr.org/12) `dev-clean` (OpenSLR resource 12, CC BY 4.0), 16 kHz read English.
- **Samples:** **15** real utterances with their original transcripts, 2.46–3.01 s each (41.5 s in total).
- **Selection (reproducible):** `python -m src.data_loader` streams `dev-clean.tar.gz`, stops after 100 complete
  utterances, and keeps the 15 shortest that are at least 2 s long. Short clips keep CPU training fast. The full
  list is in [data/README.md](data/README.md).
- Nothing is synthesized: all audio and transcripts come from LibriSpeech.

## 6. Data Preprocessing Workflow

```
FLAC file ──soundfile──> waveform [num_samples] (float32, 16 kHz, mono)
          ──MelSpectrogram(n_fft=400, hop=160, n_mels=80)──> [80, T]   (T = 1 + num_samples // 160)
          ──log(x + 1e-6)──> per-bin mean/std normalization ──transpose──> [T, 80]
transcript ──lowercase, remove unsupported chars──> token ids [num_chars]
15 samples ──collate_batch (zero-pad to longest)──> features [15, 302, 80] + feature_lengths [15]
                                                  targets [648] (concatenated) + target_lengths [15]
```

- **Why Mel-spectrograms?** Raw audio is 16,000 numbers per second, and the useful information is in frequencies.
  A Mel-spectrogram summarizes each 25 ms window (every 10 ms) as energies in 80 bands spaced like human hearing.
- **Why log + normalize?** Energies span many orders of magnitude, and the log compresses them. Per-bin normalization
  removes loudness differences between recordings and helps optimization.
- **Padding:** features are zero-padded at the end (0 is the mean after normalization). The **true lengths are
  kept**, because CTC must know where each sample really ends.

## 7. Character Tokenizer

| Id | Symbol |
|---|---|
| 0 | `[BLANK]` (CTC blank) |
| 1–26 | `a`–`z` |
| 27 | space |
| 28 | `'` |

- `text_to_tokens("He didn't")` → `[8, 5, 27, 4, 9, 4, 14, 28, 20]`. `tokens_to_text()` maps ids back and skips blanks.
- **Why a blank token?** The model outputs one symbol per time step, and CTC merges identical neighbours. Without a
  blank, the double "l" in "hello" could never be produced (`l l` → `l`). With a blank, `l _ l` keeps both.
  The blank also lets the model output "nothing new" during silence.
- The blank sits at index 0 to match `nn.CTCLoss(blank=0)`. Targets never contain it.
- **Unsupported characters** (digits, punctuation) are removed by `normalize_text()`, which also returns the list of
  removed characters. The dataset prints them if any exist. LibriSpeech only contains A–Z, `'` and space, so nothing
  was removed for our 15 samples.

## 8. Model Architecture

```
Raw Audio (16 kHz waveform)
    |
    v
Log-Mel Spectrogram ..................... [B, T, 80]
    |  permute(0, 2, 1)                   [B, 80, T]      Conv1d expects [batch, channels, time]
    v
Conv1d 80->256, k=5, stride=2, pad=2 + ReLU   [B, 256, T1]   T1 = floor((T  - 1) / 2) + 1
    |
    v
Conv1d 256->256, k=5, stride=2, pad=2 + ReLU  [B, 256, T']   T' = floor((T1 - 1) / 2) + 1   (time ÷ 4)
    |  permute(0, 2, 1)                   [B, T', 256]    LSTM (batch_first) expects [batch, time, features]
    v
BiLSTM, 2 layers, 256 per direction ..... [B, T', 512]   (packed with the true lengths T')
    |
    v
Linear 512 -> 29 ......................... [B, T', 29]    character logits
    |
    +--> log_softmax -> permute to [T', B, 29] -> CTC loss (training)
    |
    v
Greedy CTC Decoder (argmax -> collapse repeats -> remove blanks)
    |
    v
Predicted Transcript
```

- **CNN:** each conv looks at 5 neighbouring frames and learns local acoustic patterns (formant shapes, onsets).
  Its **stride of 2** keeps every second position, which halves the time axis.
- **BiLSTM:** reads the shortened sequence forwards and backwards, so every output step knows what came before and
  after. This matters because the sound of a character depends on its neighbours.
- **Linear:** turns each 512-dim vector into 29 scores, one per vocabulary symbol.
- **Padding safety:** after each conv, steps beyond a sample's valid length are multiplied by 0. Otherwise padded
  steps become `ReLU(bias) ≠ 0`, and the next conv would mix them into the last real frames. The LSTM receives a
  packed sequence, so its backward direction starts at the last real frame. The notebook verifies that each sample
  produces identical logits alone and inside the padded batch.

### Tensor dimensions at every stage (actual values for our batch)

| Stage | Shape |
|---|---|
| Padded features | `[15, 302, 80]` |
| After permute (Conv1d input) | `[15, 80, 302]` |
| After conv1 | `[15, 256, 151]` |
| After conv2 | `[15, 256, 76]` |
| LSTM input | `[15, 76, 256]` |
| LSTM output | `[15, 76, 512]` |
| Logits | `[15, 76, 29]` |
| CTC `log_probs` | `[76, 15, 29]` |
| CTC `targets` | `[648]` |
| CTC `input_lengths` / `target_lengths` | `[15]` / `[15]` |

## 9. Temporal Downsampling

PyTorch Conv1d output length: `L_out = floor((L_in + 2·padding − dilation·(kernel_size − 1) − 1) / stride) + 1`.
With `kernel_size=5, padding=2, stride=2, dilation=1` this is `floor((L_in − 1)/2) + 1`.
Two layers give a **downsampling factor of 4**: each output step covers 40 ms (25 steps per second).

**Example (real sample 2, "the walls of the rooms were discordantly papered", 2.745 s):**
43,920 samples → `1 + 43920 // 160 = 275` Mel frames → conv1: `floor(274/2)+1 = 138` → conv2: `floor(137/2)+1 = 69`
output steps. A naive `275 // 4 = 68` would be **wrong by one**. That is why the code applies the exact formula.

`model.compute_output_lengths()` applies the formula layer by layer, reading kernel/stride/padding from the actual
`nn.Conv1d` modules, so it always matches the architecture. The result is passed to CTC as `input_lengths`.

**Why downsample at all, and why ×4?**
- It makes the LSTM sequence 4× shorter, which saves memory and time (the PDF requires it).
- But CTC needs enough steps: at least `target_length + number of identical adjacent characters` (a blank must sit
  between double letters). Our tightest sample needs 57 steps and gets 74. With ×8, **12 of our 15 samples would
  have fewer steps than CTC needs**, so the loss would be infinite. ×4 is the largest power of two that works here.
- Training checks this for every sample before it starts and raises a clear error if any sample has too few steps.

## 10. CTC Loss in Simple Words

We don't know which 40 ms step corresponds to which letter. CTC considers **every possible alignment** of the
transcript to the steps. For example, "hi" over 4 steps could be `hh_i`, `h_ii`, `_hi_` and so on. Each alignment
collapses to "hi" after merging repeats and removing blanks. CTC adds up the probabilities of all of them with
dynamic programming, and the loss is `−log(total probability)`. Training raises the probability of the correct
transcript without any frame-level labels.

Exactly how it is called in [src/train.py](src/train.py):

```python
logits, output_lengths = model(features, feature_lengths)   # [B, T', 29], [B]
log_probs = F.log_softmax(logits, dim=-1)                    # [B, T', 29] log-probabilities over the vocabulary
log_probs = log_probs.permute(1, 0, 2)                       # [T', B, 29] CTCLoss expects time first
loss = nn.CTCLoss(blank=0, reduction="mean", zero_infinity=False)(
    log_probs, targets, output_lengths, target_lengths)      # targets: [sum(target_lengths)] flattened
```

- **`log_softmax`:** CTCLoss expects log-probabilities. Working in log space turns products of many small
  probabilities into sums, which avoids numerical underflow.
- **Flattened targets:** all 15 transcripts are concatenated into one 1-D tensor of 648 ids, with no padding.
  `target_lengths` tells CTC where each transcript starts and ends.
- **`input_lengths` = downsampled lengths**, not Mel-frame counts and not the padded length 76. Otherwise CTC
  would try to align text to padding.
- **`reduction="mean"`:** each sample's loss is divided by its target length, then averaged over the batch.
- **`zero_infinity=False`:** an impossible alignment raises a visible `inf` instead of being hidden.

## 11. Training Workflow

```
for epoch in 1..1000:
    optimizer.zero_grad()                 # clear old gradients
    loss = compute_ctc_loss(model, batch) # forward pass + CTC
    loss.backward()                       # backpropagation
    clip_grad_norm_(params, 5.0)          # protect the LSTM from exploding gradients
    optimizer.step()                      # Adam (lr 1e-3) updates weights
    log loss + greedy-decode exact matches
    stop if all 15 decoded exactly AND loss < 0.05 (re-checked on the updated weights)
```

- **Full batch:** all 15 samples are processed in every step. **Seed 42** makes the run reproducible (two runs gave
  identical losses).
- **Device:** CPU (or CUDA if available). Apple MPS is not used because `CTCLoss` is not implemented there.

## 12. Greedy Decoding

1. `argmax` over the 29 classes at every step
2. keep only the first `T'_i` (valid) steps of sample `i`
3. **collapse** consecutive repeats
4. **remove** blanks
5. map ids to characters

Toy example: `h h _ e l l _ l o o _` → collapse → `h _ e l _ l o _` → remove blanks → **`hello`**.
Order matters: removing blanks first gives `h e l l l o` → `helo` (wrong).

A real frame-level output from the trained model:
`iitt  se__eemed  as  if  his  faamily trouubless werre juustt beginn_niing` →
**"it seemed as if his family troubles were just beginning"**. The blank between `nn` and `n` is what keeps
both n's in "beginning".

## 13. Evaluation Metrics

- **Exact-match accuracy:** the share of samples whose decoded text equals the ground truth character for character.
- **Character error rate (CER):** the total Levenshtein edits (insertions + deletions + substitutions) divided by
  the total reference characters. It is implemented by hand in [src/decoder.py](src/decoder.py).
- **CTC loss:** reported at the first and last epoch and re-computed in eval mode on the final weights.

## 14. Actual Training Results (verified)

These numbers come from `python -m src.train` and the executed notebook (both give identical numbers).
Files: [outputs/training_logs/](outputs/training_logs/) and [outputs/predictions/](outputs/predictions/).

```
Epoch    1 | CTC loss   4.4160 | exact matches  0/15
Epoch   50 | CTC loss   2.7304 | exact matches  0/15
Epoch  100 | CTC loss   2.0705 | exact matches  0/15
Epoch  150 | CTC loss   0.6778 | exact matches  0/15
Epoch  175 | CTC loss   0.2588 | exact matches  4/15
Epoch  200 | CTC loss   0.1010 | exact matches 12/15
Epoch  225 | CTC loss   0.0488 | exact matches 14/15
Epoch  260 | CTC loss   0.0240 | exact matches 15/15
```

![Training loss](outputs/training_logs/loss_curve.png)

| Sample | Ground Truth | Predicted Text | Exact Match |
|---|---|---|---|
| 1 | otto fuchs was the first one we met | otto fuchs was the first one we met | Yes |
| 2 | the walls of the rooms were discordantly papered | the walls of the rooms were discordantly papered | Yes |
| 3 | he seemed to be thinking of something else | he seemed to be thinking of something else | Yes |
| 4 | these vast buildings what were they | these vast buildings what were they | Yes |
| 5 | he also thought of his managerial position | he also thought of his managerial position | Yes |
| 6 | she had not been able to get away this morning | she had not been able to get away this morning | Yes |
| 7 | fortunately there was nothing from his wife either | fortunately there was nothing from his wife either | Yes |
| 8 | he put on his hat and looked around for his umbrella | he put on his hat and looked around for his umbrella | Yes |
| 9 | he would have some arrangement of this thing | he would have some arrangement of this thing | Yes |
| 10 | then he rang the bell no answer | then he rang the bell no answer | Yes |
| 11 | he could hardly realise how it had all come about | he could hardly realise how it had all come about | Yes |
| 12 | any answer i guess not | any answer i guess not | Yes |
| 13 | it seemed as if his family troubles were just beginning | it seemed as if his family troubles were just beginning | Yes |
| 14 | he did not go within a block of the house | he did not go within a block of the house | Yes |
| 15 | if he didn't go and see them they would sue him promptly | if he didn't go and see them they would sue him promptly | Yes |

| Metric | Value |
|---|---|
| Exact-match accuracy | **15/15 (100 %)** |
| Character error rate | **0.00 %** |
| Initial CTC loss | 4.4160 |
| Final CTC loss (train / eval) | 0.0240 / 0.0236 |
| Epochs | 260 (~25 s on an Apple M5 CPU) |

The loss plateaus around 2.5–2.9 at first, which is typical for CTC: the model first learns to output mostly blanks.
It drops fast once characters begin to align (epochs 100–200). Ground truth is shown in lowercase because that is the tokenizer's alphabet;
the original LibriSpeech text is uppercase.

## 15. Installation

```bash
git clone https://github.com/tanisha725/Custom-Speech-to-Text-Engine.git
cd Custom-Speech-to-Text-Engine            # the project root
python3 -m venv .venv
source .venv/bin/activate                  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 16. How to Run

All commands run from the project root.

```bash
python -m src.data_loader    # 1. download the 15-sample subset into data/librispeech_subset/
python -m src.train          # 2. train, evaluate, and save logs, predictions and outputs/checkpoints/model.pt
python -m src.predict        # 3. reload the checkpoint and regenerate predictions
```

`python -m src.train` downloads the data automatically if it is missing. Options: `--max-epochs`, `--lr`,
`--log-every`, `--seed`.

### Run the notebook

```bash
jupyter notebook notebooks/speech_to_text.ipynb
```

Then choose **Kernel → Restart & Run All**. The notebook works whether Jupyter starts in the project root or in
`notebooks/`. To re-execute it headlessly:

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/speech_to_text.ipynb
```

### Run the notebook on Google Colab

The notebook is **self-contained**. It contains all the code, so it needs no other project files.

**One click:** [Open the notebook in Colab](https://colab.research.google.com/github/tanisha725/Custom-Speech-to-Text-Engine/blob/main/notebooks/speech_to_text.ipynb), then choose **Runtime → Run all**.

**Or upload it yourself:**

1. Open [colab.research.google.com](https://colab.research.google.com) and choose **File → Upload notebook**.
2. Select `notebooks/speech_to_text.ipynb`.
3. Click **Runtime → Run all** (and **Run anyway** if Colab shows a warning).

The notebook downloads the 15 LibriSpeech clips itself and trains in about 5 minutes on Colab's free CPU
(about 30 s on a laptop CPU). Colab already has every package it needs.

### Notebook vs. `src/`

The notebook's code cells are exact copies of the functions in `src/`, arranged section by section with
explanations, so it can run alone in Colab. The `src/` modules provide the same code as a command-line workflow.
Both produce identical results: the notebook's and `python -m src.train`'s loss histories match exactly on the
same machine.

## 17. Known Limitations

- **It memorizes and does not generalize.** 3.08 M parameters and 15 sentences. It will not transcribe new audio.
- Greedy decoding picks the best symbol at each step independently, with no language model and no beam search.
- No validation or test split, because the overfit test does not need one.
- Bidirectional LSTM needs the whole utterance first, so it cannot stream in real time.
- Per-utterance normalization uses statistics of the whole clip, which is also not streaming-friendly.
- Only `a–z`, space and apostrophe: numbers and punctuation cannot be produced.

## 18. Future Improvements

- Train on LibriSpeech train-clean-100/360 with a held-out dev set and report WER/CER.
- Regularization: SpecAugment (time/frequency masking), dropout, LayerNorm, weight decay, LR warm-up/decay.
- Beam-search decoding with a character or word n-gram language model.
- Stronger encoders (Conformer, small Transformer). Subword (BPE) targets.
- For edge devices: a unidirectional/streaming model, depthwise-separable convs, int8 quantization, ONNX export.

## 19. Conclusion

The pipeline reaches exact transcripts on every sample, from real audio to features, padding, ×4 convolutional
downsampling with exact length tracking, BiLSTM, CTC loss and greedy decoding. This shows that the sequence lengths,
tensor layouts and CTC mechanics are correct, which is the goal of the overfit test. See
[docs/DESIGN.md](docs/DESIGN.md) for the one-page design rationale and
[notebooks/speech_to_text.ipynb](notebooks/speech_to_text.ipynb) for the executed walkthrough.
