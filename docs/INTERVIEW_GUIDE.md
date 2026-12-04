# Interview Guide: Speech-to-Text From Scratch

Every answer below refers to **this project's real code and numbers**, so you can point at them during the interview.

Key numbers to remember:

| Thing | Value |
|---|---|
| Samples | 15 LibriSpeech dev-clean utterances, 2.5–3.0 s each |
| Features | 80 log-Mel bins, 25 ms window, 10 ms hop → 100 frames/s |
| Padded batch | `[15, 302, 80]` |
| Downsampling | 2 convs × stride 2 = **×4** → 40 ms per step, 302 → 151 → 76 |
| Model | Conv1d ×2 (256 ch) → BiLSTM 2 layers × 256 per direction → Linear 512→29; 3.08 M params |
| Vocab | 29 = `[BLANK]`(0) + a–z(1–26) + space(27) + `'`(28) |
| Targets | 648 characters total, flattened |
| Training | Adam 1e-3, full batch, clip 5.0, seed 42, CPU |
| Result | loss 4.416 → 0.024 in 260 epochs, 15/15 exact, CER 0 % |

---

## 1. One-minute explanation

"I built a small speech recognizer from scratch in PyTorch and proved it works by overfitting 15 LibriSpeech clips.
Audio is converted to 80-bin log-Mel spectrograms at 100 frames per second. Two 1D convolutions with stride 2
shrink the time axis by 4, so a 3-second clip goes from about 300 frames to 75 steps. A bidirectional LSTM then
models context, and a linear layer outputs scores for 29 characters including a CTC blank. I train with PyTorch's
CTCLoss, which learns the alignment between audio and text by itself. The key detail is passing the exact
downsampled length of every sample as `input_lengths`, which I compute with the Conv1d output-length formula.
A hand-written greedy decoder takes the argmax, collapses repeats and removes blanks. After 260 epochs the loss
went from 4.4 to 0.02 and all 15 transcripts are reproduced exactly."

## 2. Two-minute explanation

Add these to the one-minute version:

- **Data:** I stream the official dev-clean archive and stop after 100 utterances, then keep the 15 shortest that are
  at least 2 s long. It is reproducible, needs no huge download, and the transcripts are real.
- **Padding:** clips have 247–302 frames. I zero-pad to 302 and keep the true lengths. Transcripts are concatenated
  into one 648-long target tensor, with `target_lengths` marking the boundaries.
- **Padding correctness:** after each conv I mask positions past the valid length, because padded positions become
  `ReLU(bias)` and the next conv would leak them into real frames. I pack the LSTM input so the backward direction
  starts at the real end. I verified that each sample's logits are identical alone and in the batch.
- **Why ×4:** CTC needs at least one step per character plus a blank between double letters. With ×8, 12 of my
  15 clips would have too few steps. With ×4 the tightest clip needs 57 steps and gets 74.
- **Bug I found and fixed:** my first early-stopping check decoded the logits from *before* the optimizer step, so
  one sample flipped to "begining" in the final evaluation. Now I stop only when the *updated* model is perfect.
  This is also a nice example of why double letters are the hardest part for CTC.

## 3. End-to-end workflow

```
FLAC (16 kHz) → waveform [N] → MelSpectrogram → log → normalize → [T, 80]
→ pad batch [15, 302, 80] + lengths [15]
→ permute → Conv1d s2 → ReLU → mask → Conv1d s2 → ReLU → mask → [15, 256, 76]
→ permute → packed BiLSTM → [15, 76, 512] → Linear → logits [15, 76, 29]
→ training: log_softmax → permute [76, 15, 29] → CTCLoss(targets [648], input_lengths, target_lengths) → backward → Adam
→ inference: argmax → cut to valid length → collapse repeats → remove blanks → text
```

## 4. Core concepts, explained using our project

**Why Mel-spectrograms instead of raw audio?** A 3-second clip is 48,000 numbers. Speech information is in which
frequencies are loud over time. The Mel-spectrogram gives 80 numbers every 10 ms (about 300 × 80 for our clips),
with frequency bands spaced like human hearing. That is a much shorter and more meaningful input. Learning this
transform from raw audio would need far more data. We take the log because energy spans many orders of magnitude,
and we normalize each bin so loud and quiet recordings look the same.

**What does the CNN do?** Each Conv1d looks at 5 neighbouring frames (50 ms for the first layer) across all 80 Mel
bins, and learns local patterns such as vowel shapes or consonant bursts. Its 256 output channels are 256 learned
pattern detectors. Its **stride of 2** also halves the time axis.

**Why is temporal downsampling required?** (1) Efficiency: the LSTM runs step by step, so 76 steps are 4× cheaper
than 302. (2) Fit to the task: 100 frames/s is far more than the ~15 characters/s people speak, so most steps would
be blanks anyway. But we must not go too far: CTC needs enough steps, and ×8 would break 12 of our 15 clips.

**What does a BiLSTM do?** An LSTM reads the sequence one step at a time and keeps a memory (cell state) with gates
that decide what to keep or forget. "Bidirectional" means one LSTM reads forward and another reads backward, and
their outputs are concatenated (256 + 256 = 512). Each step therefore knows the past and the future. For example,
the step for "n" in "beginning" sees both "begi" and "ing".

**What is CTC loss and why use it?** We know the transcript but not which 40 ms step each letter belongs to. CTC
considers every alignment that collapses to the transcript (merge repeats, remove blanks) and adds up their
probabilities with dynamic programming (the forward algorithm). The loss is `−log` of that total. No hand-made
alignments are needed.

**Why is the blank necessary?** (1) Double letters: since repeats are merged, "ll" can only be produced as `l _ l`.
In our model's real output, `beginn_niing` keeps both n's thanks to the blank. (2) Silence and filler: steps where no
new character starts can output blank. The blank is index 0, matching `CTCLoss(blank=0)`, and it never appears in
the targets.

**What are `input_lengths` and `target_lengths`?** `input_lengths[i]` is the number of *valid output steps* for
sample i after downsampling, e.g. `[67, 69, 62, ..., 76]`. `target_lengths[i]` is the number of characters, e.g.
`[35, 48, 42, ...]`. Both are needed because the batch is padded: they tell CTC where each sample really ends in
time and where its text begins and ends inside the flattened 648-long target tensor.

**Why `log_softmax`?** `nn.CTCLoss` expects log-probabilities. Softmax turns the 29 scores at each step into
probabilities. The log turns the products along a path into sums, which avoids underflow (multiplying 76 numbers
below 1 quickly reaches 0). `log_softmax` computes both in one numerically stable operation. We apply it over the
vocabulary dimension (`dim=-1`).

**How does greedy decoding work?** Take the most likely symbol at every step, cut to the valid length, collapse
repeats, remove blanks. `h h _ e l l _ l o o` → `h _ e l _ l o` → `hello`.

**Why collapse repeated characters?** One sound lasts several steps, so the model outputs `ee` for one "e" in
"seemed". Collapsing turns a run of identical outputs into one character. A genuine double letter needs a blank
between the runs, so collapse must happen **before** removing blanks.

**How does padding work?** `pad_sequence` appends zero rows so all 15 feature matrices become 302 frames. We keep
`feature_lengths`, and the model turns them into `output_lengths` with the conv formula. They are used to mask conv
outputs, pack the LSTM input, give CTC its `input_lengths`, and cut decoded sequences. Targets are not padded at all;
they are concatenated.

**What happens in forward propagation?** Features `[15, 302, 80]` → permute → two convs → `[15, 256, 76]` → permute →
BiLSTM → `[15, 76, 512]` → Linear → logits `[15, 76, 29]` → log_softmax → CTC loss (a single number).

**What happens in backpropagation?** `loss.backward()` applies the chain rule from the loss backwards through CTC,
log_softmax, Linear, LSTM (through time) and the convs. It stores the gradient d(loss)/d(weight) in `.grad` for all
3.08 M parameters. We clip the total gradient norm to 5 so LSTM gradients cannot explode.

**How does the optimizer update the weights?** Adam keeps a running average of each weight's gradient (momentum) and
of its square (scale). It moves each weight by `lr × average_gradient / sqrt(average_squared_gradient)`, so every
weight gets its own adaptive step size. `zero_grad()` clears the gradients before the next step, because PyTorch
accumulates them.

**Why overfit only 15 samples?** It is a correctness test. If lengths, the blank index, tensor layout or padding were
wrong, even a large model could not drive the loss near 0 or reproduce the text. Fifteen samples train in about
25 seconds on a laptop, so bugs show up fast. It is the standard "can my model overfit one batch?" sanity check.

## 5. What could go wrong (and how this project prevents it)

| Pitfall | Symptom | Our safeguard |
|---|---|---|
| `input_lengths` = Mel frames or padded length | loss stalls, garbage alignment | exact conv formula per sample |
| Naive `T // 4` | off by one on odd lengths (275 → 68 vs 69) | formula read from the conv layers |
| Blank index mismatch | loss won't drop | `BLANK_INDEX = 0` used everywhere |
| Blank inside targets | wrong loss | tokenizer never emits id 0 |
| `[B, T, V]` given to CTC | silently wrong | `.permute(1, 0, 2)` → `[T, B, V]` |
| Softmax/raw logits to CTC | wrong loss values | `log_softmax(dim=-1)` |
| Too much downsampling | `inf` loss | pre-training feasibility check, `zero_infinity=False` |
| Padding leaking through convs/LSTM | outputs depend on batch | conv masks + packed LSTM, verified |
| Decode order (blanks first) | "hello" → "helo" | collapse first, then remove blanks |
| LR too high / exploding grads | loss spikes / NaN | Adam 1e-3 + grad clipping |

## 6. Limitations

It memorizes and does not generalize (15 sentences, 3 M params). Greedy decoding has no language model. The BiLSTM
and whole-utterance normalization prevent real-time streaming. There is no validation set, and the alphabet has no
digits or punctuation.

## 7. Possible improvements

More data (train-clean-100) with a dev set, and WER/CER tracking. SpecAugment, dropout and LayerNorm. LR scheduling.
Beam search with an n-gram LM. Conformer encoder. BPE tokens. For on-device use: a unidirectional LSTM or
causal convs, int8 quantization, smaller channels.

---

## 8. Likely interviewer questions (short answers)

1. **What is the shape of the tensor you pass to CTCLoss?** `log_probs [T', B, V] = [76, 15, 29]`, targets `[648]`,
   `input_lengths [15]`, `target_lengths [15]`.
2. **Why permute before the conv?** `nn.Conv1d` expects `[batch, channels, time]`. Our features are
   `[batch, time, 80]`, so the 80 Mel bins become channels.
3. **Why permute after the conv?** The LSTM with `batch_first=True` expects `[batch, time, features]`.
4. **What's your downsampling factor and how do you compute output lengths?** ×4 (two stride-2 convs).
   `L_out = floor((L + 2p − d(k−1) − 1)/s) + 1` applied per layer. With k=5, p=2, s=2 this is `floor((L−1)/2)+1`.
5. **What happens if `input_lengths` are wrong?** If too long, CTC aligns characters to padding. If too short, it
   ignores real audio or makes alignment impossible (`inf` loss). Either way, training fails or learns the wrong mapping.
6. **What's the minimum number of steps CTC needs?** Target length + number of identical adjacent pairs. "beginning"
   (9 letters, one "nn") needs 10 steps.
7. **Why not downsample by 8?** 12.5 steps/s is less than the speaking rate. For our data, 12 of 15 clips would
   become impossible (e.g. 37 steps available, 57 needed).
8. **Why is the blank at index 0?** It is CTCLoss's default. Using one constant everywhere avoids mismatches.
9. **Can the target contain the blank?** No. The blank is only an output-side symbol. The targets are real characters.
10. **What does `reduction="mean"` do in CTCLoss?** It divides each sample's loss by its target length, then averages
    over the batch. So our loss is "per character", and long and short sentences count equally.
11. **What does `zero_infinity` do?** If True, infinite losses (impossible alignments) become 0. We keep it False so
    such bugs are visible.
12. **Why did the loss plateau around 2.5–2.9 early on (epochs ~10–100)?** This is typical CTC behaviour: the easiest
    first solution is to predict blank (plus common letters) almost everywhere, since blanks fill most steps in any
    alignment. Once the model starts placing characters at the right steps, the loss drops quickly (epochs 100–200).
13. **Why a BiLSTM instead of a unidirectional LSTM?** It gives each step future context, which helps accuracy. The
    trade-off is that it can't stream. For on-device streaming I'd use a unidirectional LSTM or causal convolutions.
14. **What is `pack_padded_sequence` for?** It tells the LSTM each sequence's true length, so it doesn't process
    padding, and the backward direction starts at the real last frame.
15. **Why do you mask after each conv?** Zero-padded input becomes `ReLU(bias)` after a conv, which is not zero. The
    next conv's kernel (width 5) would read those values into the last real frames. The mask restores zeros, and the
    outputs become identical to running the sample alone.
16. **How is greedy decoding different from beam search?** Greedy takes the single best symbol per step. Beam search
    keeps the top-k partial transcripts, merges paths that collapse to the same text, and can add a language model.
    It is more accurate but slower.
17. **What's CER, and how do you compute it?** Levenshtein edit distance (insertions + deletions + substitutions)
    summed over all samples, divided by the total reference characters. We implement it with dynamic programming.
18. **Is 100 % on training data meaningful?** As proof of correctness, yes. As a measure of real accuracy, no; it is
    memorization. Real accuracy needs held-out data.
19. **Why gradient clipping?** LSTM gradients can grow very large through many time steps. Clipping the global norm
    to 5 keeps updates stable.
20. **Why Adam with lr 1e-3?** It's a robust default that adapts per-parameter step sizes. It converged in 260 epochs.
    A much higher LR could make the LSTM unstable.
21. **Why no BatchNorm or dropout?** We want to memorize, so regularization isn't needed. BatchNorm statistics would
    also include padded frames unless masked. Without them, train and eval mode behave the same.
22. **Why CPU and not the Mac GPU (MPS)?** `CTCLoss` isn't implemented on MPS. On CPU the run is small (25 s) and
    reproducible. The code uses CUDA automatically if available.
23. **How did you make it reproducible?** A fixed seed (42) for Python, NumPy and torch, a deterministic dataset
    selection, and full-batch training (no shuffling). Repeated runs gave the identical loss curve.
24. **How would you make this work on an edge device?** Smaller channels and hidden size, a unidirectional/streaming
    model, depthwise-separable convs, int8 quantization, and exporting to ONNX/TorchScript or Core ML.
25. **Why log-Mel and not MFCC?** MFCC adds a DCT to decorrelate features, which mattered for old GMM models. Neural
    networks handle correlated inputs fine, and log-Mel keeps more information.
26. **What's one bug you hit?** Two of them. Padding leaked through the second conv (caught by a padded-vs-unpadded
    equality check; fixed with masks). Early stopping checked pre-update logits, so the final model decoded
    "begining" (fixed by evaluating the updated weights before stopping).
