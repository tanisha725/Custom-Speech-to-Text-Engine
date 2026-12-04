"""
Dataset download, audio loading, Mel-spectrogram features and batch padding.

Run directly to download the subset used in this project:

    python -m src.data_loader

How the download works (reproducible, no full 337 MB download):
    The official LibriSpeech dev-clean archive (OpenSLR resource 12) is streamed and
    read file by file. Once `CANDIDATE_POOL` utterances (audio + transcript) have been
    read, the download stops. From those candidates we keep the `NUM_SAMPLES` shortest
    utterances that are at least `MIN_DURATION_SEC` long. The archive is always read in
    the same order, so the same 15 files are selected every time.
"""

import io
import os
import ssl
import tarfile
import urllib.request

import certifi
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from src.tokenizer import normalize_text, text_to_tokens

# ----------------------------------------------------------------------------------
# Paths and constants
# ----------------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data", "librispeech_subset")
TRANSCRIPT_FILE = os.path.join(DATA_DIR, "transcripts.tsv")

DEV_CLEAN_URLS = [
    "https://www.openslr.org/resources/12/dev-clean.tar.gz",
    "https://us.openslr.org/resources/12/dev-clean.tar.gz",
    "https://openslr.elda.org/resources/12/dev-clean.tar.gz",
]
NUM_SAMPLES = 15
CANDIDATE_POOL = 100
MIN_DURATION_SEC = 2.0

# Audio / feature settings
SAMPLE_RATE = 16000
N_FFT = 400        # 25 ms analysis window at 16 kHz
HOP_LENGTH = 160   # 10 ms step -> 100 feature frames per second
N_MELS = 80        # number of Mel frequency bins (feature dimension)


# ----------------------------------------------------------------------------------
# 1. Download a small subset of LibriSpeech dev-clean
# ----------------------------------------------------------------------------------
def _stream_candidates(url, candidate_pool):
    """Stream the tar.gz and return {utt_id: flac_bytes} and {utt_id: transcript}."""
    audio_bytes, transcripts = {}, {}
    # certifi provides an up-to-date CA bundle (some Python installs ship without one).
    ssl_context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, timeout=60, context=ssl_context) as response:
        # mode "r|gz" reads the archive as a stream, so we can stop early.
        with tarfile.open(fileobj=response, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                name = os.path.basename(member.name)
                if name.endswith(".flac"):
                    audio_bytes[name[:-5]] = archive.extractfile(member).read()
                elif name.endswith(".trans.txt"):
                    text = archive.extractfile(member).read().decode("utf-8")
                    for line in text.strip().splitlines():
                        utt_id, transcript = line.split(" ", 1)
                        transcripts[utt_id] = transcript.strip()
                complete = [u for u in audio_bytes if u in transcripts]
                if len(complete) >= candidate_pool:
                    break
    return audio_bytes, transcripts


def download_librispeech_subset(data_dir=DATA_DIR, num_samples=NUM_SAMPLES,
                                candidate_pool=CANDIDATE_POOL, min_duration=MIN_DURATION_SEC):
    """Download and save `num_samples` LibriSpeech dev-clean utterances (FLAC + transcripts)."""
    if os.path.exists(TRANSCRIPT_FILE) and len(read_transcripts(data_dir)) == num_samples:
        print(f"Dataset already present in {os.path.relpath(data_dir, PROJECT_ROOT)} ({num_samples} samples). "
              "Skipping download.")
        return

    os.makedirs(data_dir, exist_ok=True)
    last_error = None
    for url in DEV_CLEAN_URLS:
        try:
            print(f"Streaming LibriSpeech dev-clean from {url} ...")
            audio_bytes, transcripts = _stream_candidates(url, candidate_pool)
            break
        except Exception as error:  # network problems: try the next mirror
            print(f"  failed: {error}")
            last_error = error
    else:
        raise RuntimeError(f"Could not download LibriSpeech dev-clean: {last_error}")

    # Measure duration of every candidate that has both audio and transcript.
    candidates = []
    for utt_id, flac in audio_bytes.items():
        if utt_id not in transcripts:
            continue
        info = sf.info(io.BytesIO(flac))
        duration = info.frames / info.samplerate
        if duration >= min_duration:
            candidates.append((duration, utt_id))
    candidates.sort()  # shortest first; ties broken by utterance id -> deterministic
    selected = candidates[:num_samples]
    if len(selected) < num_samples:
        raise RuntimeError(f"Only found {len(selected)} usable utterances; increase candidate_pool.")

    with open(os.path.join(data_dir, "transcripts.tsv"), "w", encoding="utf-8") as tsv:
        tsv.write("utterance_id\tduration_sec\ttranscript\n")
        for duration, utt_id in sorted(selected, key=lambda item: item[1]):
            with open(os.path.join(data_dir, f"{utt_id}.flac"), "wb") as audio_file:
                audio_file.write(audio_bytes[utt_id])
            tsv.write(f"{utt_id}\t{duration:.3f}\t{transcripts[utt_id]}\n")
    print(f"Saved {num_samples} utterances (from {len(candidates)} candidates >= {min_duration}s) to {os.path.relpath(data_dir, PROJECT_ROOT)}")


def read_transcripts(data_dir=DATA_DIR):
    """Return a list of (utterance_id, transcript) pairs from transcripts.tsv."""
    path = os.path.join(data_dir, "transcripts.tsv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found. Run `python -m src.data_loader` first.")
    rows = []
    with open(path, encoding="utf-8") as tsv:
        next(tsv)  # skip header
        for line in tsv:
            utt_id, _duration, transcript = line.rstrip("\n").split("\t")
            rows.append((utt_id, transcript))
    return rows


# ----------------------------------------------------------------------------------
# 2. Audio loading and Mel-spectrogram features
# ----------------------------------------------------------------------------------
def load_audio(path, target_sample_rate=SAMPLE_RATE):
    """Load an audio file as a mono float32 tensor. shape: [num_samples]"""
    audio, sample_rate = sf.read(path, dtype="float32")  # numpy [num_samples] or [num_samples, channels]
    waveform = torch.from_numpy(audio)
    if waveform.dim() == 2:                              # stereo -> mono
        waveform = waveform.mean(dim=1)
    if sample_rate != target_sample_rate:                # LibriSpeech is already 16 kHz
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_sample_rate)
    return waveform


# center=True pads the signal so that num_frames = 1 + num_samples // HOP_LENGTH.
MEL_TRANSFORM = torchaudio.transforms.MelSpectrogram(
    sample_rate=SAMPLE_RATE, n_fft=N_FFT, win_length=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS,
)


def waveform_to_features(waveform):
    """
    Convert a waveform into a normalized log-Mel spectrogram.

    waveform: [num_samples]  ->  returns [num_frames, n_mels]
    """
    mel = MEL_TRANSFORM(waveform)                  # shape: [n_mels, num_frames]
    log_mel = torch.log(mel + 1e-6)                # log compresses the huge dynamic range of energy
    # Per-utterance normalization: zero mean / unit variance for every Mel bin.
    # This removes loudness differences between recordings and helps optimization.
    mean = log_mel.mean(dim=1, keepdim=True)       # shape: [n_mels, 1]
    std = log_mel.std(dim=1, keepdim=True)         # shape: [n_mels, 1]
    normalized = (log_mel - mean) / (std + 1e-5)   # shape: [n_mels, num_frames]
    # Transpose so time is the first axis, which is what padding/batching expects.
    return normalized.transpose(0, 1)              # shape: [num_frames, n_mels]


# ----------------------------------------------------------------------------------
# 3. Dataset and padding
# ----------------------------------------------------------------------------------
class SpeechDataset(Dataset):
    """Holds pre-computed features and token targets for every selected utterance."""

    def __init__(self, data_dir=DATA_DIR):
        self.items = []
        for utt_id, transcript in read_transcripts(data_dir):
            normalized, removed = normalize_text(transcript)
            if removed:  # be transparent about anything the tokenizer cannot represent
                print(f"[{utt_id}] removed unsupported characters: {sorted(set(removed))}")
            waveform = load_audio(os.path.join(data_dir, f"{utt_id}.flac"))
            features = waveform_to_features(waveform)                         # [num_frames, n_mels]
            tokens = torch.tensor(text_to_tokens(normalized), dtype=torch.long)  # [num_chars]
            self.items.append({
                "utterance_id": utt_id,
                "transcript": normalized,       # ground truth in tokenizer alphabet (lowercase)
                "num_audio_samples": waveform.shape[0],
                "features": features,
                "tokens": tokens,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_batch(batch):
    """
    Pad variable-length samples into one batch and keep the true lengths.

    Returns a dict with:
        features        [batch, max_frames, n_mels]  zero-padded at the end
        feature_lengths [batch]                      true number of frames per sample
        targets         [sum(target_lengths)]        all targets concatenated (flattened)
        target_lengths  [batch]                      number of characters per sample
        transcripts     list[str]
        utterance_ids   list[str]
    """
    features = [item["features"] for item in batch]
    tokens = [item["tokens"] for item in batch]
    return {
        # Padding value 0 equals the per-bin mean after normalization ("neutral" input).
        "features": pad_sequence(features, batch_first=True, padding_value=0.0),
        "feature_lengths": torch.tensor([f.shape[0] for f in features], dtype=torch.long),
        # CTCLoss accepts targets as one 1-D tensor of concatenated label sequences;
        # target_lengths tells it where each sample's labels start and end.
        "targets": torch.cat(tokens),
        "target_lengths": torch.tensor([t.shape[0] for t in tokens], dtype=torch.long),
        "transcripts": [item["transcript"] for item in batch],
        "utterance_ids": [item["utterance_id"] for item in batch],
    }


if __name__ == "__main__":
    download_librispeech_subset()
    for utt_id, transcript in read_transcripts():
        print(f"{utt_id}: {transcript}")
