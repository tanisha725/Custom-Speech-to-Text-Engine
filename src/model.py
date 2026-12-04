"""
Custom speech recognition model: 1D-CNN (temporal downsampling) + BiLSTM + Linear.

Data flow and tensor shapes (B = batch, T = Mel frames, T' = downsampled frames):

    features            [B, T, 80]        log-Mel input, time-major per sample
    permute(0, 2, 1)    [B, 80, T]        Conv1d wants channels before time
    conv block 1        [B, 256, T1]      stride 2 -> T1 = floor((T  - 1) / 2) + 1
    conv block 2        [B, 256, T']      stride 2 -> T' = floor((T1 - 1) / 2) + 1
    permute(0, 2, 1)    [B, T', 256]      LSTM (batch_first) wants time before features
    BiLSTM (2 layers)   [B, T', 512]      256 forward + 256 backward hidden units
    Linear              [B, T', 29]       one score (logit) per vocabulary symbol

Total temporal downsampling factor = 2 x 2 = 4.
With a 10 ms hop each Mel frame is 10 ms, so each output step covers 40 ms
(25 output steps per second of audio).
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.tokenizer import VOCAB_SIZE


class SpeechRecognitionModel(nn.Module):
    def __init__(self, n_mels=80, cnn_channels=256, lstm_hidden=256, lstm_layers=2,
                 vocab_size=VOCAB_SIZE):
        super().__init__()

        # Two strided 1D convolutions over time. Each halves the time dimension.
        # kernel_size=5 with padding=2 keeps the frame alignment centred; stride=2 downsamples.
        self.conv_layers = nn.ModuleList([
            nn.Conv1d(n_mels, cnn_channels, kernel_size=5, stride=2, padding=2),
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=5, stride=2, padding=2),
        ])
        self.activation = nn.ReLU()

        # Bidirectional LSTM: reads the downsampled sequence left-to-right and
        # right-to-left, so every output step sees context from the whole utterance.
        self.lstm = nn.LSTM(
            input_size=cnn_channels, hidden_size=lstm_hidden, num_layers=lstm_layers,
            batch_first=True, bidirectional=True,
        )
        # No dropout / batch-norm: the goal is to overfit, and without them the model
        # behaves identically in train() and eval() mode, which keeps things simple.

        # Linear projection to vocabulary scores (no softmax here; it is applied later).
        self.classifier = nn.Linear(2 * lstm_hidden, vocab_size)

    @staticmethod
    def conv_output_length(conv, lengths):
        """
        Exact Conv1d output-length formula (from the PyTorch docs):

            L_out = floor((L_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride) + 1

        With kernel_size=5, padding=2, stride=2, dilation=1 this is floor((L_in - 1) / 2) + 1.
        lengths: [B] -> [B]
        """
        padding, dilation = conv.padding[0], conv.dilation[0]
        kernel_size, stride = conv.kernel_size[0], conv.stride[0]
        return torch.div(lengths + 2 * padding - dilation * (kernel_size - 1) - 1,
                         stride, rounding_mode="floor") + 1

    def compute_output_lengths(self, input_lengths):
        """
        Valid output frames per sample after ALL conv layers. The kernel/stride/padding
        values are read from the layers themselves, so this always matches the
        architecture (no hard-coded "divide by 4"). These are CTC's input_lengths.

        input_lengths: [B] true Mel frame counts -> returns [B] valid output lengths
        """
        lengths = input_lengths.clone()
        for conv in self.conv_layers:
            lengths = self.conv_output_length(conv, lengths)
        return lengths

    def forward(self, features, feature_lengths):
        """
        features:        [B, T, n_mels]  zero-padded batch of log-Mel spectrograms
        feature_lengths: [B]             true frame counts before padding

        returns logits [B, T', vocab_size] and output_lengths [B]
        """
        # Conv1d treats dim 1 as channels and dim 2 as time, so move Mel bins to dim 1.
        x = features.permute(0, 2, 1)                   # shape: [B, n_mels, T]
        lengths = feature_lengths
        for conv in self.conv_layers:
            x = self.activation(conv(x))                # shape: [B, channels, T_reduced]
            lengths = self.conv_output_length(conv, lengths)  # valid frames per sample: [B]
            # Zero every time step past a sample's valid length. Without this, padded
            # positions become ReLU(bias) != 0 and the NEXT conv layer would leak those
            # values into the last valid frames, so a padded sample would give different
            # outputs than the same sample on its own.
            time_index = torch.arange(x.shape[2], device=x.device)        # shape: [T_reduced]
            valid_mask = time_index[None, :] < lengths[:, None]           # shape: [B, T_reduced]
            x = x * valid_mask[:, None, :]                                # broadcast over channels
        output_lengths = lengths                        # shape: [B]  -> CTC input_lengths

        # LSTM with batch_first=True expects [batch, time, features].
        x = x.permute(0, 2, 1)                          # shape: [B, T', channels]

        # Packing tells the LSTM where each sequence really ends, so the backward
        # direction starts from the last *real* frame instead of from padding.
        packed = pack_padded_sequence(x, output_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed_output, batch_first=True, total_length=x.shape[1])
        # x shape: [B, T', 2 * lstm_hidden]  (padded steps are zeros)

        logits = self.classifier(x)                     # shape: [B, T', vocab_size]
        return logits, output_lengths


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
