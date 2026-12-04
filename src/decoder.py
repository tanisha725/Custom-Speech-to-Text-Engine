"""
Greedy CTC decoder and evaluation metrics (implemented by hand).

Greedy decoding steps, per sample:
    1. argmax over the vocabulary at every time step -> best token id per frame
    2. keep only the valid (non-padded) time steps
    3. collapse consecutive repeated ids          (e.g. h h _ e e -> h _ e)
    4. remove blank ids                           (h _ e        -> h e)
    5. map ids to characters                      -> "he"

The ORDER of 3 and 4 matters. Collapse first, then remove blanks:
    frames  : l l _ l o
    collapse: l _ l o        (the blank separates the two l's, so both survive)
    remove  : l l o          -> "llo"  (correct)
If blanks were removed first we would get "l l l o" -> collapse -> "lo" (wrong).
"""

import torch

from src.tokenizer import BLANK_INDEX, tokens_to_text


def collapse_and_remove_blanks(token_ids, blank_index=BLANK_INDEX):
    """Apply CTC collapsing rules to a list of frame-level token ids."""
    output, previous = [], None
    for token_id in token_ids:
        if token_id != previous and token_id != blank_index:
            output.append(token_id)
        previous = token_id  # the blank is also remembered, which is what separates repeats
    return output


def greedy_decode(logits, output_lengths):
    """
    logits:         [B, T', vocab_size]  raw scores or log-probabilities
    output_lengths: [B]                  number of valid time steps per sample
    returns a list of B decoded strings
    """
    best_ids = torch.argmax(logits, dim=-1)  # shape: [B, T']
    texts = []
    for sample_ids, length in zip(best_ids.tolist(), output_lengths.tolist()):
        valid_ids = sample_ids[:length]              # ignore padded time steps
        texts.append(tokens_to_text(collapse_and_remove_blanks(valid_ids)))
    return texts


def edit_distance(reference, hypothesis):
    """Levenshtein distance between two sequences (dynamic programming, one row at a time)."""
    previous_row = list(range(len(hypothesis) + 1))
    for i, ref_char in enumerate(reference, start=1):
        current_row = [i]
        for j, hyp_char in enumerate(hypothesis, start=1):
            current_row.append(min(
                previous_row[j] + 1,                            # deletion
                current_row[j - 1] + 1,                         # insertion
                previous_row[j - 1] + (ref_char != hyp_char),   # substitution (or match)
            ))
        previous_row = current_row
    return previous_row[-1]


def character_error_rate(references, hypotheses):
    """Corpus-level CER = total character edits / total reference characters."""
    total_edits = sum(edit_distance(r, h) for r, h in zip(references, hypotheses))
    total_chars = sum(len(r) for r in references)
    return total_edits / max(total_chars, 1)
