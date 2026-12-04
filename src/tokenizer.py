"""
Character-level tokenizer for CTC.

Vocabulary (29 symbols):
    index 0      -> [BLANK]   (the special CTC blank token)
    index 1..26  -> 'a'..'z'
    index 27     -> ' '       (space, separates words)
    index 28     -> "'"       (apostrophe, e.g. "don't")

Why index 0 for the blank?
    torch.nn.CTCLoss uses blank=0 by default. Putting the blank at index 0 keeps the
    loss, the model output layer and the greedy decoder consistent with one constant.

Why does CTC need a blank at all?
    The model emits one symbol per (downsampled) audio frame, so there are many more
    frames than characters. CTC collapses consecutive repeats, so without a blank the
    word "hello" could never be produced: "l l" would always collapse to a single "l".
    With a blank between them ("l _ l") the two l's survive. The blank also gives the
    model a way to say "nothing new here" during silence or the middle of a sound.
"""

BLANK_TOKEN = "[BLANK]"
BLANK_INDEX = 0

# Order matters: the position in this list is the token id.
CHARACTERS = list("abcdefghijklmnopqrstuvwxyz") + [" ", "'"]
VOCAB = [BLANK_TOKEN] + CHARACTERS
VOCAB_SIZE = len(VOCAB)  # 29

CHAR_TO_INDEX = {char: index for index, char in enumerate(VOCAB)}
INDEX_TO_CHAR = {index: char for index, char in enumerate(VOCAB)}


def normalize_text(text):
    """
    Lowercase the text, drop characters that are not in the vocabulary and collapse
    repeated spaces.

    Returns (normalized_text, removed_characters) so the caller can report exactly
    what was removed instead of silently changing the transcript.
    """
    lowered = text.lower()
    kept, removed = [], []
    for char in lowered:
        if char in CHAR_TO_INDEX and char != BLANK_TOKEN:
            kept.append(char)
        elif char.isspace():
            kept.append(" ")  # tabs / newlines become a normal space
        else:
            removed.append(char)
    normalized = " ".join("".join(kept).split())  # collapse multiple spaces, strip ends
    return normalized, removed


def text_to_tokens(text):
    """
    Convert a transcript into a list of token ids.

    The text is normalized first. Unsupported characters are removed (and can be
    inspected with normalize_text). The blank id (0) is never produced here, because
    CTC targets must not contain the blank token.

    Example: "Hi, there" -> normalized "hi there" -> [8, 9, 27, 20, 8, 5, 18, 5]
    """
    normalized, _ = normalize_text(text)
    return [CHAR_TO_INDEX[char] for char in normalized]


def tokens_to_text(token_ids):
    """
    Convert token ids back into text. Blank tokens are skipped.

    Note: this does NOT collapse repeats. Collapsing is part of CTC decoding
    (see src/decoder.py), not part of the tokenizer.
    """
    return "".join(INDEX_TO_CHAR[int(token_id)] for token_id in token_ids if int(token_id) != BLANK_INDEX)
