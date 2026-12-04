# Data

This folder holds the audio subset used for the overfit test. The audio itself is **not** committed;
download it with one command from the project root:

```bash
python -m src.data_loader
```

## Source

- **Dataset:** LibriSpeech ASR corpus, `dev-clean` split (Panayotov et al., 2015), OpenSLR resource 12,
  <https://www.openslr.org/12>. License: CC BY 4.0.
- **Format:** 16 kHz, mono, 16-bit FLAC, read English speech. Transcripts are LibriSpeech's original uppercase text.

## Exactly which samples are used (15)

`src/data_loader.py` streams `dev-clean.tar.gz` from OpenSLR and stops after reading 100 utterances that have both
audio and a transcript (only a few MB are downloaded, not the full 337 MB archive). From those 100 it keeps the
**15 shortest utterances that are at least 2.0 s long**. The archive order is fixed, so the same files are selected
every time.

| Utterance ID | Transcript |
|---|---|
| 2035-147960-0013 | OTTO FUCHS WAS THE FIRST ONE WE MET |
| 2277-149874-0006 | THE WALLS OF THE ROOMS WERE DISCORDANTLY PAPERED |
| 2277-149874-0011 | HE SEEMED TO BE THINKING OF SOMETHING ELSE |
| 2277-149874-0021 | THESE VAST BUILDINGS WHAT WERE THEY |
| 2277-149896-0003 | HE ALSO THOUGHT OF HIS MANAGERIAL POSITION |
| 2277-149896-0012 | SHE HAD NOT BEEN ABLE TO GET AWAY THIS MORNING |
| 2277-149896-0016 | FORTUNATELY THERE WAS NOTHING FROM HIS WIFE EITHER |
| 2277-149896-0028 | HE PUT ON HIS HAT AND LOOKED AROUND FOR HIS UMBRELLA |
| 2277-149896-0029 | HE WOULD HAVE SOME ARRANGEMENT OF THIS THING |
| 2277-149896-0033 | THEN HE RANG THE BELL NO ANSWER |
| 2277-149897-0001 | HE COULD HARDLY REALISE HOW IT HAD ALL COME ABOUT |
| 2277-149897-0008 | ANY ANSWER I GUESS NOT |
| 2277-149897-0024 | IT SEEMED AS IF HIS FAMILY TROUBLES WERE JUST BEGINNING |
| 2277-149897-0030 | HE DID NOT GO WITHIN A BLOCK OF THE HOUSE |
| 2277-149897-0037 | IF HE DIDN'T GO AND SEE THEM THEY WOULD SUE HIM PROMPTLY |

Durations: 2.46 s – 3.01 s each, 41.5 s in total.

## Files created after download

```
data/librispeech_subset/
├── <utterance_id>.flac   # 15 audio files
└── transcripts.tsv       # utterance_id, duration_sec, transcript
```
