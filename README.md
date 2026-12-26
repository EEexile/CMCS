# CMCS

**Cross-Modal Confidence Scoring for Selective Speech–Text Fusion in Emotion Recognition**

CMCS scores the original text prediction with speech and text logits. For the lowest-confidence 20% of predictions, it adds the two logit vectors and selects the highest-scoring emotion. All other text labels stay unchanged.

## Setup

Use Python 3.10+ and matching PyTorch and torchaudio builds.

```bash
pip install -r requirements-train.txt
```

Set local paths for RoBERTa-large, wav2vec 2.0-base and the datasets in [configs/train.json](configs/train.json). Add `tokenizer` if the RoBERTa tokenizer is in a separate directory.

## Data

Use a UTF-8 manifest with `file,text,speaker,emotion,start,end` and optional `audio_path` relative to the manifest. Times are in seconds or `HH:MM:SS,mmm`. Audio defaults to `wav/<file>.wav`. Leave `emotion` blank for context-only turns.

| Dataset | Example ID | Class order |
|---|---|---|
| MELD | `meld_train_dia0_utt0` | anger, disgust, fear, joy, neutral, sadness, surprise |
| IEMOCAP | `Ses01F_impro01_F000` | ang, hap, neu, sad (exc merged into hap) |

To add timing and context to four-column CSVs, use `data/meld/<split>/meld_<split>.csv` with `wavs/` and `data/iemocap/all.csv` with `wav/`. Supply the official MELD annotation directory and the IEMOCAP directory containing the five sessions.

```bash
python prepare.py --meld MELD_RAW --iemocap IEMOCAP_RAW --aligned MELD_FAIR_WAV
```

Use aligned WAVs at `MELD_FAIR_WAV/<split>/<file>.wav`. Training dialogues 111 and 446 and missing alignments use the original audio. Omit `--aligned` for original audio throughout.

## Training and evaluation

```bash
python train.py
python fit.py --scores scores --out weights.json
python evaluate.py --scores scores --weights weights.json --out outputs
```

MELD uses two speech runs. IEMOCAP uses five session folds. The `heldout_wa` setting uses the held-out session for scheduling and checkpoint selection. Use `last_epoch` to keep that session out of model selection.

## Evaluation from logits

```bash
pip install -r requirements.txt
python evaluate.py --dataset meld --scores scores
python evaluate.py --dataset iemocap --scores scores
python -m unittest discover -s tests
```

Each NPZ contains unique Unicode `ids`, aligned `text` and `speech` logits of shape `[N, C]` and optional zero-based `labels`. Use the class order above. The default [weights](configs/weights.json) were fitted on MELD development scores.

- MELD uses `meld1_test.npz` and `meld2_test.npz`.
- IEMOCAP uses `fold1_test.npz` through `fold5_test.npz`.
- To refit the weights, supply `meld1_dev.npz`, `meld2_dev.npz`, `generic1_dev.npz` and `generic2_dev.npz`. IEMOCAP uses the mean of the two generic fits.

`--fraction` controls the share selected per run or session. Predictions are saved in `outputs/`. With labels, the two CSV files per dataset report detection and classification results. `cmcs_select` is selective fusion with CMCS.
