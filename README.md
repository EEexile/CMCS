# CMCS

Code for **Cross-Modal Confidence Scoring for Selective Speech–Text Fusion in Emotion Recognition**.

[CMCS](cmcs/scoring.py) uses speech and text scores to estimate confidence in the text prediction. It selects the least confident 20% and sums the two models' scores to predict their emotions. Other predictions keep the text label.

## Setup

Use Python 3.10+ with matching PyTorch and torchaudio builds. Set the data, RoBERTa-large and wav2vec 2.0-base paths in [configs/train.json](configs/train.json).

```bash
pip install -r requirements.txt
```

Each manifest needs `file,text,speaker,emotion,start,end`. Use seconds or `HH:MM:SS,mmm` for timestamps. WAVs default to `wav/<file>.wav` or the relative `audio_path` column. Leave the emotion blank for context-only turns.

- MELD uses `meld_train_dia0_utt0`-style IDs and the official splits. Class order is `anger,disgust,fear,joy,neutral,sadness,surprise`.
- IEMOCAP uses `Ses01...` IDs and five session folds. Class order is `ang,hap,neu,sad` with excitement merged into happiness.

For `file,text,emotion,speaker` CSVs, use `data/meld/<split>/meld_<split>.csv` with `wavs/` and `data/iemocap/all.csv` with `wav/`. [prepare.py](prepare.py) adds dialogue context. Aligned WAVs go in `MELD_FAIR_WAV/<split>/`.

```bash
python prepare.py --meld MELD_CSV --iemocap IEMOCAP_ROOT --aligned MELD_FAIR_WAV
```

## Training and evaluation

```bash
python train.py
python evaluate.py --fit
```

`--fit` estimates confidence weights on the MELD development set. IEMOCAP uses the mean weights from two runs with generic speech initialization. `heldout_wa` uses the held-out session for scheduling and checkpoint selection. Set `iemocap_selection` to `last_epoch` to exclude it from both.

## Saved scores

With NumPy and SciPy, run `python evaluate.py` using the supplied [weights](configs/weights.json). Place `meld1_test.npz`, `meld2_test.npz` and `fold1_test.npz` through `fold5_test.npz` in `scores/`. Each file contains Unicode `ids`, aligned `text` and `speech` logits of shape `[N, C]` and optional zero-based `labels`.

Use `--dataset meld` or `--dataset iemocap` for a single corpus. Results are saved in `outputs/`. `cmcs_select` denotes the final CMCS predictions.
