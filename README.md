# CMCS

**Cross-Modal Confidence Scoring for Selective Speech–Text Fusion in Emotion Recognition**

~~~python
from cmcs import cmcs

labels, confidence, selected = cmcs(text, speech, alpha, beta)
~~~

`text` and `speech` are aligned `[N, C]` logits. Use the `text` and `speech` values in [weights.json](configs/weights.json) for `alpha` and `beta`. [CMCS](cmcs/scoring.py) sums both logits to reclassify the least confident 20% and keeps the other text labels. The standalone file needs only NumPy and SciPy.

## Training

Use Python 3.10+ and matching PyTorch and torchaudio builds. Set the manifest, RoBERTa-large and wav2vec 2.0-base paths in [train.json](configs/train.json).

~~~bash
pip install -r requirements.txt
python train.py
python evaluate.py --fit
~~~

`--fit` uses MELD development scores, averaging two generic speech runs for IEMOCAP. `heldout_wa` uses the held-out session for scheduling and checkpoint selection. `last_epoch` excludes it from both.

## Data

Use `file,text,speaker,emotion,start,end` in each manifest. Times are in seconds or `HH:MM:SS,mmm`. Leave `emotion` blank for context turns. WAVs default to `wav/<file>.wav` unless `audio_path` is set.

| Dataset | IDs | Class order |
| --- | --- | --- |
| MELD | `meld_train_dia0_utt0` | anger, disgust, fear, joy, neutral, sadness, surprise |
| IEMOCAP | `Ses01...` | ang, hap (incl. exc), neu, sad |

To build manifests, put `meld_<split>.csv` and `wavs/` in `data/meld/<split>/` and `all.csv` and `wav/` in `data/iemocap/`. Input CSVs use `file,text,emotion,speaker`.

~~~bash
python prepare.py --meld MELD_CSV --iemocap IEMOCAP_ROOT --aligned MELD_FAIR_WAV
~~~

## Saved scores

Run `python evaluate.py` with `scores/{meld1,meld2,fold1,...,fold5}_test.npz`. Each file contains Unicode `ids`, `text`, `speech` and optional zero-based `labels`. For one dataset, add `--dataset meld` or `--dataset iemocap`. See `cmcs_select` in `outputs/`.
