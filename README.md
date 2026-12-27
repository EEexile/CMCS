# CMCS

**Cross-Modal Confidence Scoring for Selective Speech–Text Fusion in Emotion Recognition**

[CMCS](cmcs/scoring.py) uses speech and text to estimate confidence in each text prediction. It reclassifies only the least confident 20% by summing the two models’ logits.

## Setup

Use Python 3.10+ with matching PyTorch and torchaudio builds. Set the MELD, IEMOCAP, RoBERTa-large and wav2vec 2.0-base paths in [configs/train.json](configs/train.json).

Each CSV manifest needs `file,text,speaker,emotion,start,end` with times in seconds. Leave `emotion` blank for context turns. Use `wav/<file>.wav` or specify `audio_path`. See [prepare.py](prepare.py) for data preparation and [data.py](cmcs/data.py) for class order.

## Training and evaluation

```bash
pip install -r requirements.txt
python train.py
python evaluate.py --fit
```

`--fit` calibrates CMCS on MELD development scores. To evaluate saved scores with the [provided weights](configs/weights.json), run `python evaluate.py`. Results go to `outputs/`.

In each of the five IEMOCAP folds, the default `heldout_wa` uses the held-out session’s weighted accuracy to adjust the learning rate and select the checkpoint. Set `iemocap_selection` to `last_epoch` for fixed-length training.
