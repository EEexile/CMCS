# CMCS

**Cross-Modal Confidence Scoring for Selective Speech–Text Fusion in Emotion Recognition**

[CMCS](cmcs/scoring.py) estimates speech logits from text probabilities and subtracts them from the observed speech logits. It combines these residuals with text logits to rank predictions and reclassify the least confident 20%.

## Data

Use Python 3.10+ and matching PyTorch and torchaudio builds. Set the manifest and local RoBERTa-large and WavLM-large paths in [configs/train.json](configs/train.json).

Each CSV needs `file,text,speaker,emotion,start,end` with times in seconds. Leave `emotion` blank for context-only turns. Use `wav/<file>.wav` or set `audio_path`. See [prepare.py](prepare.py) for the corpus layout and [data.py](cmcs/data.py) for label order.

## Run

```bash
pip install -r requirements.txt
python train.py
python evaluate.py
```

Use `--dataset meld` or `--dataset iemocap` on both commands to run one dataset. Training saves logits in `scores/`. Evaluation fits CMCS on MELD development data or out-of-fold predictions from the four IEMOCAP training sessions. Predictions and metrics go to `outputs/`.
