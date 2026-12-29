# CMCS

**Residual Fusion and Cross-Modal Confidence Scoring for Speech–Text Emotion Recognition**

Speech residual fusion combines text scores with the difference between observed speech scores and those estimated from text predictions. [Cross-modal confidence scoring (CMCS)](cmcs/scoring.py) uses the fused probability of the original text label to assess its reliability.

Full fusion uses the fused label for every utterance. Selective fusion uses it only for the 20% of utterances with the lowest CMCS scores and keeps the original text labels for the rest.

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
