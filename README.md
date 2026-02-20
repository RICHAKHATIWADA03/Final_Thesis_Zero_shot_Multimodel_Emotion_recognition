# EmoSense: Zero-Shot Multimodal Emotion Recognition Using LLMs

This is our MSc thesis project at EPITA (Jan 2026). We built a multimodal emotion recognition system that combines facial expressions, voice tone, and speech text to detect emotions — and found some pretty surprising results about which modality actually matters most.

## What this project does

We take a video of someone talking and process it through three separate encoders:
- **Video** → ViT-base (extracts facial expression features)
- **Audio** → wav2vec 2.0 (extracts pitch, tone, energy, rhythm)
- **Text** → BERT-base (encodes what they actually said)

Each encoder outputs a 768-dim feature vector. Then we fuse them together and predict the emotion.

The big question was: **what's the best way to combine these three signals?**

## Key Results

We tested three fusion approaches on CMU-MOSEI:

| Method | Accuracy | F1 Score |
|--------|----------|----------|
| Early Fusion (concatenate + MLP) | 89.93% | 0.8947 |
| Late Fusion (weighted voting) | 91.04% | 0.9069 |
| **Cross-Modal Attention** | **96.27%** | **0.9622** |

Cross-modal attention won by a significant margin (McNemar test, p < 0.001).

### The surprising part

When we visualized the attention weights, we expected text to dominate (since late fusion gave text the highest weight at 0.5). Instead:

- **Audio: 68.76%** ← the model relies mostly on voice
- Visual: 26.33%
- Text: 4.91%

Turns out *how* you say something matters way more than *what* you say. Makes sense when you think about sarcasm — "I'm fine" sounds very different depending on the voice.



## The Four Tasks

### Fusion Architecture Comparison

Compared early fusion, late fusion, and cross-modal attention on CMU-MOSEI (rebalanced from 88% neutral to balanced classes, 2674 samples, 7 emotions). Cross-modal attention uses a 2-layer transformer encoder with 4-head multi-head attention (~10.6M params). Ran McNemar's test with Bonferroni correction for statistical significance.

### Parameter-Efficient Fine-Tuning

Tested LoRA, Adapters, and full fine-tuning on wav2vec 2.0 for audio emotion recognition (IEMOCAP, 5 emotions). LoRA with rank=16 achieved the best UAR (38.83%) using only 6.5% of parameters — 0.6M vs 25M for full fine-tuning. The low-rank constraint actually helps by acting as regularization.

###  Zero-Shot Visual Emotion Recognition

Built a pipeline that doesn't need any training:
1. Extract 5 frames uniformly from video
2. Generate captions with BLIP
3. Rewrite captions with LLM to focus on facial emotion cues (eyes, mouth, eyebrows)
4. LLM predicts emotion from rewritten caption
5. Majority voting across frames

Tested on RAVDESS. Emotion-focused rewrites produced much more interpretable outputs than generic captions, even though accuracy numbers were similar on the small test set.

### Text-Based Emotion Recognition

Fine-tuned RoBERTa-base on IEMOCAP transcripts (6 emotion classes). Got 53.95% accuracy and 52.37% macro F1. Session-based split (Sessions 1-4 train, Session 5 test) so speakers in test are completely unseen. This plugs into the fusion pipeline from Task 1 as the text component.

## Datasets

- **CMU-MOSEI** — YouTube video segments, 8 emotions, used for Task 1
- **IEMOCAP** — Acted dyadic conversations, 5-6 emotions, used for Tasks 2 & 4
- **RAVDESS** — Acted emotional speech/song videos, used for Task 3

Note: datasets are not included in this repo due to licensing. You'll need to download them separately:
- CMU-MOSEI: http://multicomp.cs.cmu.edu/resources/cmu-mosei-dataset/
- IEMOCAP: https://sail.usc.edu/iemocap/
- RAVDESS: https://zenodo.org/record/1188976

## Setup



### Requirements

- Python 3.9+
- PyTorch 2.0+
- transformers (Hugging Face)
- numpy, pandas, scikit-learn
- matplotlib, seaborn
- scipy (for statistical tests)

## How to Run

```bash
# Task 1: Fusion comparison
python task1_fusion/cross_modal_attention.py --dataset cmu_mosei --epochs 50

# Task 2: LoRA fine-tuning
python task2_finetuning/lora_finetune.py --rank 16 --dataset iemocap

# Task 3: Zero-shot visual pipeline
python task3_visual_zeroshot/emotion_prediction.py --video_path /path/to/video.mp4

# Task 4: Text baseline
python task4_text_baseline/roberta_emotion.py --dataset iemocap
```

## Pre-trained Encoders Used

- `google/vit-base-patch16-224` — Vision Transformer for face features
- `facebook/wav2vec2-base-960h` — Audio encoder
- `bert-base-uncased` — Text encoder for fusion
- `roberta-base` — Text classifier
- `Salesforce/blip-image-captioning-base` — Image captioning 

## Things we learned

- Cross-modal attention is worth the extra parameters when you have enough training data
- Audio carries way more emotional information than text — the literature underestimates this
- LoRA is genuinely impressive — 68x fewer parameters with equal or better performance
- Class imbalance is a real problem in emotion datasets (88% neutral in CMU-MOSEI) — always check your class distribution before celebrating accuracy numbers
- Statistical tests matter — without McNemar's test, we wouldn't know if the fusion differences were significant or just noise

## Limitations

- CMU-MOSEI rebalanced dataset is small (2674 samples). Results might not hold on larger data.
- English only. Emotional expression varies across cultures.
- No cross-corpus evaluation (train on CMU-MOSEI, test on IEMOCAP). That would be the real test.
- Visual zero-shot was tested on only 6 videos. Needs much larger evaluation.
- Cross-modal attention is 10.6M params vs 323K for late fusion — much heavier.

## Future Work

- Cross-corpus evaluation across CMU-MOSEI, IEMOCAP, and MELD
- Knowledge distillation to compress cross-attention model
- Dimensional emotions (valence/arousal) instead of just categories
- Non-English datasets (CH-SIMS, EmoDB)
- Replace RoBERTa with prompt-based LLM inference for true end-to-end zero-shot



MSc Data Science & Analytics, EPITA Graduate School of Computer Science

Advisor: Alaa Bhakti

## Citation

If you use this work, please cite:

```
@thesis{emosense2026,
  title={Zero-Shot Multimodal Emotion Recognition Using Large Language Models},
  author={Khatiwada, Richa and Pendam, Rahul and Ghouri, Bilal Raza and Malavath, Tharun},
  school={EPITA Graduate School of Computer Science},
  year={2026},
  month={January}
}
```
