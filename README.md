# Explainable COVID-19 Chest X-Ray Classification with a Fine-Tuned DeiT

A Vision Transformer (DeiT-base) fine-tuned to classify chest X-rays as **COVID-19**, **Normal** or
**Viral Pneumonia**, plus a faithfulness comparison of three saliency methods (attention rollout,
Grad-CAM, input gradient) against a random baseline, using entropy, deletion/insertion AUC and AOPC.

**Result:** 96.78% accuracy on a held-out test set of 435 images (145 per class); 95% CI
94.7–98.1%, Cohen's κ 0.952. Explainability metrics are not published yet: the earlier run was
invalid (see [Explainability](#explainability)) and has to be redone with the checkpoint.

## Pipeline

```
PNG chest X-ray
  -> resize 224x224, ImageNet normalization (+ flip / rotate ±10° / brightness jitter in training)
  -> DeiT-base/16 (timm deit_base_patch16_224, ImageNet-pretrained)
       blocks 0-7 frozen, blocks 8-11 + norm layers + 3-class head trained
  -> softmax over {COVID, Normal, Viral Pneumonia}
  -> saliency: attention rollout, Grad-CAM on the last block, input gradient
  -> faithfulness: entropy, deletion / insertion curves, AOPC, each against a random pixel order
```

| Script | What it does | Outputs |
|---|---|---|
| `train.py` | fine-tunes DeiT-base, keeps the checkpoint with the best val accuracy | `deit_best.pth`, `training_curves.png` |
| `evaluation_scores.py` | scores `deit_best.pth` on the test split, including κ, MCC, specificity and a Wilson CI | `evaluation_metrics.{txt,json,csv}`, `confusion_matrix_eval.png` |
| `explainable_model.py` | saliency maps and faithfulness metrics for a seeded random sample of test images (refuses to run without the checkpoint) | `explainability_comparison.png`, `explainability_curves.png`, `explainability_results.{txt,json,csv}` |
| `xai_evaluation.py` | `attention_rollout`, `input_gradient`, `calculate_entropy`, `deletion_insertion_aopc`, `random_order` | |
| `cm_metrics.py` | metrics derived from a confusion matrix; run alone to recompute them for the committed matrix | `derived_metrics.json` |
| `tests/` | metric checks on small models with known answers | |

## Data

`COVID_19_dataset/` in `ImageFolder` layout, balanced across classes:

| Split | COVID | Normal | Viral Pneumonia | Total |
|---|---:|---:|---:|---:|
| train | 1000 | 1000 | 1000 | 3000 |
| val | 200 | 200 | 200 | 600 |
| test | 145 | 145 | 145 | 435 |

## Model and training

- **Backbone**: `deit_base_patch16_224` from timm, ImageNet-pretrained, 16x16 patches
  (196 patch tokens + CLS), new 3-class linear head.
- **Partial fine-tuning**: all parameters frozen, then transformer blocks 8-11, all LayerNorms
  and the head unfrozen. The early blocks keep their generic ImageNet features.
- **Loss**: cross-entropy with inverse-frequency class weights (the training split is balanced, so
  the weights come out equal; the code handles imbalanced splits).
- **Optimizer**: AdamW, lr 3e-4, weight decay 1e-4, cosine annealing to 1e-6 over 25 epochs,
  batch size 64, gradient clipping at 1.0.
- **Model selection**: the checkpoint with the best validation accuracy is saved. Validation
  accuracy peaked at about 0.978 at epoch 6 and stayed between roughly 0.925 and 0.965 afterwards.
- Runs on Apple MPS, CUDA or CPU (picked automatically).

![Training Curves](training_curves.png)

## Results (test set, 435 images)

From `evaluation_metrics.txt`:

| Class | Precision | Recall | F1 | Support |
|---|:---:|:---:|:---:|:---:|
| COVID | 0.9474 | 0.9931 | 0.9697 | 145 |
| Normal | 0.9781 | 0.9241 | 0.9504 | 145 |
| Viral Pneumonia | 0.9795 | 0.9862 | 0.9828 | 145 |
| **Macro avg** | **0.9683** | **0.9678** | **0.9676** | **435** |

Overall accuracy **0.9678**. COVID recall is the highest (0.9931); most errors are Normal images
predicted as another class (Normal recall 0.9241).

Derived from the confusion matrix (`python cm_metrics.py`, written to `derived_metrics.json`):

| Metric | Value |
|---|---:|
| Accuracy, 95% Wilson CI | 0.9467 – 0.9807 |
| Cohen's κ | 0.9517 |
| MCC | 0.9522 |
| COVID sensitivity / specificity | 0.9931 / 0.9724 |
| Normal sensitivity / specificity | 0.9241 / 0.9897 |
| Viral Pneumonia sensitivity / specificity | 0.9862 / 0.9897 |

The matrix was transcribed from `confusion_matrix_eval.png`; it reproduces every precision, recall
and F1 value above. `evaluation_scores.py` now writes these metrics and the matrix itself on the
next run.

![Confusion Matrix](confusion_matrix.png)

## Explainability

### Methods

1. **Attention rollout** (Abnar & Zuidema, 2020). Each block's attention is averaged over heads,
   mixed 50/50 with the identity for the residual path, row-normalised and multiplied through the
   12 layers. The CLS row over the 196 patch tokens is reshaped to 14x14 and upsampled to 224x224.
   timm's fused attention never materialises the attention matrix, so it is switched off during
   the forward pass and restored afterwards.
2. **Grad-CAM** (`pytorch-grad-cam`) on `blocks[-1].norm1`. A `reshape_transform` drops the CLS
   token and reshapes the 196 patch tokens into a 14x14 grid.
3. **Input gradient**: the channel-mean absolute gradient of the predicted logit with respect to
   the input. Earlier versions of this repo labelled this method "Attention Rollout".
4. **Random**: a random pixel order. Any method that doesn't beat it on deletion, insertion and
   AOPC is not telling you which pixels the model uses.

### Faithfulness metrics (`xai_evaluation.py`)

| Metric | How it is computed | Better |
|---|---|---|
| Entropy | Shannon entropy of the heatmap normalised to a distribution | lower = more focused |
| Deletion AUC | remove pixels in saliency order over 20 steps (set to 0 in normalised space, the dataset mean colour); area under P(predicted class) vs fraction removed, trapezoid rule | lower |
| Insertion AUC | start from the mean-colour image and reveal pixels in saliency order; same area | higher |
| AOPC | mean drop from the original probability over the deletion steps | higher |

`deletion_insertion_aopc` rejects a heatmap whose shape differs from the image, so a 14x14
patch-level map can't be scored against 224x224 pixels by mistake.
`tests/test_xai_evaluation.py` checks the metrics on a small model whose relevant pixels are
known: the true saliency map must beat a random order on all three measures, the curves must start
and end at the full and blank images, and attention rollout must run on a small timm ViT.

### Results

None yet. The previous results (6 images, AOPC 0.0000 for both methods) were invalid and have been
removed:

- That run very likely used an untrained classification head. When `deit_best.pth` was missing,
  `explainable_model.py` printed a warning and carried on with ImageNet weights and a random
  3-class head. Prediction confidences of 40-53% on 3 classes, and 3 of 6 sampled images correct,
  fit that, not a model with 96.78% test accuracy. The script now exits if the checkpoint is
  missing.
- The 6 images were chosen as 3 correct and 3 wrong predictions, which is not a representative
  sample. The script now scores a seeded random sample (`--num-images`, default 100).
- The method called "Attention Rollout" was an input-gradient map. Real rollout is now implemented.

To produce the numbers, on a machine with the checkpoint:

```bash
python explainable_model.py --num-images 435   # the whole test split
```

It writes per-image and mean ± std metrics for all four methods to
`explainability_results.{json,csv,txt}`, example overlays to `explainability_comparison.png`
and the average curves to `explainability_curves.png`.

## Setup and usage

```bash
git clone https://github.com/aadvikchaturvedi/Explainable-COVID-19-Chest-X-Ray-Classification-Using-Fine-Tuned-Vision-Transformers.git
cd Explainable-COVID-19-Chest-X-Ray-Classification-Using-Fine-Tuned-Vision-Transformers
pip install -r requirements.txt

python train.py                 # writes deit_best.pth and training_curves.png
python evaluation_scores.py     # test-set metrics and confusion matrix
python explainable_model.py     # saliency figure, curves and XAI metrics
python -m pytest tests          # metric checks, no checkpoint or GPU needed
```

`deit_best.pth` is not committed, so run `train.py` first. The scripts expect to be run from the
repository root with `COVID_19_dataset/{train,val,test}/<class>/` present. `train.py` calls the
macOS `caffeinate` command to keep the laptop awake; on other systems it prints a warning and
continues.

## Limitations and next steps

- Run `explainable_model.py` with the checkpoint and publish the results.
- Deletion fills removed pixels with 0 in normalized space (the dataset mean colour, not black);
  a blurred baseline is a common alternative.
- No patient-level split information is available, so leakage between splits cannot be ruled out.
  The model is a course/research exercise and not validated for clinical use.

---
Created for the DTU Explainable Vision task. Author: Aadvik Chaturvedi.
