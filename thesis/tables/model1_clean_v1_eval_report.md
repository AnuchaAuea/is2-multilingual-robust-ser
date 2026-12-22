> Run `model1_multitask_clean` (v1). Extracted from the cell output of `notebooks/notebookf823e8eaf0.ipynb`.

# Evaluation Report — model1_multitask_clean

## 1. Overall Summary

| Metric | Value |
| :--- | :---: |
| Total Evaluated Samples | 5100 |
| Emotion UAR (Primary) | **65.72%** |
| Emotion Macro-F1 | **66.20%** |
| Emotion WA (Accuracy) | 68.43% |
| Language Accuracy (WA) | 70.61% |
| Language Macro-F1 | 70.80% |
| Clean Emotion UAR | 69.14% |
| Mean Corrupted Emotion UAR | 65.04% |
| Relative Robustness Drop | 5.93% |

## 2. Per-Language Performance

| Language | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `en` | 1122 | 72.62% | 73.62% | 75.31% | 99.82% |
| `ja` | 1122 | 59.79% | 60.59% | 68.36% | 52.76% |
| `ko` | 1026 | 58.20% | 57.31% | 60.62% | 80.99% |
| `th` | 1032 | 63.50% | 64.39% | 65.89% | 62.40% |
| `zh` | 798 | 71.84% | 71.16% | 72.18% | 51.88% |

## 3. Per-Condition Performance

| Condition | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 850 | 69.14% | 70.42% | 72.94% | 84.94% |
| `noise_0db` | 850 | 63.05% | 61.56% | 62.59% | 54.71% |
| `noise_10db` | 850 | 66.16% | 65.94% | 67.65% | 64.47% |
| `noise_20db` | 850 | 67.63% | 68.32% | 70.47% | 75.29% |
| `reverb` | 850 | 62.96% | 63.94% | 67.18% | 57.53% |
| `telephony_8k` | 850 | 65.40% | 66.29% | 69.76% | 86.71% |

## 4. Language x Condition Emotion UAR Matrix

| Language | `clean` | `noise_0db` | `noise_10db` | `noise_20db` | `reverb` | `telephony_8k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `en` | 74.43% | 70.85% | 76.47% | 76.54% | 68.52% | 68.91% |
| `ja` | 62.44% | 57.08% | 57.42% | 60.49% | 59.43% | 61.90% |
| `ko` | 62.51% | 55.35% | 57.12% | 55.84% | 60.28% | 58.08% |
| `th` | 62.48% | 62.74% | 66.64% | 63.38% | 59.00% | 66.74% |
| `zh` | 82.86% | 64.79% | 68.61% | 79.52% | 65.76% | 69.52% |

## 5. Emotion Performance Conditioned on Language Prediction

| Subset | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA |
| :--- | :---: | :---: | :---: | :---: |
| Language Correct | 3601 | 67.30% | 67.57% | 68.70% |
| Language Wrong | 1499 | 60.53% | 60.92% | 67.78% |

## 6. Model Efficiency

| Metric | Value |
| :--- | :---: |
| `avg_inference_ms` | 118.48 |
| `backbone` | facebook/wav2vec2-xls-r-300m |
| `checkpoint_size_mb` | 1206.48 |
| `device` | cuda |
| `params_total` | 316235426 |
| `params_trainable` | 312025250 |
