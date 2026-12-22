> Run `model1_multitask_clean` (v2). Extracted from the cell output of `notebooks/notebooke058ecb78f.ipynb`.

# Evaluation Report — model1_multitask_clean

## 1. Overall Summary

| Metric | Value |
| :--- | :---: |
| Total Evaluated Samples | 5298 |
| Emotion UAR (Primary) | **71.49%** |
| Emotion Macro-F1 | **71.39%** |
| Emotion WA (Accuracy) | 72.52% |
| Language Accuracy (WA) | 75.56% |
| Language Macro-F1 | 76.35% |
| Clean Emotion UAR | 74.38% |
| Mean Corrupted Emotion UAR | 70.91% |
| Relative Robustness Drop | 4.67% |

## 2. Per-Language Performance

| Language | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `en` | 924 | 67.91% | 68.50% | 72.29% | 97.08% |
| `ja` | 906 | 51.15% | 51.75% | 64.57% | 63.47% |
| `ko` | 1140 | 62.47% | 60.35% | 61.75% | 98.95% |
| `th` | 942 | 72.67% | 73.30% | 74.63% | 51.80% |
| `zh` | 1386 | 85.53% | 85.37% | 85.28% | 66.02% |

## 3. Per-Condition Performance

| Condition | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA | Lang Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `clean` | 883 | 74.38% | 74.65% | 75.54% | 88.45% |
| `noise_0db` | 883 | 64.26% | 63.46% | 63.99% | 61.61% |
| `noise_10db` | 883 | 71.94% | 71.87% | 73.05% | 66.25% |
| `noise_20db` | 883 | 73.26% | 73.97% | 75.20% | 76.44% |
| `reverb` | 883 | 74.02% | 74.60% | 75.76% | 70.78% |
| `telephony_8k` | 883 | 71.06% | 70.27% | 71.57% | 89.81% |

## 4. Language x Condition Emotion UAR Matrix

| Language | `clean` | `noise_0db` | `noise_10db` | `noise_20db` | `reverb` | `telephony_8k` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `en` | 70.17% | 60.59% | 69.45% | 69.18% | 72.18% | 65.88% |
| `ja` | 47.86% | 54.38% | 56.40% | 51.24% | 48.42% | 48.62% |
| `ko` | 63.39% | 59.00% | 62.85% | 64.89% | 66.65% | 58.02% |
| `th` | 77.52% | 58.23% | 73.28% | 73.57% | 78.31% | 75.07% |
| `zh` | 91.18% | 76.24% | 82.61% | 88.79% | 86.20% | 88.13% |

## 5. Emotion Performance Conditioned on Language Prediction

| Subset | Support | Emotion UAR | Emotion Macro-F1 | Emotion WA |
| :--- | :---: | :---: | :---: | :---: |
| Language Correct | 4003 | 71.17% | 71.10% | 72.12% |
| Language Wrong | 1295 | 71.41% | 70.26% | 73.75% |

## 6. Model Efficiency

| Metric | Value |
| :--- | :---: |
| `avg_inference_ms` | 116.2 |
| `backbone` | facebook/wav2vec2-xls-r-300m |
| `checkpoint_size_mb` | 1206.99 |
| `device` | cuda |
| `logit_prior_tau` | 0.7 |
| `params_total` | 316366755 |
| `params_trainable` | 312156579 |
