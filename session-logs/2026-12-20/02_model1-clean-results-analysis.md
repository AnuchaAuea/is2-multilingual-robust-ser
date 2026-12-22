# 02 — ผลทดลองและวิเคราะห์ Model 1 Clean Baseline (`model1_multitask_clean`)

- **วันที่:** 2026-12-20 (`session 408e0579`)
- **แหล่งไฟล์ผลลัพธ์:**
  - รายงานในเครื่อง: `experiments/proposed/model1_clean/{train_history.json, eval/eval_report.md, eval/eval_report.json, eval/predictions.csv}`
  - Checkpoint (`1.27 GB`): Private Hugging Face Repo `https://huggingface.co/anuchaaue/is2-multilingual-ser-models` (`model1_clean/best.pt`)

## สรุปผลตัวเลขหลัก (รันบน Kaggle T4, 15 Epochs, Best = Epoch 10)
- **Best Validation Emotion UAR:** `69.95%` (Epoch 10; Epoch 1–2 frozen พุ่ง 29.8% -> 48.8%, Epoch 3 unfreeze กระโดดเป็น 64.3%)
- **Clean Test Set (`850` คลิป):** Emotion UAR **`69.14%`** | Macro-F1 **`70.42%`** | WA `72.94%` | Lang Acc **`84.94%`**
- **All 6 Conditions (`5,100` แถว):** Emotion UAR **`65.72%`** | Macro-F1 **`66.20%`** | WA `68.43%` | Lang Acc `70.61%`
- **Robustness Summary:** Clean UAR `69.14%` -> Mean Corrupted UAR `65.04%` (**Relative Drop = `5.93%`**)
- **Model Efficiency:** `316,235,426` params (`1,206.48 MB`), `avg_inference_ms = 118.48 ms/clip` (CUDA T4)

### ตาราง Per-Language & Per-Condition (Emotion UAR)
| Language | Clean | `noise_20db` | `noise_10db` | `noise_0db` | `reverb` | `telephony_8k` | Overall UAR | Overall Lang Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `en` | 74.43% | 76.54% | 76.47% | 70.85% | 68.52% | 68.91% | 72.62% | 99.82% |
| `zh` | 82.86% | 79.52% | 68.61% | 64.79% | 65.76% | 69.52% | 71.84% | 51.88% |
| `th` | 62.48% | 63.38% | 66.64% | 62.74% | 59.00% | 66.74% | 63.50% | 62.40% |
| `ja` | 62.44% | 60.49% | 57.42% | 57.08% | 59.43% | 61.90% | 59.79% | 52.76% |
| `ko` | 62.51% | 55.84% | 57.12% | 55.35% | 60.28% | 58.08% | 58.20% | 80.99% |
| **All** | **69.14%** | **67.63%** | **66.16%** | **63.05%** | **62.96%** | **65.40%** | **65.72%** | **70.61%** |

## ข้อค้นพบสำคัญสำหรับบทที่ 4 (Error Analysis)
1. **Language Head Bias ใต้ Noise/Reverb:** Language Acc ตกจาก `84.94%` (clean) เหลือ `54.71%` (`noise_0db`) และ `57.53%` (`reverb`) โดยโยนไปทาย `en` (`en` recall `99.82%`, precision `51.00%`) แต่ตัว Emotion Head ของ Model 1 ยังทำได้ **`60.53% UAR`** แม้ใน 1,499 คลิปที่ทายภาษาผิด (เทียบ `67.30%` เมื่อทายภาษาถูก) -> เป็นหลักฐานสำคัญเรื่องความทนทานต่อ Error Propagation เหนือ Model 2
2. **Corpus Cleanliness vs Noise Drop (`zh` vs `th`):** `zh` ได้ Clean สูงสุด (`82.86%`) แต่ร่วงหนักสุด `-18%` ใต้ `noise_0db` (เพราะ `esd_zh` clean มาก) ขณะที่ `th` ทน `telephony_8k` (`66.74%`) ได้ดีเพราะมีหลายสภาพไมค์จาก `thai-ser`
3. **Arousal–Valence Confusion:** คู่ที่สับสนมากสุดคือ `sad -> neutral` (215 ครั้ง, Low-Arousal) และ `angry -> happy` (199 ครั้ง, High-Arousal)
