# 01 — สร้างโค้ดข้อ 3–4 (Model 1 Training, Evaluation) และแก้บั๊กบน Kaggle T4

- **วันที่:** 2026-12-20 (`session 408e0579`)
- **สถานะ:** เสร็จสมบูรณ์ ✅ (`56/56 pytest` + `ruff` ผ่าน, push ขึ้น `AnuchaAuea/is2-multilingual-robust-ser`)

## สิ่งที่สร้างเสร็จ
1. **ข้อ 3: Modeling & Training Strategy (`src/ser/models/`, `src/ser/training/`):**
   - `src/ser/models/proposed/multitask_ser.py`: `MultiTaskSERConfig` + `MultiTaskSERModel` (`facebook/wav2vec2-xls-r-300m` + Learnable Weighted Layer Sum + Masked Mean/Std Pooling + Dual Heads: 4 Emotions + 5 Languages)
   - `src/ser/training/losses.py`: `compute_class_weights` (`inverse_freq` / `effective_num`), `MultiTaskSERLoss` (Class-Weighted CE + `label_smoothing=0.05` หรือ Focal Loss + `lang_loss_weight=0.3`)
   - `src/ser/training/strategy.py` & `trainer.py`: 2-stage warmup (freeze backbone 2 epochs แรก), Differential LR (`2e-5` / `2e-4`), Cosine LR + warmup, T4 16GB defaults (`fp16`, `batch_size=4 × grad_accum=4`, `gradient_checkpointing=true`), Trackio logging, best checkpoint ตาม Val Emotion UAR
   - Configs: `configs/experiments/model1_clean.yaml` และ `model1_robust.yaml` + `scripts/train.py`
2. **ข้อ 4: Evaluation Metrics & Reporting (`src/ser/evaluation/`, `scripts/evaluate.py`):**
   - `metrics.py`, `report.py`, `runner.py`: คำนวณ UAR, Macro-F1, WA, Per-Language, Per-Condition, 2D Language×Condition Matrix, Robustness Relative Drop %, Language-Conditioned Emotion UAR, และ Efficiency (`params_total`, `checkpoint_size_mb`, `avg_inference_ms`)
   - รองรับทั้งโหมด GPU (`--checkpoint`) และโหมด Mac offline (`--predictions-csv`)
3. **โน้ตบุ๊กพร้อมรันบน Kaggle T4 ฟรี:**
   - สร้าง `notebooks/kaggle_train_model1.ipynb` และเก็บหลักฐานรันจริงไว้ที่ `notebooks/notebookf823e8eaf0.ipynb`

## บั๊กจริงที่เจอตอนรันบน Kaggle และแก้เรียบร้อยแล้ว
1. **`datasets >= 4.0` `AudioDecoder` (`abed4d7`):** คอลัมน์ `hf_row["audio"]` เปลี่ยนจาก `dict` เป็น `AudioDecoder` -> แก้ `src/ser/data/dataset.py` ให้ใช้ `Audio(decode=False)` + `soundfile` และรองรับทั้ง `AudioDecoder` / `dict["array"]` / `bytes` พร้อม `preload_hf_datasets()` ก่อน DataLoader แตก worker
2. **`Wav2Vec2` default `layerdrop=0.05` (`9d2e102`):** ทำให้จำนวน `hidden_states` สุ่มเหลือ 24 ชั้นไม่ตรง `layer_weights` (25) -> ปิด `hf_cfg.layerdrop = 0.0`, slice `layer_weights[:L]`, และรันช่วง freeze backbone ภายใต้ `torch.no_grad()`
