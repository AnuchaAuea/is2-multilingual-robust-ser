# IS2 Research State (Living Summary)

> อัปเดตล่าสุด: 2026-12-22 19:21 | แก้ทับของเดิมเสมอ (คงความยาวไม่เกิน 80 บรรทัด)

## เป้าหมายและสถานะรวม (Model 1 v2: Unified Multi-Task SER — 5 ภาษา, 4 อารมณ์)
- **Stage 1 (Dataset Curation & Splits v2):** ✅ เสร็จแล้ว — `5,441` คลิป / `654` ผู้พูด (`en 1,025`, `ja 1,015`, `ko 1,136`, `th 1,060`, `zh 1,205`), Speaker-Disjoint `0` overlap, บังคับ `min_eval_speakers=2` (`esd_zh`/`k_financial_ko` = `6/2/2`), ตัด 4 steers กำกวม (`sarcastic`, `embarrassed`, `nostalgic`, `relieved`)
- **Stage 2 (Preprocessing & Real Noise/RIR v2):** ✅ เสร็จแล้ว — 16kHz mono, RMS -20 dBFS, Noise/RIR/Telephony/Channel EQ + Zero-Mean Unit-Var Norm หลัง augment + Real Disjoint Assets (`scripts/prepare_noise_rir.py`: ESC-50 `220/88`, MIT RIR `216/54`, `0` overlap) + `eval_conditions.csv` (`5,298` แถว = 883 × 6)
- **Stage 3 (Modeling & Training v2):** ✅ เสร็จแล้ว — Dual-Head `Wav2Vec2-XLS-R-300M` + Weighted Layer Sum + **Attentive Statistics Pooling (ASP)** + **SpecAugment (`0.05`)** + Staged LR Warmup + Corpus-Balanced Sampler (`power=0.5`) + Class-Weighted CE + `lang_label_smoothing=0.05` + Val-Set Logit Prior Calibration (`tau`)
- **Stage 4 (Evaluation & Kaggle Workflow):** ✅ เสร็จแล้ว — `64/64 pytest` + `ruff` ผ่าน, push ล่าสุด `e13975e` (เพิ่ม Cell 8 auto-upload HF Hub + ปิด HF/Xet progress bar spam)

## ผลทดลองล่าสุด — Model 1 Clean v2 (`model1_multitask_clean` บน Manifest v2 + Real Noise/RIR)
- **Best Val Emotion UAR:** `73.21%` raw / **`75.22%`** calibrated (`tau=0.70`, Epoch 6/15, Early Stop Ep 11)
- **Clean Test (`883` คลิป):** Emotion UAR **`74.38%`** (v1: 69.14%, `+5.24%`) | Macro-F1 **`74.65%`** | WA `75.54%` | Lang Acc **`88.45%`**
- **All 6 Conditions (`5,298` แถว, Real ESC-50 + MIT RIR):** Emotion UAR **`71.49%`** (v1: 65.72%, `+5.77%`) | Macro-F1 **`71.39%`** | Mean Corrupted UAR **`70.91%`** (**Relative Drop `4.67%`** จาก 5.93%) | Lang Acc **`75.56%`**
- **Per-Class Recall (Overall):** `neutral` 78.3% (F1 79.8%) · `happy` 70.0% · `sad` **71.4%** (`+13.2%`) · `angry` **66.3%** (`+8.4%`)
- **Per-Language Overall UAR:** `zh` **85.53%** · `th` **72.67%** · `en` 67.91% · `ko` **62.47%** · `ja` 51.15%
- **Error Propagation:** ทายภาษาถูก `71.17%` vs ทายภาษาผิด `71.41%` (~0% drop!)
- **จุดที่ยังต้องติดตาม:** (1) ยังไม่ได้รัน `model1_robust` v2 (`noise_0db` Lang Acc ของ Clean อยู่ที่ `61.6%`, เทไป `ko`), (2) `ja` (`basis_ja`) ทายเทไปทาง `happy` เยอะ (51.15% UAR)
- **Efficiency:** `316.4M` params (`1,207 MB`), `116.2 ms/clip` (CUDA T4)
- **Artifacts:** HF Repo `anuchaaue/is2-multilingual-ser-models` (`model1_clean_v2/best.pt` + v1 `model1_clean/best.pt`) · รายงาน v2 ใน `experiments/proposed/model1_v2/model1_clean/` · Notebook `notebooks/notebooke058ecb78f.ipynb`

## แผนการทดลอง (4 แบบ)
1. Unified Multi-Task (Clean + Robust) · 2. Pipeline: Language ID -> SER รายภาษา (โค้ดเสร็จ ยังไม่ได้เทรน) · 3. กลุ่มภาษาใกล้เคียง
4. **เสียง + ข้อความ (NLP)** — ทำในอนาคต (ยังไม่วางแผนเขียนโค้ด) เอกสารออกแบบอนุมัติแล้ว: `docs/superpowers/specs/2026-12-22-model4-text-fusion-design.md` (Whisper -> XLM-R, รวมผลด้วย `α`, เทรนเพิ่ม 1 ตัว)

## Next Steps
- [ ] รัน **Model 1 Robust v2 (`model1_robust.yaml`)** บน Kaggle T4 (`RUN_ROBUST = True`) และอัปโหลด `model1_robust_v2/` ขึ้น HF Hub ผ่าน Cell 8
- [ ] เทียบผล **Model 1 Clean v2 vs Model 1 Robust v2** (ดูการกู้ Lang Acc ใต้ `noise_0db`, `th` ใต้ noise, และผลต่อ `ja`)
- [ ] เทรน **Model 2** บน Kaggle ด้วย `notebooks/kaggle_train_model2.ipynb` (7 ตัว: ตัวเทียบ/จุดเริ่ม `model1_robust_v3`, `model2_lid`, `model2_ser_*` 5 ภาษา) รายละเอียด: `session-logs/2026-12-22/02_model2-pipeline-code.md`
- [ ] ออกแบบและทำ **Model 3 (กลุ่มภาษาใกล้เคียงกัน)** บน Test Set ภาษาหลักเดียวกัน
- [ ] (อนาคต) ทำแบบที่ 4 เสียง + ข้อความ (NLP) ตามเอกสารออกแบบ
