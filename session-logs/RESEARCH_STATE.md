# IS2 Research State (Living Summary)

> อัปเดตล่าสุด: 2026-12-19 22:02 | แก้ทับของเดิมเสมอ (คงความยาวไม่เกิน 80 บรรทัด)

## เป้าหมายและขอบเขตปัจจุบัน (Model 1 First)
พัฒนา **Multilingual Robust Speech Emotion Recognition (SER)** 5 ภาษา (`th`, `zh`, `ja`, `ko`, `en`) 4 อารมณ์กลาง (`neutral`, `happy`, `sad`, `angry`) โดยเริ่มทำ **แบบที่ 1 (Unified Multi-Task: 1 Backbone + 2 Heads แยกภาษาและอารมณ์)** ให้จบครบ 4 ขั้นก่อนขยายไปแบบที่ 2 (Pipeline) และแบบที่ 3 (Related Languages):
1. **Dataset Curation & Splitting** — ✅ เสร็จแล้ว
2. **Preprocessing & Augmentation** — ✅ เสร็จแล้ว
3. **Modeling & Training Strategy** — 🔜 ขั้นต่อไป (`/plan ข้อ 3`)
4. **Evaluation Metrics** — ⏳ ถัดจากข้อ 3

## สถานะข้อมูลและ Pipeline ล่าสุด
- **ชุดข้อมูล 5 ภาษา (8 corpora, metadata-only บน Mac, `data/raw/` = 0 bytes):**
  - รวม **6,153 คลิป / 654 ผู้พูด** แบ่ง 70/15/15 แบบ **Speaker-Disjoint 100%** (`speaker_overlap_count = 0`)
  - รายภาษา: `th` 1,155 (`basis_th` + `thai_ser_th`), `zh` 1,223 (`basis_zh` + `esd_zh`), `ja` 1,238 (`basis_ja`), `en` 1,241 (`basis_en`), `ko` 1,296 (`basis_ko` + `k_financial_ko`)
  - รายอารมณ์: `neutral` 2,133 · `happy` 1,777 · `sad` 1,150 · `angry` 1,093
  - ไฟล์หลัก: `data/manifests/multilingual_5lang/{all,train,val,test,eval_conditions}.csv` + `summary.json`
- **Preprocessing & Augmentation (`src/ser/audio/`, `src/ser/data/dataset.py`):**
  - Preprocessing: Mono -> 16kHz FFT resample -> RMS -20 dBFS -> Crop 10s (`random` train / `center` eval)
  - Augmentation (train-only): Noise SNR (0–20 dB), RIR Reverb, Telephony (300–3400 Hz + 8kHz + G.711 μ-law), สุ่มไมค์ `thai-ser`, สลับ Clean vs Robust ด้วย `clean_only.yaml` / `acoustic_channel.yaml`
  - Eval Set แบบตายตัว: `eval_conditions.csv` (850 test × 6 conditions = 5,100 แถว พร้อม `corruption_seed`)
- **คุณภาพโค้ด:** `make test` (**46 passed**) · `make lint` (**0 errors**) · `.venv` ลง `numpy-2.5.5` (ไม่ลง `torch` บน Mac)

## ข้อสรุปและการตัดสินใจที่ยืนยันแล้ว
- **Label Harmonization:** ใช้ 4 คลาสกลาง + กฎ `intensity == "neutral"` override สำหรับ `basis-global-emotions` + `max_duration_sec: 30.0` (กู้คลิป `sad` ใน `ja`/`ko` ที่พูดช้า) + `neutral_cap_ratio: 1.25`
- **แก้ Class Imbalance (~2:1):** ใช้ **Class-Weighted Cross-Entropy** (+ option Label Smoothing / Focal Loss) เป็นหลัก ไม่ซ้อนกับ WeightedRandomSampler เต็มแรง และเลือก best checkpoint ด้วย **Validation Emotion UAR** (คู่กับ Macro-F1)

## Next Steps
- [ ] รัน `/plan` วางแผน **ข้อ 3: Modeling & Training Strategy** (Model 1 Dual-Head `Wav2Vec2-XLS-R-300M`, Class-Weighted Multi-Task Loss, Trainer + Trackio + HF Hub upload)
- [ ] ทำ **ข้อ 4: Evaluation Metrics** (`UAR`, `Macro-F1`, `WA` แยกรายภาษา/สภาพเสียง + Latency/Params)
- [ ] รัน smoke test และเทรน Model 1 จริงบน Hugging Face GPU (Clean Baseline -> Robust SER)
