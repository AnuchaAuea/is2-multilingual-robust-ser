# 01 — ตรวจวิเคราะห์ Model 1 v1, แก้ครบทั้ง 8 จุด และผล Model 1 Clean v2

- **วันที่ปิดงาน:** 2026-12-22 (`session ccd34b02`, รันเทรนและแก้โค้ดช่วง 2026-12-20)
- **Commits ที่ push ขึ้น `origin/main`:** `97489e0` (แก้ทั้ง 8 จุด), `fda806a` (ปิด log spam ของ HF/Xet), `e13975e` (เพิ่ม Cell 8 อัปโหลด checkpoint/report ขึ้น HF Hub)
- **การทดสอบ:** `64/64 pytest` + `ruff check` ผ่านทั้งหมด
- **แหล่งไฟล์ผลลัพธ์ v2:**
  - รายงานในเครื่อง: `experiments/proposed/model1_v2/model1_clean/{train_history.json, eval/eval_report.md, eval/eval_report.json, eval/predictions.csv}`
  - Notebook หลักฐานรันจริง: `notebooks/notebooke058ecb78f.ipynb`
  - Checkpoint: Private HF Repo `anuchaaue/is2-multilingual-ser-models` (`model1_clean_v2/best.pt`)

## สิ่งที่ปรับปรุงทั้ง 8 จุด (Model 1 v1 -> v2)
1. **Zero-Mean Unit-Variance Norm (`do_normalize=True`):** เพิ่ม `normalize_zero_mean_unit_var` ใน `src/ser/audio/preprocess.py` และรันหลัง augment/corruption ใน `dataset.py` ให้ตรงการ pretrain ของ XLS-R-300M
2. **Staged LR Warmup:** เพิ่ม `staged_cosine_lr_multiplier` ใน `strategy.py` + แยก `group_name` (`backbone`/`head`) ให้ backbone เริ่ม warmup ใหม่หลังปลดล็อกที่ Epoch 3
3. **DataLoader Worker RNG:** เพิ่ม `reseed_rng` + `seed_dataloader_worker` + `torch.Generator` ใน `dataset.py` / `trainer.py` กันสุ่มซ้ำข้าม worker/epoch
4. **Real Noise & RIR แยก `train/` และ `eval/` (`0` overlap):** สร้าง `scripts/prepare_noise_rir.py` (รองรับ 24-bit PCM WAV) โหลด **ESC-50** 44 หมวดไม่รวมเสียงคน (`220` train fold 1–4 / `88` eval fold 5) และ **MIT Environmental IR** (`216` train / `54` eval) + `resolve_split_asset_files` กัน leakage
5. **ลด Overfitting Language Head & Config ตรงกัน:** เพิ่ม `lang_label_smoothing: 0.05` ใน `losses.py` และตั้ง `epochs: 15` เท่ากันทั้ง Clean และ Robust
6. **ลด Corpus Shortcut:** เพิ่ม `apply_channel_eq` (`acoustic_channel.yaml`, `prob: 0.4`) และ `WeightedRandomSampler` (`corpus_balance_power: 0.5`)
7. **แก้ Single-Speaker Test Set & ตัด Steer กำกวม:** ปรับ `splits.py` ให้ `min_eval_speakers=2` (`esd_zh` และ `k_financial_ko` เปลี่ยนจาก `7/2/1` -> `6/2/2`) และตัด 4 steers ที่ผล v1 ยืนยันว่ากำกวม (`sarcastic`, `embarrassed`, `nostalgic`, `relieved`) -> Manifest v2: **`5,441` คลิป / `654` ผู้พูด (`0` overlap) / `eval_conditions.csv = 5,298` แถว (`883 × 6`)**
8. **สถาปัตยกรรมและการปรับเทียบ:** เปลี่ยนเป็น **Attentive Statistics Pooling (ASP)** (`attn_dim=128`), เปิด **Wav2Vec2 SpecAugment (`0.05`)**, และเพิ่ม **Val-Set Logit Prior Adjustment (`tune_logit_prior_tau`)** ใน `trainer.py` / `runner.py` + เพิ่ม Cell 8 auto-upload ใน `kaggle_train_model1.ipynb`

## ผลทดลอง Model 1 Clean v2 เทียบ v1 (รัน Kaggle T4, Early Stop Ep 11, Best = Ep 6)
- **Best Val Emotion UAR:** `69.95%` (v1) -> **`73.21%` raw / `75.22%` calib (`tau=0.70`)**
- **Clean Test (`883` คลิป):** Emotion UAR `69.14%` -> **`74.38%` (`+5.24%`)** | Macro-F1 **`74.65%`** | Lang Acc `84.94%` -> **`88.45%`**
- **All 6 Conditions (`5,298` แถว, Noise/RIR จริง):** Emotion UAR `65.72%` -> **`71.49%` (`+5.77%`)** | Macro-F1 **`71.39%`** | Mean Corrupted UAR **`70.91%`** (**Relative Drop `4.67%`** จาก `5.93%`) | Lang Acc **`75.56%`**
- **Per-Class Recall (Overall):** `neutral` 78.3% (F1 79.8%) · `happy` 70.0% · **`sad` 71.4% (`+13.2%`)** · **`angry` 66.3% (`+8.4%`)**
- **Per-Language Overall UAR:** `zh` **85.53%** (`+13.69%`) · `th` **72.67%** (`+9.17%`) · `en` 67.91% · `ko` **62.47%** (`+4.27%`) · `ja` 51.15% (ดรอปเพราะทายเทไปทาง `happy` เยอะโดยเฉพาะผู้พูด `basis_ja_u_0954c496`)
- **Error Propagation:** เมื่อทายภาษาถูก `71.17%` vs เมื่อทายภาษาผิด `71.41%` (~0% drop!)
- **สถานะปัญหา v1:** แก้จบ 6/8 ข้อ, อีก 2 ข้อดีขึ้นชัดแต่รอดูผล **Model 1 Robust v2** (ใต้ `noise_0db` โมเดล Clean ยังทายภาษาผิด `61.6%` และ `ja` ยังทาย `happy` เยอะ)
