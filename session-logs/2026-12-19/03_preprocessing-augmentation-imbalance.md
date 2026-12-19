# 03 — Audio Preprocessing, Augmentation & แนวทางแก้ Class Imbalance

- **วันที่:** 2026-12-19 (`session 408e0579`)
- **สถานะ:** ข้อ 2 เสร็จสมบูรณ์ ✅ (`46/46 pytest` ผ่าน, `ruff` 0 errors)

## สิ่งที่สร้างในข้อ 2 (Preprocessing & Augmentation)
1. **Preprocessing (`src/ser/audio/preprocess.py`) — ทำทุก split:**
   - `to_mono` -> band-limited FFT `resample_waveform` (48kHz -> 16kHz) -> RMS `normalize_loudness` (-20 dBFS + peak limit 0.99) -> `fix_duration` (10s: `random` crop ตอน train / `center` crop ตอน eval)
2. **Acoustic & Channel Augmentation (`src/ser/audio/augment.py`) — ทำเฉพาะ `train`:**
   - `add_noise_snr` (SNR 0, 5, 10, 15, 20 dB; รองรับไฟล์ MUSAN จริง + Pink Noise fallback)
   - `apply_reverb` (FFT convolution กับ RIR จริง + Schroeder synthetic RIR fallback)
   - `apply_telephony` (300–3400 Hz bandpass -> 8 kHz -> G.711 μ-law 8-bit -> 16 kHz)
   - แยก config `configs/augmentation/clean_only.yaml` (Clean Baseline) กับ `acoustic_channel.yaml` (Robust SER + สุ่มไมค์ `thai-ser`)
3. **Remote-Ready Dataset & Deterministic Eval Builder:**
   - `src/ser/data/dataset.py`: `ManifestAudioDataset` (lazy import `torch`/`datasets`, ล็อก `mic_con` ตอน eval) + `AudioBatchCollator`
   - `scripts/build_corrupted_eval.py`: สร้าง `data/manifests/multilingual_5lang/eval_conditions.csv` (**5,100 แถว** = 850 test clips × 6 สภาพเสียง `clean`, `noise_20db`, `noise_10db`, `noise_0db`, `reverb`, `telephony_8k` พร้อม `corruption_seed` คงที่, ขนาด 1.1 MB)
4. **Tests & Environment:**
   - ติดตั้ง `numpy-2.5.5` ใน `.venv` (เพิ่มใน `pyproject.toml` `[dev]`)
   - เพิ่ม 10 unit tests ใน `tests/test_audio_pipeline.py` (ตรวจความถี่หลัง resample, RMS, SNR ±0.1 dB, telephony attenuation, determinism, CLI)

## การตัดสินใจเรื่องแก้ Class Imbalance (~2:1) สำหรับข้อ 3 & 4
- สัดส่วนปัจจุบัน: `neutral` 2,133 (34.7%), `happy` 1,777 (28.9%), `sad` 1,150 (18.7%), `angry` 1,093 (17.8%)
- ใช้ **Class-Weighted Cross-Entropy** (+ option Label Smoothing `0.05` / Focal Loss) เป็นหลัก ไม่เปิดซ้อนกับ `WeightedRandomSampler` เต็มแรง
- เลือก Best Checkpoint และรายงานผลหลักด้วย **Validation Emotion UAR** + **Macro-F1** แยกรายภาษาและสภาพเสียง (ไม่ใช้ WA เป็นเกณฑ์เลือกโมเดล)
