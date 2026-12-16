# Data Directory

ไฟล์เสียงและข้อมูลทั้งหมดในโฟลเดอร์นี้ถูกกันไว้ใน `.gitignore` (ยกเว้นไฟล์ `README.md` และ `.gitkeep`)

## Subdirectories
- `raw/` — ชุดข้อมูลเสียงดิบต้นฉบับ แยกตามชื่อ corpus/ภาษา (ห้ามแก้ไขไฟล์ต้นฉบับ)
- `noise_and_rir/` — ไฟล์เสียงรบกวน (เช่น MUSAN, DEMAND) และ Room Impulse Responses (RIR)
- `manifests/` — ไฟล์ metadata กลาง (CSV/JSONL) สำหรับแบ่ง split แบบ speaker-disjoint
- `processed/` — เสียงที่ resample เป็น 16 kHz mono หรือ cached features
- `eval_corrupted/` — ชุดทดสอบที่จำลอง noise (ตามระดับ SNR), reverb และ telephony แบบ deterministic เพื่อเทียบโมเดลให้ยุติธรรม

## Standard Manifest Schema (`data/manifests/*.csv`)

| Column | Description | Example |
|---|---|---|
| `utterance_id` | รหัสเฉพาะของคลิป | `iemocap_ses01_f_0001` |
| `audio_path` | พาธของไฟล์เสียง (relative จาก root หรือ HF dataset path) | `data/processed/iemocap/ses01_f_0001.wav` |
| `speaker_id` | รหัสผู้พูด (ใช้คุม speaker-independent split) | `iemocap_s01_f` |
| `language` | รหัสภาษา ISO 639-1 | `en`, `th`, `de`, `zh` |
| `corpus` | ชื่อชุดข้อมูลต้นทาง | `iemocap`, `emodb`, `thai_ser` |
| `emotion` | ป้ายอารมณ์ที่ปรับมาตรฐานแล้ว | `neutral`, `happy`, `sad`, `angry` |
| `split` | กลุ่มข้อมูล | `train`, `val`, `test` |
| `duration_sec` | ความยาวเสียง (วินาที) | `3.42` |

## Hugging Face Hub Sync
เก็บชุดข้อมูลและ manifest ที่เตรียมเสร็จแล้วบน **private HF Dataset repo** และติด Git tag ตามเวอร์ชัน (เช่น `v1-4class-multilingual`) เพื่อให้เครื่องเทรนบน Hugging Face ดึงข้อมูลชุดเดียวกันได้ทุกครั้ง
