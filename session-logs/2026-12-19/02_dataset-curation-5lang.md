# 02 — Dataset Curation, Label Harmonization & Speaker-Disjoint Splits (5 ภาษา)

- **วันที่:** 2026-12-19 (`session 408e0579`)
- **สถานะ:** เสร็จสมบูรณ์ ✅ (`make test` ผ่าน, `data/raw/` = 0 bytes)

## ปัญหาที่พบและแนวทางแก้
1. **ป้ายอารมณ์แต่ละภาษาไม่เท่ากัน:** ใช้แนวทาง **Canonical 4-Class Harmonization** (`neutral`, `happy`, `sad`, `angry`) ตาม `configs/base.yaml` เพื่อตัดปัญหา Language-Emotion Shortcut และเทียบข้ามเวอร์ชันได้ยุติธรรม
2. **ข้อควรระวังใน `basis-ai/basis-global-emotions` (ได้สิทธิ์ access แล้ว):**
   - ทุกแถวที่ `intensity == "neutral"` ยังติดป้าย `steer` ของ series -> เขียนกฎ `intensity_override` ให้ map เป็น `neutral` ก่อนดู `steer`
   - เดิมตั้ง `max_duration_sec: 15.0` ทำให้คลิป `sad` ที่พูดช้าใน `ja`/`ko` ถูกตัดทิ้งกว่า 60% -> ปรับเป็น `30.0` (และไป crop 10s ตอนเทรน)
   - เพิ่มระบบ `HTTP 422` adaptive window halving + `HTTP 429` pacing/retry + `.jsonl.part` resume และตัดคอลัมน์เสียง `mic_*` ก่อนแคชใน `src/ser/data/hf_fetcher.py`

## ผลลัพธ์ Manifest 5 ภาษา (8 Corpora, สมดุลทุกภาษา)
สร้างไฟล์ที่ `data/manifests/multilingual_5lang/{all,train,val,test}.csv` + `summary.json`:

| ภาษา | รวม (คลิป) | แหล่งข้อมูล | ผู้พูด | `neutral` | `happy` | `sad` | `angry` | Train / Val / Test |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `th` | 1,155 | `basis_th` (597) + `thai_ser_th` (558) | 227 | 408 | 327 | 213 | 207 | 806 / 177 / 172 |
| `zh` | 1,223 | `basis_zh` (223) + `esd_zh` (1,000) | 58 | 338 | 320 | 283 | 282 | 855 / 235 / 133 |
| `ja` | 1,238 | `basis_ja` (1,238) | 73 | 490 | 392 | 193 | 163 | 863 / 188 / 187 |
| `en` | 1,241 | `basis_en` (1,241) | 209 | 456 | 365 | 229 | 191 | 868 / 186 / 187 |
| `ko` | 1,296 | `basis_ko` (896) + `k_financial_ko` (400) | 87 | 441 | 373 | 232 | 250 | 909 / 216 / 171 |
| **รวม** | **6,153** | **8 corpora** | **654** | **2,133** | **1,777** | **1,150** | **1,093** | **4,301 / 1,002 / 850** |

- **Speaker Disjoint Check:** `PASS` (`speaker_overlap_count = 0`)
- **ไฟล์ที่สร้าง/แก้ไข:** `src/ser/data/{schema,harmonize,splits,hf_fetcher,__init__}.py`, `configs/data/multilingual_5lang.yaml`, `scripts/prepare_manifests.py`, `tests/test_data_harmonization.py`
