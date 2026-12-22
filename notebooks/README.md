# Notebooks Directory

ใช้โฟลเดอร์นี้สำหรับงานสำรวจและวิเคราะห์เท่านั้น:
- สำรวจการกระจายของภาษา อารมณ์ ผู้พูด และความยาวเสียง (EDA)
- ตรวจสอบสเปกโตรแกรมและฟังตัวอย่างเสียงหลังผ่าน noise/RIR/telephony augmentation
- พล็อตกราฟความทนทานต่อ SNR/ช่องสัญญาณ และ confusion matrix เพื่อส่งออกไปยัง `thesis/figures/`

## Rules
- **ไม่วางโค้ด training loop หลักไว้ใน notebook** — โค้ดที่ใช้ซ้ำต้องอยู่ใน `src/ser/` และเรียกผ่าน `scripts/`
- ตั้งชื่อไฟล์เรียงลำดับชัดเจน เช่น `01_eda_corpora.ipynb`, `02_inspect_corruptions.ipynb`, `03_plot_chapter4_results.ipynb`

## รันบน Kaggle จาก GitHub Actions

Workflow `.github/workflows/kaggle.yml` (กดรันเองที่แท็บ Actions → Kaggle)

**ตั้งค่าครั้งเดียว** (GitHub → Settings → Secrets and variables → Actions)

| ชนิด | ชื่อ | ค่า |
|---|---|---|
| Secret | `KAGGLE_API_TOKEN` | token จาก kaggle.com → Settings → API |
| Variable | `KAGGLE_USERNAME` | ชื่อผู้ใช้ Kaggle |
| Variable (ไม่บังคับ) | `KAGGLE_KERNEL_SLUG` | ชื่อ notebook บน Kaggle (ค่าเริ่มต้น `is2-train-model1`) |

**`HF_TOKEN`** เลือกได้สองวิธี
- เพิ่ม GitHub Secret `HF_TOKEN` (แนะนำ) workflow จะใส่ลงใน notebook ที่ส่งขึ้น Kaggle ค่า token จะอยู่ในซอร์สของ notebook นั้น จึงห้ามเปลี่ยนเป็น public
- หรือแนบ Secret บน Kaggle เอง (Add-ons → Secrets) เพราะ API ตั้งให้ไม่ได้

| action | ทำอะไร |
|---|---|
| `check` | ทดสอบ token |
| `smoke` | ส่ง notebook ไปรัน smoke test บน GPU |
| `robust` | เทรนและประเมิน Model 1 Robust แล้วอัปโหลดขึ้น HF Hub |
| `status` | ดูสถานะการรันล่าสุด |
| `download` | ดึงรายงานมาเป็น artifact (ไม่รวม checkpoint) |

`smoke` และ `robust` ไม่รัน cell ของ Clean จึงไม่ทับ checkpoint เดิม
