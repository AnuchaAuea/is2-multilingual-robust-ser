# 01 — วางกรอบการทดลอง IS2 และระบบติดตามงานวิจัย

- **วันที่:** 2026-12-19 (`session 408e0579`)

## ประเด็นที่พูดคุย
1. **การเทรนบน Hugging Face กับการจัดเก็บข้อมูล (Hybrid Workflow)**
   - เทรนบนคลาวด์ Hugging Face (AutoTrain, HF Jobs, Spaces) กับดาต้าเซตบน Hub -> **ไม่ต้องโหลดไฟล์เสียง `.wav` ลงเครื่อง Mac**
   - เครื่อง Mac M4 ใช้เขียนโค้ด, เตรียม Manifest CSV (metadata-only), และรัน unit tests; เครื่อง GPU บน HF ดึงเสียงจริงตามพิกัดใน Manifest ไปเทรน
2. **แผนเปรียบเทียบ 3 เวอร์ชันของ IS2**
   - **แบบที่ 1 (Unified Multi-Task):** โมเดลเดียว 2 หัว แยกทั้ง 5 ภาษาและ 4 อารมณ์ (1 Backbone + 2 Heads)
   - **แบบที่ 2 (Pipeline 2 ขั้น):** โมเดลแยกภาษาก่อน แล้วส่งต่อไปโมเดลแยกอารมณ์เฉพาะภาษานั้น (วัดเพิ่มเรื่อง Error Propagation + Latency + ขนาดโมเดลรวม)
   - **แบบที่ 3 (Related Languages):** โครงสร้างแบบที่ 1 แต่จับคู่ภาษาใกล้เคียงกัน (ต้องมีภาษาหลักร่วมกันบน Test Set เดียวกันเพื่อเทียบผลอย่างยุติธรรม)
3. **ลำดับ Pipeline 4 ขั้น (เริ่มจากแบบที่ 1 ก่อน)**
   1. Dataset Curation & Splitting
   2. Preprocessing & Augmentation
   3. Modeling & Training Strategy
   4. Evaluation Metrics

## การตัดสินใจ (Decisions)
- โฟกัสทำ **แบบที่ 1 (Model 1)** ให้จบครบ 4 ขั้นก่อน แล้วค่อยต่อแบบที่ 2 และแบบที่ 3
- ติดตั้ง Workspace Hook ใน `~/Desktop/IS2/.agents/hooks.json` + `session_summary_hook.py`:
  - 0 โทเค็นเพิ่มระหว่างคุยปกติ (ทริกเกอร์เฉพาะเมื่อพิมพ์คำปิดงาน เช่น `จบงาน`, `สรุปวันนี้`, `wrap up`)
  - เก็บ `RESEARCH_STATE.md` (<= 80 บรรทัด) + โฟลเดอร์รายวัน `YYYY-MM-DD/` แยกไฟล์ย่อยตามหัวข้อ
- ใส่ `HF_TOKEN` ใน `~/Desktop/IS2/.env` (สิทธิ์ `600`, อยู่ใน `.gitignore`; ควร rotate ภายหลัง)
