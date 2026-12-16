# Thesis (IS2) Documentation

พื้นที่สำหรับเอกสารเล่มวิจัยอิสระ (IS2) แยกออกจากโค้ดและการทดลองอย่างชัดเจน

## Subdirectories
- `proposal/` — ข้อเสนอโครงร่าง IS2 และเอกสารประกอบการสอบโครงร่าง
- `chapters/` — เนื้อหาเล่มบทที่ 1–5 (Word / LaTeX / Markdown)
- `figures/` — รูปกราฟคุณภาพสูงและแผนภาพสถาปัตยกรรมสำหรับใส่ในเล่ม (เช่น PNG 300 DPI / PDF / SVG)
- `tables/` — ตารางสรุปผลทดลองที่ส่งออกจากผลประเมิน (CSV / Markdown / LaTeX)
- `slides/` — สไลด์นำเสนอความคืบหน้าและสอบจบ IS2
- `literature/` — เปเปอร์อ้างอิง บันทึกสรุปวรรณกรรม และไฟล์บรรณานุกรม (`.bib`)

## Syncing Results into the Thesis
1. ดึงผลประเมิน balanced metrics (`UAR`, `Macro-F1`, `WA`) แยกรายภาษาและรายสภาพเสียงจาก Trackio / `scripts/evaluate.py`
2. บันทึกตารางสรุปไว้ที่ `thesis/tables/` และบันทึกกราฟพร้อมชื่อรุ่นการทดลองไว้ที่ `thesis/figures/`
3. ระบุชื่อ run หรือ HF revision tag กำกับไว้ใน caption/หมายเหตุ เพื่อย้อนกลับไปตรวจสอบผลทดลองได้ทุกเมื่อ
