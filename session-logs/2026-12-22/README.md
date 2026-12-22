# บันทึกงานวิจัย IS2 — 2026-12-22

> Session `ccd34b02` · ภาพรวมล่าสุดดูที่ [RESEARCH_STATE.md](../RESEARCH_STATE.md)

## สารบัญไฟล์ย่อยของวันนี้

| ลำดับ | ไฟล์ย่อย | สรุปเนื้อหาสั้น ๆ |
| :---: | :--- | :--- |
| 01 | [01_model1-v2-fixes-and-results.md](./01_model1-v2-fixes-and-results.md) | ตรวจวิเคราะห์ปัญหา Model 1 v1 ทั้ง 8 จุด, แก้โค้ด/ข้อมูล/โมเดลเป็น v2 (`64/64 pytest`), และตรวจผล Model 1 Clean v2 (Clean UAR 74.38%, Overall 71.49% บน Noise/RIR จริง) |
| 02 | [02_model2-pipeline-code.md](./02_model2-pipeline-code.md) | วิเคราะห์ปัญหาจาก v1/v2 และเขียนโค้ด Model 2 (LID + ผู้เชี่ยวชาญ 5 ภาษา) พร้อม notebook ยังไม่ได้เทรน |

## Next Steps สำหรับวันทำงานถัดไป
- [ ] รัน **Model 1 Robust v2 (`model1_robust.yaml`)** บน Kaggle T4 (`RUN_ROBUST = True`) และอัปโหลด `model1_robust_v2/` ขึ้น HF Hub ผ่าน Cell 8
- [ ] เทียบผล **Model 1 Clean v2 vs Model 1 Robust v2** (ดูการกู้ Lang Acc ใต้ `noise_0db`, `th` ใต้ noise, และผลต่อ `ja`)
- [ ] ออกแบบและทำ **Model 2 (Pipeline 2 ขั้น: Language ID -> Per-Language SER)** บน Manifest v2 + Real Noise/RIR ชุดเดียวกัน
- [ ] ออกแบบและทำ **Model 3 (กลุ่มภาษาใกล้เคียงกัน)** บน Test Set ภาษาหลักเดียวกัน
