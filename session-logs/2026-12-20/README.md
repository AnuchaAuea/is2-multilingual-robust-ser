# บันทึกงานวิจัย IS2 — 2026-12-20

> Session `408e0579` · ภาพรวมล่าสุดดูที่ [RESEARCH_STATE.md](../RESEARCH_STATE.md)

## สารบัญไฟล์ย่อยของวันนี้

| ลำดับ | ไฟล์ย่อย | สรุปเนื้อหาสั้น ๆ |
| :---: | :--- | :--- |
| 01 | [01_model1-training-eval-code.md](./01_model1-training-eval-code.md) | สร้างข้อ 3 (Model 1 + Trainer), ข้อ 4 (Evaluation + Report), โน้ตบุ๊ก Kaggle T4 และแก้บั๊กจริงบน Kaggle |
| 02 | [02_model1-clean-results-analysis.md](./02_model1-clean-results-analysis.md) | สรุปและวิเคราะห์ผลเทรนจริงของ Model 1 Clean Baseline (Clean UAR 69.14%, Overall 65.72%, Drop 5.93%) |

## Next Steps สำหรับวันทำงานถัดไป
- [ ] รัน **Model 1 Robust SER (`model1_robust.yaml`)** บน Kaggle T4 (`RUN_ROBUST = True`) เพื่อเทียบกับ Clean Baseline
- [ ] (ตัวเลือก) เปลี่ยนชื่อ `notebooks/notebookf823e8eaf0.ipynb` และ commit ผลรายงาน `experiments/proposed/model1_clean/` + บันทึกวันนี้ขึ้น GitHub
- [ ] เริ่มวางแผน **Model 2 (Pipeline 2 ขั้น)** หลังได้ผล Model 1 Robust ครบคู่
