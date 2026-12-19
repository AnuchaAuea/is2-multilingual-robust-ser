# บันทึกงานวิจัย IS2 — 2026-12-19

> Session `408e0579` · ภาพรวมล่าสุดดูที่ [RESEARCH_STATE.md](../RESEARCH_STATE.md)

## สารบัญไฟล์ย่อยของวันนี้

| ลำดับ | ไฟล์ย่อย | สรุปเนื้อหาสั้น ๆ |
| :---: | :--- | :--- |
| 01 | [01_research-design-and-hook.md](./01_research-design-and-hook.md) | วางกรอบการทดลอง 3 เวอร์ชัน, Hybrid Workflow (Mac ↔ HF), และตั้งค่า Workspace Hook |
| 02 | [02_dataset-curation-5lang.md](./02_dataset-curation-5lang.md) | สำรวจ Dataset 5 ภาษา, Label Harmonization 4 คลาส, และสร้าง Manifest 6,153 คลิป (Speaker-Disjoint) |
| 03 | [03_preprocessing-augmentation-imbalance.md](./03_preprocessing-augmentation-imbalance.md) | สร้าง Audio Preprocessing, Acoustic/Telephony Augmentation, `eval_conditions.csv` (5,100 แถว) และแนวทางแก้ Class Imbalance |

## Next Steps สำหรับวันทำงานถัดไป
- [ ] รัน `/plan` เริ่ม **ข้อ 3: Modeling & Training Strategy** (Model 1 Dual-Head `Wav2Vec2-XLS-R-300M` + Class-Weighted Multi-Task Loss + Trainer)
- [ ] ต่อด้วย **ข้อ 4: Evaluation Metrics** (`UAR`, `Macro-F1`, `WA` แยกรายภาษา/สภาพเสียง + Latency/Params)
