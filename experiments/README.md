# Experiments Directory

โฟลเดอร์นี้เก็บผลสรุปและบันทึกการทดลองในเครื่อง โดยไฟล์ checkpoints (`*.pt`, `*.ckpt`, `*.safetensors`) และฐานข้อมูลชั่วคราวถูกกันไว้ใน `.gitignore`

## Subdirectories
- `baselines/` — ผลรันของแบบจำลองเส้นฐาน (baseline)
- `proposed/` — ผลรันของแบบจำลองที่พัฒนาใหม่
- `ablations/` — การทดลองตัดส่วนประกอบ (เช่น ไม่ใส่ noise augmentation, ไม่ใส่ telephony augmentation, เปรียบเทียบ architecture module)

## Run & Revision Naming Convention
ตั้งชื่อ run และ Hugging Face Model Hub revision tag ให้สื่อความหมายตรงกัน:

```text
<family>-<backbone>-<aug>-<seed>-<date>
# ตัวอย่าง:
baseline-xlsr300m-clean-s42-20261220
proposed-xlsr300m-noise_tel-s42-20261224
ablation-xlsr300m-no_tel-s42-20261226
```

## Retrieving Metrics from Trackio (for Chapter 4)

```bash
trackio list projects --json
trackio list runs --project is2-multilingual-ser --json
trackio get metric --project is2-multilingual-ser --run <run_name> --metric eval/uar --json
```
