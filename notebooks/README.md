# Notebooks Directory

ใช้โฟลเดอร์นี้สำหรับงานสำรวจและวิเคราะห์เท่านั้น:
- สำรวจการกระจายของภาษา อารมณ์ ผู้พูด และความยาวเสียง (EDA)
- ตรวจสอบสเปกโตรแกรมและฟังตัวอย่างเสียงหลังผ่าน noise/RIR/telephony augmentation
- พล็อตกราฟความทนทานต่อ SNR/ช่องสัญญาณ และ confusion matrix เพื่อส่งออกไปยัง `thesis/figures/`

## Rules
- **ไม่วางโค้ด training loop หลักไว้ใน notebook** — โค้ดที่ใช้ซ้ำต้องอยู่ใน `src/ser/` และเรียกผ่าน `scripts/`
- ตั้งชื่อไฟล์เรียงลำดับชัดเจน เช่น `01_eda_corpora.ipynb`, `02_inspect_corruptions.ipynb`, `03_plot_chapter4_results.ipynb`
