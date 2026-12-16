# IS2 — Multilingual Robust Speech Emotion Recognition (SER)

งานวิจัยอิสระระดับปริญญาโท (IS2): **การพัฒนาแบบจำลองการรู้จำอารมณ์จากเสียงพูดหลายภาษาที่มีความทนทานต่อความหลากหลายของสภาพเสียงและช่องสัญญาณ**

## Workflow Overview (Mac M4 ↔ Hugging Face)

โปรเจคนี้ออกแบบให้ทำงานแบบ **Hybrid**:
1. **Local (Mac M4):** พัฒนาโค้ด, เตรียม manifest, รัน smoke test ขนาดเล็กด้วย `configs/experiments/debug_local.yaml`, ดึงผลทดลองมาสร้างกราฟ/ตาราง และเขียนเล่ม IS2 ใน `thesis/`
2. **Remote GPU (Hugging Face):** ดึงชุดข้อมูลจาก private HF Hub Dataset repo, เทรนและประเมินโมเดลด้วย `configs/experiments/baseline.yaml` / `proposed.yaml`, บันทึก metrics real-time ขึ้น **Trackio (private HF Space)** และอัปโหลด best checkpoint ขึ้น private HF Hub Model repo

## Project Structure

```text
IS2/
├── configs/                # YAML configs (base, data, acoustic/channel augmentation, experiments)
├── data/                   # Audio corpora, noise/RIR, manifests, processed & corrupted eval sets (gitignored)
├── src/ser/                # Installable Python package
│   ├── data/               # Manifest loading, label harmonization, Dataset
│   ├── audio/              # Resampling (16kHz), features, noise/RIR/telephony augmentation
│   ├── models/             # Baselines vs Proposed robust SER architectures
│   ├── training/           # Training loop, class-balanced losses, checkpointing & Hub upload
│   ├── evaluation/         # Balanced metrics (UAR, Macro-F1, WA) per language & per condition
│   └── utils/              # Config loader, seed locking, Trackio experiment tracker
├── scripts/                # Reproducible CLI entrypoints (--config, --dry-run)
├── experiments/            # Local experiment summaries & notes (checkpoints gitignored)
├── notebooks/              # EDA, plotting, error analysis (not core training logic)
├── tests/                  # Automated pytest suite
└── thesis/                 # Master's IS2 documents strictly separated from code
    ├── proposal/
    ├── chapters/
    ├── figures/
    ├── tables/
    ├── slides/
    └── literature/
```

## Quickstart

```bash
# 1. Create virtual environment and install lightweight dev tools (local Mac)
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Copy environment template for Hugging Face & Trackio (never commit .env)
cp .env.example .env

# 3. Verify configs and tests
make test
make lint

# 4. Dry-run a training entrypoint locally
python scripts/train.py --config configs/experiments/debug_local.yaml --dry-run
```

สำหรับเครื่องเทรนบน Hugging Face GPU:

```bash
pip install -e ".[ml,hf]"
python scripts/train.py --config configs/experiments/baseline.yaml
```
