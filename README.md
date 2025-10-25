# Electrical Equipment Classification Model

โปรเจกต์สำหรับการตรวจจับและจำแนกประเภทอุปกรณ์ไฟฟ้าโดยใช้ YOLO (You Only Look Once)

## คุณสมบัติ

- 🎯 ตรวจจับและจำแนกอุปกรณ์ไฟฟ้าบนเสาไฟฟ้า
- 📊 Dashboard แบบ interactive สำหรับการวิเคราะห์
- 🔄 ระบบบันทึกประวัติการตรวจจับ
- 📸 รองรับการอัพโหลดรูปภาพและตรวจจับแบบ real-time

## โครงสร้างโปรเจกต์

```
electrical_pole_cassify/
├── data/                          # ข้อมูลสำหรับการฝึกโมเดล
│   ├── train/                     # ข้อมูลสำหรับการฝึก
│   ├── val/                       # ข้อมูลสำหรับการตรวจสอบ
│   ├── test/                      # ข้อมูลสำหรับการทดสอบ
│   └── data.yaml                  # ไฟล์กำหนดค่าข้อมูล
├── scripts/                       # สคริปต์ต่างๆ
│   ├── train.py                   # สคริปต์สำหรับการฝึกโมเดล
│   ├── detect.py                  # สคริปต์สำหรับการตรวจจับ
│   ├── dashboard_ultimate.py      # Dashboard หลัก
│   ├── dashboard_v2.py            # Dashboard เวอร์ชั่น 2
│   ├── split_dataset.py           # สคริปต์แบ่งข้อมูล
│   └── runs/                      # ผลลัพธ์จากการฝึกและตรวจจับ
└── requirements.txt               # Python dependencies

```

## การติดตั้ง

### ข้อกำหนด
- Python 3.8 ขึ้นไป
- pip

### ขั้นตอนการติดตั้ง

1. Clone repository
```bash
git clone https://github.com/abdar/model_classify_electrical_equipment.git
cd model_classify_electrical_equipment
```

2. สร้าง virtual environment (แนะนำ)
```bash
python -m venv .venv
```

3. เปิดใช้งาน virtual environment
- Windows:
```bash
.venv\Scripts\activate
```
- Linux/Mac:
```bash
source .venv/bin/activate
```

4. ติดตั้ง dependencies
```bash
pip install -r requirements.txt
```

## การใช้งาน

### การฝึกโมเดล

```bash
python scripts/train.py
```

### การตรวจจับด้วยโมเดล

```bash
python scripts/detect.py
```

### เปิด Dashboard

```bash
python scripts/dashboard_ultimate.py
```

จากนั้นเปิดเว็บเบราว์เซอร์ที่ `http://127.0.0.1:8050`

## โมเดล YOLO

โปรเจกต์นี้ใช้โมเดล YOLO11 ในเวอร์ชันต่างๆ:
- `yolo11n.pt` - Nano (เร็วที่สุด, ขนาดเล็กที่สุด)
- `yolo11s.pt` - Small (สมดุลระหว่างความเร็วและความแม่นยำ)
- `yolo11n-cls.pt` - Nano Classification

## การแบ่งข้อมูล

ใช้สคริปต์ `split_dataset.py` เพื่อแบ่งข้อมูลเป็น train/val/test:

```bash
python scripts/split_dataset.py
```

## การพัฒนา

### การติดตั้งแบบ Development

```bash
pip install -r requirements.txt
```

### โครงสร้างข้อมูล

ข้อมูลต้องอยู่ในรูปแบบ YOLO format:
- รูปภาพใน `images/`
- Label files ใน `labels/` (รูปแบบ YOLO txt)

## ผู้พัฒนา

- [abdar](https://github.com/abdar)

## License

โปรเจกต์นี้เปิดให้ใช้งานสำหรับการศึกษาและพัฒนา

## การสนับสนุน

หากพบปัญหาหรือมีข้อเสนอแนะ กรุณาเปิด issue ใน GitHub repository
