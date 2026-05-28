# Trash Classification using Customized MobileNetV2 with Stratified K-Fold CV

ระบบจำแนกประเภทขยะโดยใช้โครงข่ายประสาทเทียมแบบคอนโวลูชัน **MobileNetV2 (Customized Classifier Head)** ร่วมกับกระบวนการตรวจสอบความถูกต้องด้วย **Stratified 10-Fold Cross Validation** เพื่อเพิ่มความน่าเชื่อถือและความแม่นยำในการวัดผลโมเดล

---

## 🌟 คุณสมบัติเด่นของโปรเจกต์ (Key Features)

* **Customized MobileNetV2 Architecture:** ปรับแต่งเลเยอร์ส่วนหัวการจำแนกประเภท (Classifier Head) เพื่อป้องกันการเรียนรู้จดจำ (Overfitting) และเพิ่มประสิทธิภาพในการดึงคุณลักษณะเด่น (Feature Extraction)
  * **Dropout (p=0.5)** ช่วยสุ่มตัดการทำงานบางโหนดเพื่อลดความจำเจในการเรียนรู้
  * **Fully Connected Layer (512 units)** และเปิดใช้งานฟังก์ชัน **ReLU Activation**
  * **Output Layer (6 classes)** ตามประเภทของขยะ
* **Stratified 10-Fold Cross Validation (K=10):** นำกระบวนการสลับแบ่งข้อมูลออกเป็น 10 ส่วนเท่าๆ กัน โดยรักษาสัดส่วนของขยะแต่ละคลาสในทุกๆ Fold ให้สม่ำเสมอ เพื่อลดอคติในการทดสอบ (Bias-free Evaluation)
* **Advanced Data Augmentation:** เสริมสร้างความแกร่งให้โมเดลสามารถทำงานได้จริงในสภาวะแสง แสงสะท้อน และองศาที่หลากหลายด้วยการสุ่มเอียง หมุนภาพ สลับทิศทางแนวนอน และปรับความเข้มของแสงสี (Color Jitter)
* **Visualization Tools:**
  * กราฟวิเคราะห์ความถูกต้องและอัตราความสูญเสีย (Accuracy & Loss curves) ในทุกๆ Fold
  * ตารางวิเคราะห์ความผิดพลาดระดับคลาสด้วย **Confusion Matrix**
  * รายงานผลสรุปประสิทธิภาพเชิงลึก (Classification Report) เช่น ค่า Precision, Recall และ F1-Score

---

## 📁 โครงสร้างโปรเจกต์ (Project Structure)

```text
MBV2/
├── MNV2.py                 # สคริปต์หลักสำหรับฝึกสอนและประเมินผลโมเดล (PyTorch)
├── dataset-resized.rar     # ชุดข้อมูลรูปภาพแบบบีบอัดไฟล์ (Compressed Dataset)
├── .gitignore              # ไฟล์กำหนดการข้ามไฟล์ส่วนเกินขึ้น GitHub
├── requirements.txt        # ไฟล์ระบุแพ็กเกจไลบรารีที่จำเป็นสำหรับการรันโปรเจกต์
└── README.md               # เอกสารแนะนำโปรเจกต์ (ไฟล์นี้)
```

---

## 📊 ข้อมูลชุดข้อมูล (Dataset Info)

ชุดข้อมูลขยะประกอบด้วยรูปภาพทั้งหมด 6 ประเภท (`6 classes`):
1. **cardboard** (กระดาษลูกฟูก/กล่องกระดาษ)
2. **glass** (ขวดแก้ว/เศษแก้ว)
3. **metal** (โลหะ/กระป๋อง)
4. **paper** (กระดาษทั่วไป)
5. **plastic** (ขวดพลาสติก/พลาสติก)
6. **trash** (ขยะทั่วไปที่ไม่สามารถรีไซเคิลได้ง่าย)

---

## ⚙️ ความต้องการของระบบและการติดตั้ง (Prerequisites & Installation)

### 1. ความต้องการของระบบ (System Requirements)
* **Python** เวอร์ชั่น 3.8 หรือสูงกว่า
* แนะนำให้มี **NVIDIA GPU** พร้อมติดตั้งไดรเวอร์ CUDA เพื่อเพิ่มความเร็วในการเทรนโมเดล (หากไม่มี ระบบจะรันบน CPU โดยอัตโนมัติ)

### 2. วิธีการติดตั้งการทำงาน (Setup Environment)

โคลน Repository นี้ลงในเครื่องของคุณ:
```bash
git clone <URL ของ repository นี้>
cd MBV2
```

แตกไฟล์ชุดข้อมูลขยะ `dataset-resized.rar` ไว้ในโปรเจกต์ เพื่อให้ได้โฟลเดอร์โครงสร้างดังนี้:
```text
dataset-resized/
├── cardboard/
├── glass/
├── metal/
├── paper/
├── plastic/
└── trash/
```

ติดตั้งแพ็กเกจและไลบรารีที่จำเป็นทั้งหมดผ่าน `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 🚀 วิธีการใช้งานสคริปต์ (How to Run)

1. เปิดไฟล์ `MNV2.py` และตรวจสอบ/แก้ไขบรรทัดที่กำหนดโฟลเดอร์ชุดข้อมูลในฟังก์ชัน `main()` ให้ตรงกับเครื่องของท่าน เช่น:
   ```python
   def main():
       DATA_DIR = r"./dataset-resized"  # ปรับให้เป็นที่ตั้งโฟลเดอร์ชุดข้อมูลของท่าน
   ```
2. รันสคริปต์เพื่อเริ่มกระบวนการเทรน 10-Fold Cross Validation:
   ```bash
   python MNV2.py
   ```

---

## 📈 ผลลัพธ์และการวิเคราะห์ (Results & Deliverables)

หลังจากการประมวลผลเสร็จสิ้น ระบบจะสร้างไฟล์ผลลัพธ์ต่อไปนี้ในเครื่องของคุณโดยอัตโนมัติ:
* **`dataset_samples.png`**: ภาพตัวอย่างจากชุดข้อมูลในระบบพร้อมชื่อประเภท
* **`training_history_fold*.png`**: กราฟแสดงแนวโน้ม Accuracy และ Loss ในแต่ละ Fold ของการเทรน
* **`confusion_matrix_final_fold.png`**: แผนภาพความสอดคล้องระหว่างค่าพยากรณ์และค่าจริงของรอบสุดท้าย
* **`kfold_summary.txt`**: รายงานสรุปผลสถิติความแม่นยำเฉลี่ยของทั้ง 10 Folds และตาราง Classification Report
