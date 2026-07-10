# Project_ImpactSmartphoneUsageonSleepQuality
# 🌙 Sleep & Screen Time Impact Predictor
**การวิเคราะห์และพยากรณ์ผลกระทบของการใช้มือถือต่อคุณภาพการนอน ด้วย Machine Learning Ensemble**

## 🌐 Live Demo

👉 **ทดลองใช้งานได้ที่:**  
https://projectimpactsmartphoneusageonsleepquality-vxig4sfjs4mbsnvgbww.streamlit.app

หรือคลิกที่ลิงก์ด้านล่าง

[🚀 Open Streamlit App](https://projectimpactsmartphoneusageonsleepquality-vxig4sfjs4mbsnvgbww.streamlit.app)

## Installation

```bash
cd 05deploy
pip install -r requirements.txt
streamlit run streamlit_appsleep.py
```
---

## 1. ภาพรวมโปรเจกต์ (Project Overview)

โปรเจกต์นี้วิเคราะห์ความสัมพันธ์ระหว่างพฤติกรรมการใช้หน้าจอ (screen time) กับคุณภาพการนอน แล้วสร้างโมเดล Machine Learning เพื่อพยากรณ์ว่า **"การใช้มือถือส่งผลต่อการนอนของผู้ใช้หรือไม่"** โดยแบ่งผลลัพธ์เป็น 3 คลาส: `No` (ไม่มีผล) / `Not Sure` (ไม่แน่ใจ) / `Yes` (มีผล)

โปรเจกต์ครอบคลุมตั้งแต่ **Data Collection → Data Cleaning → EDA → Feature Engineering → Model Training (10+ algorithms) → Ensemble/Stacking → Deployment (Streamlit Web App)**

**ผลลัพธ์สุดท้าย:** โมเดล Meta-Stacking Ensemble ทำ Accuracy ได้ **74.26%** (F1-score คลาส Not Sure = 0.51 ซึ่งเป็นคลาสที่ยากที่สุดเพราะข้อมูลน้อยที่สุด)

---

## 2. ชุดข้อมูล (Dataset)

| แหล่งข้อมูล | จำนวนแถว | จำนวนคอลัมน์ | ลักษณะ |
|---|---|---|---|
| Dataset หลัก (Kaggle) | 1,100 | 10 | Clean, ภาษาอังกฤษ |
| แบบสำรวจที่เก็บเอง (Google Form) | 86 | 11 | ดิบ, ภาษาไทย, มีค่าที่พิมพ์ผิด/รูปแบบไม่ตรง |

**Features:** Age, Sleep Hours, Daily Screen Time, Stress Level, Use Before Sleep, Anxiety/Low Mood, Wellness Apps, Feel Rested, Sleep Quality
**Target:** Screen Time Affects Sleep? (No / Not Sure / Yes)

หลังรวม 2 dataset และลบข้อมูลซ้ำ (5 แถว) เหลือ **1,181 แถว**

---

## 3. Data Cleaning & Preprocessing

จุดที่ท้าทายที่สุดของโปรเจกต์คือข้อมูลจากแบบสำรวจที่เก็บเอง ซึ่งมีปัญหาแบบ real-world data ทั่วไป:

- **ค่าปนภาษา/พิมพ์ผิด** เช่น `'21ล้านปีแสง'` ในคอลัมน์ Age, `'10+'` ในคอลัมน์ Screen Time
- **ค่าที่เป็นช่วง** เช่น `'3-4'` ชั่วโมงการนอน → ใช้ Regex ดึงตัวเลขและเฉลี่ยค่าช่วงให้อัตโนมัติ
- **หมวดหมู่ภาษาไทย** (เช่น `'สดชื่น'`, `'ไม่หงุดหงิด/ไม่วิตกกังวล'`) → map เป็นภาษาอังกฤษให้ตรงกับ schema หลักก่อน merge

**Encoding strategy** (เลือกวิธีต่างกันตามธรรมชาติของแต่ละตัวแปร):
- Binary mapping (Yes/No → 1/0) สำหรับตัวแปร 2 ค่า
- `OrdinalEncoder` แบบกำหนดลำดับเอง สำหรับ Feel Rested (No < Sometimes < Yes) และ Sleep Quality (Bad < Good)
- `OneHotEncoder` สำหรับ target-related dummy columns

ทั้งหมดถูกห่อเป็น **sklearn Pipeline** (`ColumnTransformer` + custom Winsorize transformer) แล้วเซฟเป็น `sleep_data_pipeline.joblib` เพื่อใช้ตอน deploy — รับประกันว่า inference ตอน production จะ transform ข้อมูลเหมือนตอนเทรนทุกขั้นตอน

---

## 4. Exploratory Data Analysis (EDA) — จุดเด่นของโปรเจกต์

### 4.1 Pairplot: ภาพรวมการกระจายและความสัมพันธ์ของตัวแปรเชิงตัวเลข

ใช้ `sns.pairplot()` กับตัวแปรตัวเลขทั้งหมด (Age, Sleep Hours, Daily Screen Time, Stress Level) พบว่า:
- การกระจายตัว (diagonal) ของแต่ละตัวแปรค่อนข้าง**สม่ำเสมอ (uniform-like)** ไม่ได้เอียงไปทางใดทางหนึ่งมาก เพราะเป็นข้อมูลจากแบบสำรวจที่สุ่มช่วงอายุ/พฤติกรรมมาค่อนข้างกระจาย
- คู่ตัวแปร (scatter plots) ไม่แสดง pattern เชิงเส้นชัดเจนระหว่างกัน — จุดกระจายเป็นกลุ่มสี่เหลี่ยม/ตาราง เพราะค่าทั้งหมดเป็นจำนวนเต็ม (discrete integer scale)
- **ข้อสรุปสำคัญ:** ไม่มีตัวแปรคู่ไหนที่ "ทำนายกันเองได้ตรงๆ" (no strong pairwise linear relationship) → เป็นสัญญาณตั้งแต่ต้นว่าโมเดล linear แบบง่ายจะไม่พอ ต้องพึ่ง non-linear model หรือ ensemble

### 4.2 Boxplot เปรียบเทียบ: ก่อน vs หลัง Winsorization (การจัดการ Outlier)

**ก่อนจัดการ (raw boxplot ของตัวแปรตัวเลขทั้งหมด):**
พบ outlier ชัดเจนที่สุดในคอลัมน์ **Age** และ **Daily Screen Time** — มีจุดข้อมูลหลุดออกไปไกลจากกล่อง IQR (whisker) โดยเฉพาะฝั่งค่าสูง ซึ่งมาจากข้อมูลดิบที่เพิ่ง clean regex (เช่น '10+' ที่ดึงมาเป็น 10 แต่จริงๆ อาจหมายถึงมากกว่านั้น)

**หลังทำ Winsorization (limits 10%/10%)** — เปรียบเทียบ 2 กราฟ Age vs Daily Screen Time:
- กล่อง (IQR box) ดูกระชับขึ้น ค่าสุดโต่งทั้งสองด้าน (บน 10% / ล่าง 10%) ถูก "หนีบ" ให้เท่ากับค่าเปอร์เซ็นไทล์ที่ 10 และ 90 แทนการลบทิ้ง
- **เหตุผลที่เลือก Winsorize แทนการลบ outlier ทิ้ง:** ข้อมูลมีจำนวนจำกัด (1,181 แถว) การลบแถวจะเสียข้อมูลโดยเปล่าประโยชน์ ในขณะที่ Winsorize ยังคง sample size ไว้ครบ แค่ลดอิทธิพลของค่าสุดโต่งต่อโมเดล (โดยเฉพาะโมเดลที่ sensitive กับ scale เช่น SVM, Neural Network)

### 4.3 Correlation Heatmap

Heatmap ของ correlation matrix (ตัวแปรทั้งหมดหลัง encode) แสดงให้เห็นว่า:
- ค่า correlation ระหว่างตัวแปร feature ส่วนใหญ่ **อยู่ในระดับต่ำ-ปานกลาง** ไม่มีคู่ไหนสูงจนน่ากังวลเรื่อง multicollinearity
- ตัวแปรพฤติกรรม/จิตใจ (Stress, Anxiety, Use Before Sleep) มีความสัมพันธ์กับ target ชัดเจนกว่าตัวแปร demographic อย่าง Age
- **นัยสำคัญเชิงโมเดล:** เพราะไม่มี feature ตัวเดียวที่ "แรง" พอจะแยกคลาสได้ด้วยตัวเอง โปรเจกต์นี้จึงต้องอาศัยการรวมพลังของหลายโมเดล (stacking) แทนที่จะเลือกโมเดลเดียวที่ดีที่สุด — อธิบายได้ว่าทำไม accuracy เพดานอยู่แถว 70-74% ไม่ใช่ 90%+

### 4.4 เปรียบเทียบ Sleep Quality กับปัจจัยเสี่ยง (2 กราฟคู่กัน)

| กราฟซ้าย: Countplot | กราฟขวา: Boxplot |
|---|---|
| Sleep Quality (Bad/Good) แยกตาม Use Before Sleep (Yes/No) | Stress Level แยกตาม Sleep Quality (Bad/Good) |
| กลุ่มที่ **ใช้มือถือก่อนนอน** มีสัดส่วนคนที่ Sleep Quality = Bad สูงกว่ากลุ่มที่ไม่ใช้ อย่างสังเกตได้ | กลุ่ม Sleep Quality = Bad มี median Stress Level **สูงกว่า** กลุ่ม Good ชัดเจน กล่องกระจายตัวก็กว้างกว่า |

**ข้อสรุปเชิงธุรกิจ (business insight):** ทั้งพฤติกรรม (การใช้มือถือก่อนนอน) และสภาพจิตใจ (ความเครียด) มีความเชื่อมโยงกับคุณภาพการนอนไปในทิศทางเดียวกัน — สนับสนุนสมมติฐานตั้งต้นของโปรเจกต์ว่าการใช้มือถือส่งผลต่อการนอนจริง แต่ไม่ใช่ปัจจัยเดียว

### 4.5 Class Imbalance ของ Target

```
No        615 แถว (52%)
Yes       376 แถว (32%)
Not Sure  190 แถว (16%)   ← คลาสส่วนน้อย
```
เห็นชัดว่าข้อมูลไม่สมดุล โดยเฉพาะคลาส `Not Sure` ที่มีน้อยที่สุด — นี่คือเหตุผลที่ต้องใช้ **SMOTE** (oversampling) ก่อนเทรนโมเดล เพื่อไม่ให้โมเดลมี bias ไปทาง class majority (No)

---

## 5. Feature Engineering & Scaling

- แยก **Numeric ต่อเนื่อง** (Age, Sleep Hours, Daily Screen Time, Stress Level) → `StandardScaler`
- คง **Encoded/Ordinal** (Use Before Sleep_enc, Anxiety_enc ฯลฯ) ไว้ตามเดิม ไม่ scale ซ้ำ เพราะเป็นตัวแปรที่มีความหมายเชิงลำดับอยู่แล้ว
- ทั้งหมดห่อรวมเป็น pipeline เดียวเพื่อใช้ซ้ำได้ตอน deploy

---

## 6. Model Development Journey (เปรียบเทียบทุกโมเดลที่ทดลอง)

| ลำดับ | โมเดล | เทคนิคเสริม | Accuracy |
|---|---|---|---|
| 1 | Random Forest (baseline) | - | 70.89% |
| 2 | SVM (baseline) | - | 71.73% |
| 3 | MLP Neural Network (baseline) | - | 72.57% |
| 4 | SVM + SMOTE | Balanced data | 73.84% |
| 5 | MLP + SMOTE | Balanced data | 70.04% |
| 6 | SVM (GridSearchCV tuned) + SMOTE | Hyperparameter tuning | 72.57% |
| 7 | Stacking (RF+SVM+MLP → MLP meta) | Basic stacking | 70.89% |
| 8 | Stacking (tuned meta-learner) | GridSearchCV บน meta | 73.42% |
| 9 | Random Forest (final, resampled) | - | 70.04% |
| 10 | RRC – Recursive Residual Corrector (PyTorch) | Custom NN | 73.42% |
| 11 | RRC (Optimized) | Early stopping + LR scheduler | 73.84% |
| 12 | Enhanced RRC Ensemble (5 models) | Dropout + multi-iteration | 72.15% |
| 13 | XGBoost (tuned) | GridSearchCV | 71.31% |
| 14 | LightGBM (baseline) | - | 73.84% |
| 15 | LightGBM (tuned) | GridSearchCV | 73.00% |
| 16 | Soft Voting Ensemble (RRC+LGBM+SVM) | - | 73.42% |
| 🏆 17 | **Meta-Stacking (LightGBM+SVM+RRC → Logistic Regression)** | **Out-of-fold probabilities as meta-features** | **74.26%** |

**สถาปัตยกรรมโมเดลชนะเลิศ (Meta-Stacking):**
```
Input Features
   ├─→ LightGBM   → probability[3 classes]
   ├─→ SVM        → probability[3 classes]     → concat (9 features) → Logistic Regression → Final Prediction
   └─→ RRC (PyTorch NN) → probability[3 classes]
```
แนวคิดคือ ไม่เลือกโมเดลเดียว แต่ให้แต่ละโมเดล "โหวต" ด้วยค่าความน่าจะเป็น แล้วให้ Logistic Regression เรียนรู้ว่าจะถ่วงน้ำหนักความเห็นของแต่ละโมเดลอย่างไรจึงแม่นที่สุด — เป็นเทคนิคที่ดันความแม่นยำผ่านเกณฑ์เป้าหมาย 74% ได้สำเร็จ

---

## 7. การประเมินโมเดลสุดท้าย (Final Model Evaluation)

**Classification Report (Meta-Stacking, Test set n=237):**

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| No | 0.80 | 0.84 | 0.82 | 128 |
| Not Sure | 0.52 | 0.50 | 0.51 | 34 |
| Yes | 0.74 | 0.69 | 0.72 | 75 |
| **Accuracy** | | | **0.74** | 237 |

**Confusion Matrix:** ส่วนใหญ่โมเดลแยกคลาส `No` และ `Yes` ได้ค่อนข้างดี ความสับสนหลักเกิดขึ้นระหว่าง `Not Sure` กับอีกสองคลาส (สมเหตุสมผล เพราะเป็นคลาสที่มีข้อมูลน้อยที่สุดและโดยธรรมชาติ "ไม่แน่ใจ" ก็เป็นค่ากลางๆ ที่ทับซ้อนกับทั้ง Yes และ No ในเชิงความรู้สึกของผู้ตอบแบบสอบถามอยู่แล้ว)

**Learning Curve:** เส้น Training Score คงที่ที่ 1.0 ตลอด (เพราะ meta-learner เรียนจาก probability ที่แม่นอยู่แล้วจาก base model) ส่วนเส้น Cross-validation Score ไต่ขึ้นและมาคงตัวใกล้ 0.74 เมื่อข้อมูลมากขึ้น — ช่องว่างระหว่างสองเส้นบ่งชี้ว่าโมเดลยังมีพื้นที่ให้ปรับปรุงได้อีกถ้าเก็บข้อมูลเพิ่ม โดยเฉพาะกลุ่ม Not Sure

**RRC Training Curve:** Train loss ลดลงต่อเนื่องจาก 0.92 → 0.41 ตลอด 185 epoch ส่วน Validation loss ลดลงเร็วช่วงแรกแล้วเริ่ม plateau ที่ราว 0.58 — เป็นสัญญาณ overfitting เล็กน้อยที่ถูกควบคุมได้ด้วย Early Stopping (หยุดที่ epoch 185) และ ReduceLROnPlateau scheduler

**Model Performance Evolution Chart:** กราฟแท่งเปรียบเทียบโมเดลทั้งหมดเทียบกับเส้น threshold เป้าหมาย 74% แสดงให้เห็นพัฒนาการที่ชัดเจนจาก baseline (~71%) ไปจนถึง Meta-Stacking ที่เป็นโมเดลเดียวที่ทะลุเส้นเป้าหมายได้

---

## 8. Deployment: Streamlit Web Application

ไฟล์ `streamlit_appsleep.py` เป็น web app ที่ deploy โมเดลจริงให้ผู้ใช้กรอกข้อมูลและรับผลพยากรณ์แบบ real-time:

- โหลด pipeline + 3 base models (LightGBM, SVM, RRC) + meta-learner + label encoder ผ่าน `joblib`/`torch`
- Custom `RRCModel` class (PyTorch) ถูกนิยามซ้ำใน app เพื่อโหลด state_dict ได้ตรงกับตอนเทรน
- UI ภาษาไทย ออกแบบด้วย custom CSS (gradient hero title, color-coded result card: เขียว=ไม่มีผล/เหลือง=ไม่แน่ใจ/แดง=มีผล)
- แสดง confidence score ของแต่ละคลาสเป็น progress bar พร้อมคำแนะนำ (tips) ที่ปรับตามผลลัพธ์

---

## 9. Key Takeaways 

1. **จัดการข้อมูลผิดปกติ** — เขียน regex cleaning function รองรับค่าปนภาษา ค่าช่วง (range) และค่าพิมพ์ผิด
2. **EDA ก่อนสร้างโมเดล** — ใช้ pairplot + correlation heatmap เพื่อตั้งสมมติฐานล่วงหน้าว่าต้องใช้ ensemble ไม่ใช่โมเดลเดียว ก่อนจะไปเทรนจริงและพิสูจน์สมมติฐานถูก
3. **แก้ปัญหา Class Imbalance อย่างเป็นระบบ** — SMOTE เฉพาะบน training set (ไม่ leak เข้า test set)
4. **ทดลองอย่างเป็นระบบด้วย MLflow** — track ทุก experiment (10+ โมเดล) เพื่อเปรียบเทียบและเลือกโมเดลที่ดีที่สุดอย่างมีหลักฐาน
5. **Stacking/Meta-learning** — เข้าใจและ implement ตั้งแต่ manual meta-feature stacking ไปจนถึง `StackingClassifier` ของ sklearn
6. **Custom Deep Learning Architecture** — ออกแบบ Recursive Residual Corrector (RRC) ด้วย PyTorch จากศูนย์
7. **Deploy โมเดลจริง** — ทำให้โมเดลใช้งานได้จริงผ่าน Streamlit ไม่ใช่แค่จบใน notebook

---

## 10. Tech Stack

`Python` · `Pandas / NumPy` · `Scikit-learn` · `LightGBM` · `XGBoost` · `PyTorch` · `imbalanced-learn (SMOTE)` · `MLflow` · `Streamlit` · `joblib`
