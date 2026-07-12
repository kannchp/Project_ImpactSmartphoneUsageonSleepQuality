# Project_ImpactSmartphoneUsageonSleepQuality
# 🌙 Sleep & Screen Time Impact Predictor
**การวิเคราะห์และพยากรณ์ผลกระทบของการใช้มือถือต่อคุณภาพการนอน ด้วย Machine Learning Ensemble**

## 🌐 Live Demo

👉 **ทดลองใช้งานได้ที่:**
https://projectimpactsmartphoneusageonsleepquality-vxig4sfjs4mbsnvgbww.streamlit.app

[🚀 Open Streamlit App](https://projectimpactsmartphoneusageonsleepquality-vxig4sfjs4mbsnvgbww.streamlit.app)

## Installation

```bash
cd 05deploy
pip install -r requirements.txt
streamlit run streamlit_appsleep.py
```

---

## ภาพรวม

- **โจทย์:** พยากรณ์ว่าการใช้มือถือส่งผลต่อการนอนของผู้ใช้หรือไม่ (3 คลาส: No / Not Sure / Yes) จากข้อมูลพฤติกรรมและสุขภาพจิต 1,181 คน
- **สิ่งที่ทำ:** เก็บ+รวมข้อมูล 2 แหล่ง → ทำความสะอาดข้อมูลดิบภาษาไทย → EDA เชิงลึก → ทดลอง 17 โมเดล/เทคนิค → deploy เป็น web app
- **ผลลัพธ์:** โมเดล **Meta-Stacking Ensemble (LightGBM + SVM + PyTorch NN → Logistic Regression)** ได้ **Accuracy 74.26%** ผ่านเกณฑ์เป้าหมายที่ตั้งไว้ และมี Web App ให้ทดลองใช้งานจริง (ลิงก์ด้านบน)
- **ทักษะที่ใช้:** Data Cleaning, EDA, Feature Engineering, Class Imbalance (SMOTE), Ensemble/Stacking, Custom Deep Learning (PyTorch), Experiment Tracking (MLflow), Deployment (Streamlit)

## สารบัญ
1. [Dataset](#1-ชุดข้อมูล-dataset)
2. [Data Cleaning & Preprocessing](#2-data-cleaning--preprocessing)
3. [EDA](#3-exploratory-data-analysis-eda--จุดเด่นของโปรเจกต์)
4. [Feature Engineering](#4-feature-engineering--scaling)
5. [Model Comparison](#5-model-development-journey-เปรียบเทียบทุกโมเดลที่ทดลอง)
6. [Final Model Evaluation](#6-การประเมินโมเดลสุดท้าย-final-model-evaluation)
7. [Deployment](#7-deployment-streamlit-web-application)
8. [Key Learnings](#8-key-learnings)
9. [Tech Stack](#9-tech-stack)

---

## 1. ชุดข้อมูล (Dataset)

| แหล่งข้อมูล | จำนวนแถว | ลักษณะ |
|---|---|---|
| Dataset หลัก (Kaggle) | 1,100 | Clean, ภาษาอังกฤษ |
| แบบสำรวจที่เก็บเอง (Google Form) | 86 | ดิบ, ภาษาไทย, มีค่าที่พิมพ์ผิด/รูปแบบไม่ตรง |

**Features:** Age, Sleep Hours, Daily Screen Time, Stress Level, Use Before Sleep, Anxiety/Low Mood, Wellness Apps, Feel Rested, Sleep Quality
**Target:** Screen Time Affects Sleep? (No / Not Sure / Yes)

หลังรวม 2 dataset และลบข้อมูลซ้ำ (5 แถว) เหลือ **1,181 แถว**

---

## 2. Data Cleaning & Preprocessing

ข้อมูลจากแบบสำรวจที่เก็บเองมีปัญหาแบบ real-world data ทั่วไป และแก้ไขด้วยวิธีต่อไปนี้:

| ปัญหาที่พบ | ตัวอย่าง | วิธีแก้ |
|---|---|---|
| ค่าปนภาษา/พิมพ์ผิด | `'21ล้านปีแสง'` (Age) | Regex ดึงเฉพาะตัวเลข |
| ค่าเป็นช่วง | `'3-4'` ชั่วโมง | เฉลี่ยค่าปลายช่วงอัตโนมัติ |
| หมวดหมู่ภาษาไทย | `'สดชื่น'`, `'ไม่หงุดหงิด'` | Map เป็นภาษาอังกฤษให้ตรง schema หลัก |

**Encoding:** Binary mapping (Yes/No), `OrdinalEncoder` (ตัวแปรมีลำดับ เช่น Feel Rested), `OneHotEncoder` (target-related columns) — ทั้งหมดรวมเป็น **sklearn Pipeline** เดียว เซฟเป็น `sleep_data_pipeline.joblib` เพื่อให้ transform เหมือนกันทั้งตอนเทรนและตอน deploy

---

## 3. Exploratory Data Analysis (EDA) — จุดเด่นของโปรเจกต์

### 3.1 Pairplot: การกระจายและความสัมพันธ์ของตัวแปรเชิงตัวเลข
- การกระจายตัวของแต่ละตัวแปร (Age, Sleep Hours, Daily Screen Time, Stress Level) ค่อนข้าง**สม่ำเสมอ** ไม่เอียงไปทางใดทางหนึ่งมาก
- คู่ตัวแปรไม่แสดง pattern เชิงเส้นชัดเจน (จุดกระจายเป็นตารางเพราะเป็นค่าจำนวนเต็ม)
- **สรุป:** ไม่มีตัวแปรคู่ไหน "ทำนายกันเองได้ตรงๆ" → สัญญาณตั้งแต่ต้นว่าต้องใช้โมเดล non-linear/ensemble แทน linear model แบบง่าย

### 3.2 Boxplot เปรียบเทียบ: ก่อน vs หลัง Winsorization (จัดการ Outlier)
- **ก่อนจัดการ:** พบ outlier ชัดเจนใน **Age** และ **Daily Screen Time** — จุดข้อมูลหลุดไกลจากกล่อง IQR โดยเฉพาะฝั่งค่าสูง
- **หลัง Winsorize (10%/10%):** กล่อง IQR กระชับขึ้น ค่าสุดโต่งถูก "หนีบ" แทนการลบทิ้ง
- **เหตุผล:** ข้อมูลมีจำกัด (1,181 แถว) การลบ row จะเสียข้อมูลเปล่าประโยชน์ Winsorize จึงคง sample size ไว้ครบ แต่ลดอิทธิพลของ outlier ต่อโมเดลที่ sensitive กับ scale (SVM, Neural Net)

### 3.3 Correlation Heatmap
- correlation ระหว่าง feature ส่วนใหญ่อยู่ระดับ**ต่ำ-ปานกลาง** ไม่มีคู่ไหนสูงจนน่ากังวลเรื่อง multicollinearity(ภาวะความสัมพันธ์เชิงเส้นหลายตัวแปร)
- ตัวแปรพฤติกรรม/จิตใจ (Stress, Anxiety, Use Before Sleep) สัมพันธ์กับ target ชัดกว่าตัวแปร demographic อย่าง Age
- **นัยสำคัญ:** ไม่มี feature ตัวเดียวที่แรงพอแยกคลาสได้เอง → ต้องอาศัยการรวมพลังหลายโมเดล (stacking) ซึ่งอธิบายได้ว่าทำไม accuracy เพดานอยู่แถว 70-74% ไม่ใช่ 90%+

### 3.4 เปรียบเทียบ Sleep Quality กับปัจจัยเสี่ยง (Countplot vs Boxplot)

| กราฟซ้าย: Countplot | กราฟขวา: Boxplot |
|---|---|
| Sleep Quality แยกตาม Use Before Sleep | Stress Level แยกตาม Sleep Quality |
| กลุ่ม **ใช้มือถือก่อนนอน** มีสัดส่วน Sleep Quality = Bad สูงกว่ากลุ่มที่ไม่ใช้ | กลุ่ม Sleep Quality = Bad มี median Stress Level **สูงกว่า** กลุ่ม Good ชัดเจน |

**Insight:** ทั้งพฤติกรรม (ใช้มือถือก่อนนอน) และสภาพจิตใจ (ความเครียด) เชื่อมโยงกับคุณภาพการนอนไปทิศทางเดียวกัน — สนับสนุนสมมติฐานว่าการใช้มือถือส่งผลต่อการนอนจริง แต่ไม่ใช่ปัจจัยเดียว

### 3.5 Class Imbalance ของ Target
```
No        615 แถว (52%)
Yes       376 แถว (32%)
Not Sure  190 แถว (16%)  ← คลาสส่วนน้อย
```
ข้อมูลไม่สมดุลชัดเจน โดยเฉพาะ `Not Sure` → ใช้ **SMOTE** oversampling ก่อนเทรนโมเดล เพื่อลด bias ไปทาง คลาสส่วนใหญ่

---

## 4. Feature Engineering & Scaling

- **Numeric ต่อเนื่อง** (Age, Sleep Hours, Daily Screen Time, Stress Level) → `StandardScaler`
- **Encoded/Ordinal** คงค่าเดิม ไม่ scale ซ้ำ
- รวมเป็น pipeline เดียว ใช้ซ้ำได้ตอน deploy

---

## 5. Model Development Journey (เปรียบเทียบทุกโมเดลที่ทดลอง)

<details>
<summary><strong>คลิกดูตารางเปรียบเทียบทั้ง 17 โมเดล/เทคนิคที่ทดลอง</strong></summary>

| # | โมเดล | เทคนิคเสริม | Accuracy |
|---|---|---|---|
| 1 | Random Forest (baseline) | - | 70.89% |
| 2 | SVM (baseline) | - | 71.73% |
| 3 | MLP Neural Network (baseline) | - | 72.57% |
| 4 | SVM + SMOTE | Balanced data | 73.84% |
| 5 | MLP + SMOTE | Balanced data | 70.04% |
| 6 | SVM (GridSearchCV) + SMOTE | Hyperparameter tuning | 72.57% |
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
| 🏆 17 | **Meta-Stacking (LightGBM+SVM+RRC → Logistic Regression)** | **Out-of-fold probabilities เป็น meta-features** | **74.26%** |

</details>

**สถาปัตยกรรมโมเดลชนะเลิศ (Meta-Stacking):**
```
Input Features
   ├─→ LightGBM         → probability[3 classes]
   ├─→ SVM              → probability[3 classes]   → concat (9 features) → Logistic Regression → Final Prediction
   └─→ RRC (PyTorch NN) → probability[3 classes]
```
แนวคิด: ให้แต่ละโมเดล "โหวต" ด้วยค่าความน่าจะเป็น แล้วให้ Logistic Regression เรียนรู้ถ่วงน้ำหนักความเห็นของแต่ละโมเดล — ดันความแม่นยำผ่านเป้าหมาย 74% ได้สำเร็จ

---

## 6. การประเมินโมเดลสุดท้าย (Final Model Evaluation)

**Classification Report (Test set n=237):**

| Class | Precision | Recall | F1-score |
|---|---|---|---|
| No | 0.80 | 0.84 | 0.82 |
| Not Sure | 0.52 | 0.50 | 0.51 |
| Yes | 0.74 | 0.69 | 0.72 |
| **Accuracy** | | | **0.74** |

- **Confusion Matrix:** แยกคลาส `No`/`Yes` ได้ดี ความสับสนหลักอยู่ที่ `Not Sure` (สมเหตุสมผล เพราะข้อมูลน้อยสุดและเป็นค่ากลางที่ทับซ้อนกับอีกสองคลาสตามธรรมชาติ)
- **Learning Curve:** Training score คงที่ 1.0 (เพราะเรียนจาก probability ที่แม่นอยู่แล้ว) ส่วน CV score ไต่ขึ้นจนคงตัวใกล้ 0.74 — ช่องว่างระหว่างสองเส้นบอกว่ายังปรับปรุงได้อีกถ้าเก็บข้อมูลเพิ่ม โดยเฉพาะกลุ่ม Not Sure
- **RRC Training Curve:** Train loss ลดจาก 0.92 → 0.41 ตลอด 185 epoch, Val loss plateau ที่ ~0.58 → ควบคุม overfitting ได้ด้วย Early Stopping + LR Scheduler
- **Model Performance Chart:** เห็นพัฒนาการชัดเจนจาก baseline (~71%) ถึง Meta-Stacking ที่เป็นโมเดลเดียวที่ทะลุเส้นเป้าหมาย 74%

---

## 7. Deployment: Streamlit Web Application

`streamlit_appsleep.py` — web app deploy โมเดลจริงให้กรอกข้อมูลและรับผลพยากรณ์ real-time (**ทดลองใช้งานได้จริงที่ลิงก์ Live Demo ด้านบนสุด**):
- โหลด pipeline + 3 base models (LightGBM, SVM, RRC) + meta-learner ผ่าน `joblib`/`torch`
- UI ภาษาไทย, color-coded result card (เขียว=ไม่มีผล/เหลือง=ไม่แน่ใจ/แดง=มีผล), แสดง confidence score เป็น progress bar พร้อมคำแนะนำที่ปรับตามผลลัพธ์

---

## 8. Key Learnings

- **Data wrangling กับข้อมูลจริงที่ไม่สะอาด** (ภาษาไทยปน, ค่าช่วง, พิมพ์ผิด)
- **EDA เพื่อวางแผนโมเดล** ไม่ใช่แค่ทำให้ครบขั้นตอน — ใช้ heatmap/pairplot ตั้งสมมติฐานล่วงหน้าว่าต้องใช้ ensemble
- **จัดการ Class Imbalance และ Ensemble/Stacking** อย่างเป็นระบบ พร้อม track experiment ด้วย MLflow
- **ออกแบบ Custom Neural Network (PyTorch)** และ deploy โมเดลให้ใช้งานได้จริงผ่าน Streamlit

---

## 9. Tech Stack

`Python` · `Pandas / NumPy` · `Scikit-learn` · `LightGBM` · `XGBoost` · `PyTorch` · `imbalanced-learn (SMOTE)` · `MLflow` · `Streamlit` · `joblib`
