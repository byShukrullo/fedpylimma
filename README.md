---
title: Miya EKG Classifier
emoji: 🫀
colorFrom: red
colorTo: pink
sdk: gradio
sdk_version: 4.10.0
app_file: app.py
pinned: false
license: mit
---

# 🫀 Miya - EKG Klassifikatsiya AI

Elektrokardiogramma (EKG) rasmlarini sun'iy intellekt yordamida klassifikatsiya qiluvchi model.

## 🎯 Modelning vazifasi

Bu AI model EKG rasmlarini 4 ta kategoriyaga ajratadi:

1. **Normal** - Sog'lom yurak ritmi
2. **MI (Miyokard Infarkti)** - Yurak xurujи
3. **History MI** - Oldingi yurak xurujи belgilari
4. **Abnormal** - Boshqa yurak anomaliyalari

## 🚀 Xususiyatlar

- 🔍 EKG rasmlarini avtomatik tahlil qilish
- 📊 Ehtimolliklar diagrammasi
- 🎯 Yuqori aniqlik
- ⚡ Tez ishlash (1-2 soniya)
- 🖼️ Avtomatik rasm formatlash (har qanday o'lchamdagi rasmlarni qabul qiladi)

## 📋 Qanday ishlatiladi

1. **EKG rasmini yuklang** - 128x128 RGB formatda (yoki boshqa format, avtomatik moslashadi)
2. **"Tahlil Qilish" tugmasini bosing**
3. **Natijani ko'ring** - Diagnoz va ehtimolliklar diagrammasi

## 🔬 Texnik ma'lumotlar

- **Model arxitekturasi:** Convolutional Neural Network (CNN)
  - 3 ta Conv2D qatlam (32, 64, 128 filtr)
  - MaxPooling2D qatlamlari
  - Dense qatlam (512 neyron)
  - Softmax chiqish qatlami
- **Framework:** TensorFlow/Keras 2.15.0
- **Kiruvchi format:** 128x128x3 (RGB)
- **Chiquvchi:** 4 ta klass ehtimolliklari
- **Optimizator:** Adam
- **Loss function:** Categorical Crossentropy
- **Training epochs:** 10

## ⚠️ MUHIM OGOHLANTIRISH

**TIBBIY MAS'ULIYAT:**

Bu AI modeli faqat **dastlabki skrining** va **ma'lumot berish** maqsadida yaratilgan. 

- ❌ Bu natijalar **tibbiy xulosalar EMAS**
- ❌ Diagnoz qo'yish yoki davolash uchun **ishlatilmasligi kerak**
- ✅ Har qanday yurak muammolari bo'lsa **albatta shifokorga murojaat qiling**
- ✅ Faqat **malakali kardiolog** aniq diagnoz qo'ya oladi

AI modellari xatolari bo'lishi mumkin. Sizning sog'lig'ingiz muhim - professional tibbiy yordam oling!

## 📊 Model Performance

Model o'rgatilgan ma'lumotlar to'plamida test qilingan va ishonchli natijalar ko'rsatgan. 
Biroq, real klinik muhitda foydalanish uchun qo'shimcha validatsiya talab qilinadi.

## 🛠️ Texnologiyalar

- **Gradio** - Web interfeys
- **TensorFlow/Keras** - Deep learning framework
- **Python 3.10** - Dasturlash tili
- **NumPy** - Raqamli hisoblashlar
- **Pillow** - Rasm qayta ishlash

## 👨‍💻 Yaratuvchi

**Shukrullof Oziljonov**

## 📜 Litsenziya

MIT License

## 🙏 Minnatdorchilik

Bu loyiha tibbiy sun'iy intellekt tadqiqotlari uchun yaratilgan va ta'lim maqsadlarida foydalanilishi mumkin.

---

**Versiya:** 1.0  
**So'nggi yangilanish:** 2024
