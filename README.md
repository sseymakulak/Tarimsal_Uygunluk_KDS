# 🌾 Tarımsal Uygunluk Karar Destek Sistemi (TUKDS)

Bu proje, tarımsal çevresel veriler (N, P, K, sıcaklık, nem, pH, yağış) kullanılarak **hangi ürünün yetiştirilmesinin daha uygun olduğunu belirleyen** hibrit bir karar destek sistemidir. Sistem, **MCDA (AHP–TOPSIS)** yöntemleri ile **Makine Öğrenmesi (Random Forest)** modelini birleştirerek kullanıcılara güvenilir, açıklanabilir ve görsel destekli bir analiz sunar.

---

## 📌 Proje Amacı
- Toprak ve iklim koşullarına göre **en uygun tarımsal ürünü önermek**
- Çok kriterli değerlendirme (AHP–TOPSIS) + Makine öğrenmesi (Random Forest) ile **hibrit analiz üretmek**
- Kullanıcı dostu Flask arayüzü üzerinden veri girişi, analiz ve sonuç görüntüleme sağlamak

---

## 🖥️ Arayüz Görselleri

### 🏠 Ana Sayfa
![Ana Sayfa](images/anasayfa.png)

---

### 📝 Form Sayfası (Veri Giriş Ekranı)
Kullanıcıdan N, P, K, sıcaklık, nem, pH ve yağış değerleri alınır.
![Form](images/form.png)

---

### 🧮 MCDA (AHP–TOPSIS) Analizi
![MCDA](images/McdaSayfasi.png)

---

### 🤖 Random Forest Ürün Tahmini
![RandomForest](images/RandomForest.png)

---

### 📈 Grafik Sonuçları
![Grafikler](images/GrafiklerSayfasi.png)

---

### 🏆 Skor Sayfası
![Skor](images/SkorSayfasi.png)

---

## 🧠 Kullanılan Yöntemler

### 1️⃣ Makine Öğrenmesi – Random Forest
- **22 ürün sınıfının sınıflandırılması**
- **7 tarımsal parametre giriş olarak kullanılır**
- Model parametreleri:
- n_estimators = 200
- max_depth = None
- random_state = 42

## PROJEYİ OLUŞTURANLAR
- Şeyma KULAK
- Melis DİNÇER
  

