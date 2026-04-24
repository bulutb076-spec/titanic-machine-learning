# 🚢 Titanic Survival Prediction with Random Forest

Bu proje, Kaggle'ın ünlü "Titanic: Machine Learning from Disaster" veri setini kullanarak yolcuların hayatta kalma ihtimallerini tahmin eden bir makine öğrenmesi modelidir. 

## 🛠️ Kullanılan Teknolojiler
* **Dil:** Python
* **Kütüphaneler:** Pandas, Scikit-Learn, Kagglehub
* **Algoritma:** Random Forest Classifier (100 Estimators)

## 🧹 Veri Ön İşleme (Data Preprocessing) Adımları
Veri seti modele verilmeden önce şu işlemlerden geçirilmiştir:
1. **Eksik Veri Doldurma:** `Age` (Yaş) sütunundaki boşluklar yaş ortalamasıyla, `Embarked` (Biniş Limanı) sütunundaki boşluklar ise en çok tekrar eden değerle (mod) dolduruldu.
2. **Gereksiz Sütunların Atılması:** Modelin kafasını karıştıracak ve analitik değeri olmayan `PassengerId`, `Name`, `Ticket` ve `%77`'si boş olan `Cabin` sütunları veri setinden çıkarıldı.
3. **Kategorik Veri Dönüşümü:** * `Sex` sütunu Map yöntemiyle sayısallaştırıldı (Male: 1, Female: 0).
   * `Embarked` sütunu aralarında hiyerarşi olmaması için **One-Hot Encoding** (`pd.get_dummies`) yöntemiyle parçalandı.

## 📊 Model Performansı
Model `train_test_split` ile %80 Eğitim, %20 Test olacak şekilde ayrılmış ve aşağıdaki sonuçlar elde edilmiştir:

* **Doğruluk Oranı (Accuracy):** %84.92
* **Confusion Matrix Özeti:** Model özellikle hayatını kaybeden yolcuları tahmin etmede oldukça yüksek bir başarı göstermiştir (110 kişiden 100'ünü doğru bilmiştir).

## 🚀 Nasıl Çalıştırılır?
Kodu kendi makinenizde çalıştırmak için gerekli kütüphaneleri yükleyin:
`pip install pandas scikit-learn kagglehub`

Ardından scripti çalıştırın:
`python titanic.py`