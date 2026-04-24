"""
TITANIC: MACHINE LEARNING FROM DISASTER
Bu betik, Kaggle Titanic veri setini kullanarak yolcuların hayatta kalma 
durumlarını tahmin eden bir Random Forest (Rastgele Orman) modeli içerir.
"""

# 1. KÜTÜPHANELER
import os
import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# ==========================================
# 2. VERİ YÜKLEME
# ==========================================
print("Veriler Kaggle üzerinden indiriliyor/okunuyor...")
klasor_yolu = kagglehub.competition_download('titanic')
train_dosyasi = os.path.join(klasor_yolu, 'train.csv')
test_dosyasi = os.path.join(klasor_yolu, 'test.csv')

# Pandas ile veriyi DataFrame'e çevirme
train_veriler = pd.read_csv(train_dosyasi)

# ==========================================
# 3. VERİ ÖN İŞLEME VE TEMİZLİK
# ==========================================
# Age (Yaş): Boş değerleri veri setinin yaş ortalaması ile doldurma
yas_ort = train_veriler['Age'].mean()
train_veriler['Age'] = train_veriler['Age'].fillna(yas_ort)

# Embarked (Biniş Limanı): Boş olan 2 değeri en çok tekrar eden (mod) liman ile doldurma
mod_embarked = train_veriler['Embarked'].mode()[0]
train_veriler['Embarked'] = train_veriler['Embarked'].fillna(mod_embarked)

# Gereksiz Sütunların Silinmesi (Çok fazla boşluk içeren veya tahmine katkısı olmayanlar)
train_veriler = train_veriler.drop(['Cabin', 'Name', 'Ticket', 'PassengerId'], axis=1)

# ==========================================
# 4. KATEGORİK VERİLERİ SAYISALLAŞTIRMA
# ==========================================
# Sex (Cinsiyet): Binary (İkili) kodlama
train_veriler['Sex'] = train_veriler['Sex'].map({'male': 1, 'female': 0})

# Embarked (Biniş Limanı): One-Hot Encoding (Kukla Değişkenler)
train_veriler = pd.get_dummies(train_veriler, columns=['Embarked'])

# ==========================================
# 5. MODEL HAZIRLIĞI (X ve y Ayrımı)
# ==========================================
# Hedef değişken (y) ve Özellikler (X)
X = train_veriler.drop('Survived', axis=1)
y = train_veriler['Survived']

# Veriyi Eğitim (%80) ve Test (%20) olarak ikiye ayırma
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# ==========================================
# 6. MODEL EĞİTİMİ
# ==========================================
# 100 Karar Ağacından oluşan Random Forest modeli
rfc = RandomForestClassifier(n_estimators=100, random_state=0)
rfc.fit(X_train, y_train)

# Test verisi üzerinden tahmin yapma
tahminler = rfc.predict(X_test)

# ==========================================
# 7. MODEL DEĞERLENDİRMESİ
# ==========================================
score = accuracy_score(y_test, tahminler)
matris = confusion_matrix(y_test, tahminler)

print("\n" + "="*40)
print(f"📊 MODEL SONUÇLARI")
print("="*40)
print(f"Doğruluk Oranı (Accuracy) : %{score*100:.2f}")
print("-" * 40)
print("Karmaşıklık Matrisi (Confusion Matrix):")
print(f"Gerçekte Ölenler   -> Doğru Bilinen: {matris[0][0]} | Yanlış Bilinen: {matris[0][1]}")
print(f"Gerçekte Yaşayanlar-> Yanlış Bilinen: {matris[1][0]} | Doğru Bilinen: {matris[1][1]}")
print("="*40)