# %%
import numpy as np
import pandas as pd


# %%
pd.set_option("display.max_columns",None)
df = pd.read_csv("izmir_housing_prices.csv")
print("Boyut(satır,sütun): ",df.shape)
print("\n--- İlk 10 Satır ---")
print(df.head(10))


# %%
print("\n--- Eksik Değerler ---")
print(df.isna().sum())


# %%
print("\n--- Tekrarlanan Satır Sayısı ---")
print(df.duplicated().sum())


# %%
print("\n--- Sayısal Özet ---")
print(df.describe().round(2))


# %%
print("\n--- Veri Tipleri ve Boş Olmayan Değerler ---")
print(df.dtypes)


# %%
import matplotlib.pyplot as plt
import seaborn as sns

# 1.Tekrarlanan satırları sil
df_clean = df.drop_duplicates().reset_index(drop=True)
print("\nTekrarlar silindikten sonraki boyut: ",df_clean.shape)
print("\nEksik Değerler (Temizlik Sonrası)")
print(df_clean.isna().sum())


# %%
# 2.Kategorik Sütun Dağılımları
for col in df_clean.select_dtypes(include = "object").columns:
    print(f"\n--- {col} ---")
    print(df_clean[col].value_counts())


# %%
# 3.İlçe bazlı özet
print("\n--- İlçe Bazlı Özet ---")
print(
    df_clean.groupby("district")[
        ["price_try","area_sqm","building_age","floor","distance_to_metro_km"]
    ]
    .agg(["count","mean","median"])
    .round(1)
)


# %%
# 4.Korelasyon matrisi
print("\n--- Korelasyon Matrisi ---")
print(df_clean.corr(numeric_only = True).round(2))


# %%
fig , axes = plt.subplots(1,2,figsize = (13,5))

sns.boxplot(
    data=df_clean,
    x=df_clean["district"],
    y=df_clean["price_try"],
    hue=df_clean["district"],
    legend=False,ax=axes[0]
)
axes[0].set_title("İlçeye Göre Fiyat Dağılımı (TRY)")
axes[0].set_xlabel("İlçe")
axes[0].set_ylabel("Fiyat (TL)")

sns.heatmap(
    df_clean.corr(numeric_only = True),
    annot=True,
    cmap = "coolwarm",
    center=0,
    ax = axes[1]
)

axes[1].set_title("Sayısal Değişkenler Korelasyon Matrisi")
plt.tight_layout()
plt.show()


# %%
from sklearn.model_selection import train_test_split
import statsmodels.api as sm

# 1.Bağımsız Değişken (X) ve Hedef Değişken (Y)
X_raw = df_clean.drop(columns = ["price_try"])
y = df_clean["price_try"]

X_train,X_test,y_train,y_test = train_test_split(
    X_raw,
    y,
    test_size=0.2,
    random_state=42
)

# 2.Eksik değerleri SADECE eğitim setinin medyanlarıyla doldur (data leakage önlenir)
num_missing_cols = ["building_age","floor","distance_to_metro_km"]
train_medians = X_train[num_missing_cols].median()
print("Eğitim seti medyanları :\n",train_medians.round(2))

X_train = X_train.copy()
X_test = X_test.copy()
for col in num_missing_cols:
    X_train[col] = X_train[col].fillna(train_medians[col])
    X_test[col]  = X_test[col].fillna(train_medians[col])

# 3.Encoding
# İkili (Yes/No) Sütunlar
binary_cols = ["has_parking","has_elevator","has_balcony"]
for col in binary_cols:
    X_train[col] = X_train[col].map({"Yes":1 , "No":0})
    X_test[col] = X_test[col].map({"Yes":1 , "No":0})

# Çok kategorili sütunlar (drop_first = True ---> Dummy Variable Trap Yok)
X_train = pd.get_dummies(X_train, columns = ["district","wall_color"],drop_first=True , dtype=int)
X_test = pd.get_dummies(X_test, columns=["district","wall_color"],drop_first=True, dtype=int)

# Test verisinin sütun sırasını eğitim setiyle birebir eşitle
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

# 4. OLS Modeli Oluşturma (X_train üzerinden)
X_train_sm = sm.add_constant(X_train)
X_test_sm = sm.add_constant(X_test)
model_full = sm.OLS(y_train,X_train_sm).fit()
print(model_full.summary())


# %%
print(model_full.pvalues.sort_values(ascending = True))

# %%
# 1.Modeldeki Verimsiz Değişkenleri Çıkarıp Test Ediyoruz
X_s1 = X_train_sm.drop(columns = ["listing_day"])
model_s1 = sm.OLS(y_train,X_s1).fit()

# 2.Kategorik değişken grubunu topluca test et (wall_color ve district)
print("--- wall_color Toplu F-Testi ---")
print(model_s1.f_test(["wall_color_LightGray = 0","wall_color_White = 0"]))

print("\n--- district Toplu F-Testi ---")
print(model_s1.f_test(["district_Buca = 0","district_Karsiyaka = 0","district_Urla = 0"]))

# 3.wall_color grubunu çıkarıp has_balcony'ye tekrar bak
X_s2 = X_s1.drop(columns = ["wall_color_LightGray","wall_color_White"])
model_s2 = sm.OLS(y_train,X_s2).fit()
print("\n--- wall_color sonrası en yüksek P-value değerleri ---")
print(model_s2.pvalues.sort_values(ascending = False).head(4))

# 4.has_balcony da 0.05 üstünde kalıyor --> çıkar ve temiz modeli kur
X_be = X_s2.drop(columns = ["has_balcony"])
model_be = sm.OLS(y_train,X_be).fit()
print("\n",model_be.summary())

# %%

from statsmodels.stats.outliers_influence import variance_inflation_factor
vif_listesi = []
for i in range(1,X_be.shape[1]):
    vif_degeri = variance_inflation_factor(X_be.values,i)
    vif_listesi.append([X_be.columns[i], round(vif_degeri,2)])

vif_tablosu = pd.DataFrame(vif_listesi,columns = ["Degisken","VIF"])
print(vif_tablosu.sort_values(by="VIF",ascending = False))

# %%
# Model Test Grafik Aşaması
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Eğitim ve Test tahminleri + hatalar (Gerçek - Tahmin)
y_pred_train = model_be.predict(X_be)
y_pred_test = model_be.predict(X_test_sm[X_be.columns])
hatalar = y_train - y_pred_train

# 2. Başarı metrikleri (Eğitim vs Test)
print("=== EĞİTİM vs TEST ===")
print(f"Eğitim R²   : {model_be.rsquared:.4f} | Test R²   : {r2_score(y_test, y_pred_test):.4f}")
print(f"Eğitim MAE  : {mean_absolute_error(y_train, y_pred_train):,.0f} TL | Test MAE  : {mean_absolute_error(y_test, y_pred_test):,.0f} TL")
print(f"Eğitim RMSE : {np.sqrt(mean_squared_error(y_train, y_pred_train)):,.0f} TL | Test RMSE : {np.sqrt(mean_squared_error(y_test, y_pred_test)):,.0f} TL")

# Test setinde ortalama yüzde hata ve 1 milyon TL altında kalanların oranı
test_mape = (np.abs((y_test - y_pred_test) / y_test)).mean() * 100
test_1m_icinde = (np.abs(y_test - y_pred_test) <= 1_000_000).mean() * 100
print(f"Test MAPE   : %{test_mape:.2f}")
print(f"Test setinde 1 milyon TL altında hata oranı: %{test_1m_icinde:.1f}")

# 3. Ucuz evlerde mi daha çok sapıyor, pahalı evlerde mi? (Breusch-Pagan'ın basit hali)
orta_fiyat = y_pred_train.median()
dusuk_hata = hatalar[y_pred_train <= orta_fiyat]
yuksek_hata = hatalar[y_pred_train > orta_fiyat]

print(f"\n=== UCUZ vs PAHALI EV HATA KIYASI (Sınır: {orta_fiyat:,.0f} TL) ===")
print(f"Alt yarı  -> Ortalama mutlak hata: {dusuk_hata.abs().mean():,.0f} TL")
print(f"Üst yarı  -> Ortalama mutlak hata: {yuksek_hata.abs().mean():,.0f} TL")

# 4. 3'lü sade grafik
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# Hatalar vs Tahmin (rastgele bulut gibi dağılmalı, huni/kavis olmamalı)
axes[0].scatter(y_pred_train / 1e6, hatalar / 1e6, alpha=0.45, s=20)
axes[0].axhline(0, color="red", linestyle="--")
axes[0].set_title("Hatalar vs Tahmin (Eğitim)")
axes[0].set_xlabel("Tahmin (Milyon TL)")
axes[0].set_ylabel("Hata (Milyon TL)")

# Hata Dağılımı (çan eğrisi gibi 0 etrafında toplanmalı)
sns.histplot(hatalar / 1e6, kde=True, bins=30, ax=axes[1])
axes[1].axvline(0, color="red", linestyle="--")
axes[1].set_title("Hata Dağılımı")
axes[1].set_xlabel("Hata (Milyon TL)")

# Gerçek vs Tahmin (noktalar kırmızı çizgiye yakın olmalı)
axes[2].scatter(y_test / 1e6, y_pred_test / 1e6, alpha=0.6, color="green")
lim = [y_test.min() / 1e6 - 0.5, y_test.max() / 1e6 + 0.5]
axes[2].plot(lim, lim, color="red", linestyle="--", label="Tam isabet")
axes[2].set_title("Gerçek vs Tahmin (Test Seti)")
axes[2].set_xlabel("Gerçek Fiyat (Milyon TL)")
axes[2].set_ylabel("Tahmin (Milyon TL)")
axes[2].legend()

plt.tight_layout()
plt.show()
