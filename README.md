[Read in English](README.en.md)

# İzmir Konut Fiyat Tahmini — Çoklu Doğrusal Regresyon (OLS)

Sentetik bir İzmir konut veri seti (`1.006` satır, `12` sütun) üzerinde veri temizleme, keşifçi veri analizi (EDA), değişken seçimi (*Backward Elimination*), çoklu doğrusal bağlantı (*VIF*) kontrolü ve test seti değerlendirmesi adımlarını içeren uçtan uca bir regresyon projesi.

Projede sadece modelin R² skorunu almakla kalınmamış; **Simpson Paradoksu**, **eksik değer doldurmada `mean` vs `median` seçimi**, **`.map()` vs `LabelEncoder` tercihi**, **kategorik dummy grubunun toplu testi** ve **sınırda p-value kararları** gibi kritik noktalar neden–sonuç ilişkisiyle belgelenmiştir.

---

## Proje Özeti

| Özellik | Değer |
| :--- | :--- |
| **Veri Seti** | Sentetik İzmir konut verisi (`izmir_housing_prices.csv`) |
| **Boyut** | `1.006` satır → **`1.000` satır**, `12` sütun (`6` tekrar silindikten sonra) |
| **Eğitim / Test Ayrımı** | `%80` (`800` satır) / `%20` (`200` satır) — `random_state=42` |
| **Model** | Çoklu Doğrusal Regresyon (OLS — `statsmodels`) |
| **Nihai Özellik Sayısı** | `10` bağımsız değişken + sabit terim (`const`) |
| **Eğitim R² / Test R²** | **`0,9231`** / **`0,9189`** |
| **Test MAE / RMSE** | **`576.287 TL`** / **`723.332 TL`** |
| **Test MAPE (Ort. Yüzde Hata)** | **`%9,02`** |

---

## Veri Seti Değişkenleri

| Sütun | Açıklama | Tip |
| :--- | :--- | :--- |
| `district` | İlçe (`Bornova`, `Buca`, `Karsiyaka`, `Urla`) | Kategorik |
| `area_sqm` | Brüt/kullanım alanı (m²) | Sayısal |
| `rooms` | Oda sayısı | Sayısal |
| `building_age` | Bina yaşı (`28` eksik) | Sayısal |
| `floor` | Bulunduğu kat (`15` eksik) | Sayısal |
| `distance_to_metro_km` | Metroya uzaklık, km (`22` eksik) | Sayısal |
| `has_parking` | Otopark var mı? (`Yes` / `No`) | İkili Kategorik |
| `has_elevator` | Asansör var mı? (`Yes` / `No`) | İkili Kategorik |
| `has_balcony` | Balkon var mı? (`Yes` / `No`) | İkili Kategorik |
| `wall_color` | Duvar rengi (`Beige`, `LightGray`, `White`) | Kategorik |
| `listing_day` | İlanın ayın kaçıncı günü girildiği | Sayısal |
| `price_try` | Konut fiyatı (TL) — **hedef değişken** | Sayısal |

---

## Proje Akışı

1. **Veri İnceleme ve Temizlik:** Boyut, veri tipleri, eksik değerler ve tekrarlanan satırlar kontrol edildi; `6` tekrar satır silinerek `1.000` satırlık temiz veri (`df_clean`) oluşturuldu.
2. **Keşifçi Veri Analizi (EDA):** Kategorik dağılımlar, ilçe bazlı fiyat–özellik özetleri, ilçe boxplot'ları ve korelasyon ısı haritası incelendi. `district` değişkeninin gizli karıştırıcı etkisi (*Simpson Paradoksu*) tespit edildi.
3. **Bölme, Eksik Değer Doldurma ve Kodlama:**
   * Veri `%80` eğitim (`800`), `%20` test (`200`) olarak ayrıldı.
   * Veri sızıntısını (*data leakage*) önlemek için eksik değerler **yalnızca eğitim setinin medyanlarıyla** dolduruldu (`building_age = 15,00`, `floor = 6,00`, `distance_to_metro_km = 2,04`).
   * İkili sütunlar `.map({"Yes": 1, "No": 0})` ile açıkça kodlandı.
   * Çok kategorili sütunlar `pd.get_dummies(..., drop_first=True, dtype=int)` ile dönüştürüldü (referanslar: `district → Bornova`, `wall_color → Beige`).
4. **OLS Modelleme ve Değişken Seçimi (*Backward Elimination*, α = 0,05):** Anlamsız değişkenler tek tek ve dummy grupları toplu F-testiyle kontrol edilerek elendi.
5. **VIF Kontrolü:** `area_sqm` ve `rooms` arasındaki örtüşme ölçüldü; kırmızı bölge (`> 10`) görülmediği ve ikisi de tahmin gücüne katkı verdiği için modelde tutuldu.
6. **Test Değerlendirmesi ve Hata Analizi:** Eğitim ve test skorları karşılaştırıldı; hataların ucuz/pahalı evlerdeki davranışı ve 3 kontrol grafiği incelendi.

---
### Keşifçi Veri Analizi (EDA) Grafikleri

![İlçeye Göre Fiyat Dağılımı ve Korelasyon Matrisi](output1.png)

*Solda ilçelere göre fiyat dağılımı (Urla'nın yüksek fiyat bandı net görünüyor), sağda ise sayısal değişkenlerin genel korelasyon matrisi yer alıyor.*

## Değişken Eleme (*Backward Elimination*) Özeti

| Model | Değişken (`const` hariç) | Çıkarılan Değişken | Eğitim R² | Adj. R² | AIC | BIC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `model_full` | 14 | — | 0,9240 | 0,9227 | 23.936,0 | 24.006,3 |
| `model_s1` | 13 | `listing_day` (p = 0,3566) | 0,9239 | 0,9227 | 23.934,9 | 24.000,5 |
| `model_s2` | 11 | `wall_color` grubu (toplu F-testi, p = 0,0629) | 0,9234 | 0,9223 | 23.936,5 | 23.992,7 |
| **`model_be`** | **10** | `has_balcony` (p = 0,0641) | **0,9231** | **0,9221** | 23.938,0 | **23.989,5** |

---

## Nihai Model (`model_be`) Katsayıları ve VIF Değerleri

Referans ilçe **`Bornova`** olmak üzere eğitim seti (`n = 800`) üzerindeki katsayılar ve VIF sonuçları:

| Değişken | Katsayı (TL) | p-value | VIF | Yorum |
| :--- | :---: | :---: | :---: | :--- |
| `const` | +1.220.054 | <0,001 | — | Sabit taban terimi (`Bornova` referansı) |
| `area_sqm` | +44.360 | <0,001 | 5,86 | Diğer özellikler sabitken +1 m² ≈ +44 bin TL |
| `rooms` | +297.665 | <0,001 | 5,68 | Diğer özellikler sabitken +1 oda ≈ +298 bin TL |
| `building_age` | -49.355 | <0,001 | 1,11 | Bina 1 yaş yaşlandıkça ≈ -49 bin TL |
| `floor` | +29.325 | <0,001 | 1,35 | Aynı ilçede +1 kat ≈ +29 bin TL |
| `distance_to_metro_km` | -183.301 | <0,001 | 1,66 | Aynı ilçede metroya +1 km uzaklık ≈ -183 bin TL |
| `has_parking` | +558.109 | <0,001 | 1,08 | Otopark varlığı ≈ +558 bin TL |
| `has_elevator` | +177.485 | 0,0054 | 1,09 | Asansör varlığı ≈ +177 bin TL |
| `district_Buca` | -844.376 | <0,001 | 1,55 | `Bornova`'ya göre ortalama -844 bin TL |
| `district_Karsiyaka` | +1.124.367 | <0,001 | 1,43 | `Bornova`'ya göre ortalama +1,12M TL |
| `district_Urla` | +2.569.251 | <0,001 | 2,54 | `Bornova`'ya göre ortalama +2,57M TL |

---

## Eğitim vs. Test Performansı ve Hata Analizi

| Metrik | Eğitim (`n = 800`) | Test (`n = 200`) |
| :--- | :---: | :---: |
| **R²** | 0,9231 | **0,9189** |
| **MAE** (Ort. mutlak hata) | 582.099 TL | **576.287 TL** |
| **RMSE** | 750.556 TL | **723.332 TL** |
| **MAPE** (Ort. yüzde hata) | — | **%9,02** |
| **\|Hata\| ≤ 1 Milyon TL Oranı** | %84,8 | **%85,5** |

* **Ezberleme (*overfitting*) yok:** Eğitim ve test skorları neredeyse birebir örtüşüyor (ortalama test ev fiyatı: `7.358.475 TL`).
* **Ucuz vs. pahalı ev hata kıyası:** Tahmini medyan fiyat olan `7.260.179 TL` sınır alınarak bakıldığında, alt yarıda ortalama mutlak hata **`559.852 TL`**, üst yarıda ise **`604.346 TL`** çıkıyor. Arada büyük bir uçurum yok.
* **İlçe bazında ortalama test hatası (MAE):** Karşıyaka `489.908 TL`, Buca `515.596 TL`, Bornova `579.639 TL`, Urla `834.451 TL`.
* **Büyük sapmalar:** Eğitim setindeki `800` evin yalnızca `6` tanesinde hata `2 milyon TL`'yi geçiyor (`5`'i Urla, `1`'i Buca). En yüksek iki sapma `Urla`'daki yüksek fiyatlı iki evden geliyor: satır `594` (gerçek `14.855.000 TL`, tahmin `9.756.618 TL`) ve satır `991` (gerçek `14.485.000 TL`, tahmin `10.016.064 TL`). Test setinde de `2 milyon TL` üzeri `3` sapma var (en büyüğü Urla, `+3.375.912 TL`).
* **Kontrol grafikleri:** *Hatalar vs. Tahmin* (sıfır etrafında dengeli dağılım), *Hata Dağılımı* (sıfır merkezli çan eğrisi) ve *Gerçek vs. Tahmin* (noktalar `tam isabet` çizgisine yakın) grafikleriyle model görsel olarak doğrulandı.

---
![Hata Analizi ve Gerçek vs. Tahmin Grafikleri](output2.png)

## Sorgulama ve Neden–Sonuç Notları

### 1. Veri Formatı: `.xlsx` mi `.csv` mi?
* **Soru:** Veri seti GitHub'a `.xlsx` olarak mı `.csv` olarak mı yüklenmeli?
* **Neden–Sonuç:** Windows `.csv` dosyalarını Excel simgesiyle açtığı için ikisi karışır; fakat `.xlsx` ikili bir dosyadır, GitHub üzerinde önizlenmez ve ekstra kütüphane gerektirir. Türkçe yerel ayarlarda Excel'den tekrar kaydedilen `.csv` dosyalarında `;` ve `,` ayırıcıları da bozulabilir.
* **Çözüm:** Dosyayı doğrudan düz metin **`.csv`** olarak tutup `pd.read_csv()` ile okumak.

### 2. Simpson Paradoksu (`distance_to_metro_km` ve `floor`)
* **Soru:** *"Metroya uzaklaştıkça fiyatın artması mantıksız — korelasyon neden pozitif çıkıyor?"*
* **Neden–Sonuç:** Tüm ilçeler tek havuza alındığında `distance_to_metro_km` ile `price_try` korelasyonu pozitif çıkar (`+0,10`). Ancak karıştırıcı değişken **`district`** ayrıldığında her ilçede **negatife döner**:
  * **Buca:** `r = -0,25` (medyan fiyat `5.062.500 TL`, medyan metro uzaklığı `2,99 km`)
  * **Bornova:** `r = -0,23` (medyan fiyat `6.820.000 TL`, medyan metro uzaklığı `1,32 km`)
  * **Karşıyaka:** `r = -0,19` (medyan fiyat `8.370.000 TL`, medyan metro uzaklığı `1,59 km`)
  * **Urla:** `r = -0,27` (medyan fiyat `10.955.000 TL`, medyan metro uzaklığı `5,43 km`)
* Benzer şekilde **`floor`** değişkeni de genel korelasyonda `-0,226` görünür (Urla evleri hem en pahalı hem de az katlı: medyan kat `1,0`, diğer ilçelerde `7,0`).
* **Çözüm:** `district` sütununu çoklu regresyona eklediğimizde iki değişken de gerçek yönüne döndü (`distance_to_metro_km = -183.301 TL/km`, `floor = +29.325 TL/kat`).

### 3. Eksik Değer Doldurma: `Mean` mi `Median` mı?
* **Soru:** *"Boş değerleri neden ortalamayla değil medyanla doldurduk?"*
* **Neden–Sonuç:** Eksik değer bulunan sayısal sütunlar `df_clean` (`n = 1.000`) üzerinde incelendiğinde:
  * `building_age` (`28` eksik): `mean = 15,64`, `median = 15,00`, `skew = 0,20`, `3×IQR` aşırı uç `0`
  * `floor` (`15` eksik): `mean = 6,12`, `median = 6,00`, `skew = 0,23`, `3×IQR` aşırı uç `0`
  * `distance_to_metro_km` (`22` eksik): `mean = 2,85`, `median = 2,05`, `skew = 2,35`, `1,5×IQR` aykırı `73`, **`3×IQR` aşırı uç `27`** (eksiklerin tamamı merkez ilçelerde: Bornova `12`, Buca `4`, Karşıyaka `6`, Urla `0`)
* Ayrıca `|mean - median| / std` oranı `floor` için `%2,7`, `building_age` için `%6,5` iken `distance_to_metro_km` için **`%29,5`** seviyesinde.
* **Çözüm:** Sağa çarpık ve aşırı uç içeren `distance_to_metro_km` nedeniyle **yalnızca `X_train` üzerinden hesaplanan medyanlar** hem eğitim hem test setine uygulandı.

### 4. İkili Değişken Kodlama: `.map()` mi `LabelEncoder` mı?
* **Soru:** *"İkili (`Yes`/`No`) sütunlarda neden `LabelEncoder` kullanmadık?"*
* **Neden–Sonuç:** Bu veri setinde eksik/beklenmedik değer olmadığı için ikisi de aynı sonucu üretir (`No = 0`, `Yes = 1`). Ancak `LabelEncoder`'ın üç önemli riski vardır:
  1. **Alfabetik sıra tuzağı:** Türkçe `Var`/`Yok` → `{'Var': 0, 'Yok': 1}`, `Evet`/`Hayir` → `{'Evet': 0, 'Hayir': 1}` şeklinde ters kodlanabilir.
  2. **Tasarım amacı:** `LabelEncoder` bağımsız değişkenler (`X`) için değil, hedef değişken (`y`) içindir.
  3. **Eksik ve yeni etiket davranışı:** `NaN` değerini sessizce `2` gibi ayrı bir sınıf yapar; testte görülmemiş bir etiket gelirse hata verip kodu durdurur. `.map()` ise ikisini de `NaN` bırakıp görünür kılar.
* **Çözüm:** Yönü açık ve okunur olan **`.map({"Yes": 1, "No": 0})`** tercih edildi.

### 5. Gürültü Değişkeni (`listing_day`) ve Sabit Terim (`const`)
* `listing_day` ile `price_try` arasındaki korelasyon sıfıra çok yakındır (`r = -0,00046`); ilk tam OLS modelinde de **`p = 0,3566`** çıktığı için ilk adımda elendi.
* Sabit terim (`const`), `p > 0,05` çıksa bile çıkarılmaz; çıkarılırsa regresyon doğrusu orijinden geçmeye zorlanır, katsayılar ve `drop_first=True` referans seviyesi bozulur.

### 6. Kategorik Değişken Grubunu Toplu Test Etme (`wall_color` F-testi)
* **Soru:** *"`wall_color_White` ilk modelde `p = 0,0191` çıkmasına rağmen neden ikisini birden sildik?"*
* **Neden–Sonuç:** `wall_color_LightGray` ve `wall_color_White` tek bir `wall_color` sütunundan üretildi (`Beige` referans). Sadece `LightGray` silinirse açık gri evler referans olan `Beige`'in içine karışır ve `White`'ın katsayısı `145.001 TL`'den **`98.521 TL`'ye**, p-değeri ise `0,0200`'den **`0,0668`'e** düşer.
* **Çözüm:** Tüm grup için toplu **F-testi** yapıldı (`F = 2,7766`, **`p = 0,0629 > 0,05`**). Duvar rengi bir bütün olarak anlamlı çıkmadığı için iki sütun beraber çıkarıldı. Aynı test `district` için **`F = 390,8156`, `p < 0,001`** verdiğinden ilçe değişkenleri korundu.

### 7. Sınırda p-value Kararı (`has_balcony`)
* `listing_day` ve `wall_color` elendikten sonra `has_balcony` için katsayı `+109.688 TL` (ortalama eğitim fiyatının `%1,48`'i), **`p = 0,0641`** ve `%95` güven aralığı **`[-6.442 TL, +225.818 TL]`** çıktı (`0`'ı kapsıyor).
* `%5` anlamlılık kuralına göre çıkarıldığında R² yalnızca `0,0003` oynadı (`0,9234 → 0,9231`), BIC ise `3,20` puan iyileşti (`23.992,7 → 23.989,5`).

### 8. Çoklu Doğrusal Bağlantı ve VIF Kararı (`area_sqm` & `rooms`)
* **Soru:** *"`area_sqm` ile `rooms` arasında `r = 0,91` korelasyon ve `VIF ≈ 5,7–5,9` var; `rooms` silinmeli mi?"*
* **Neden–Sonuç:** `VIF` değerleri `5–10` arasındaki sarı bölgede olsa da tehlike sınırı (`10`) altında. `rooms` çıkarıldığında `area_sqm` VIF değeri `1,34`'e ve standart hatası `1.940 TL`'den `946 TL`'ye düşüyor; fakat Eğitim R² (`0,9231 → 0,9200`), Test R² (`0,9189 → 0,9160`) geriliyor ve Test RMSE yükseliyor (`723.332 TL → 736.433 TL`).
* **Çözüm:** İki değişkenin de işareti mantıklı ve `p < 0,001` seviyesinde anlamlı olduğu için **`rooms` modelde tutuldu**.

### 9. Hata Hesabı: `y_train - y_pred_train` (Neden `y_train - y_test` Değil?)
* Hata her zaman *aynı evin gerçek fiyatı − tahmin edilen fiyatı*dır. `y_train` (`800` ev) ve `y_test` (`200` ev) farklı evlerin gerçek fiyatlarıdır; ikisinin ortak satırı yoktur. Eğitim hataları `y_train - y_pred_train`, test hataları `y_test - y_pred_test` olarak hesaplanır.

---

## Kurulum ve Çalıştırma

Gerekli kütüphaneler:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
```

Veri seti (`izmir_housing_prices.csv`) ve Python betiği aynı klasörde olacak şekilde çalıştırılabilir.
