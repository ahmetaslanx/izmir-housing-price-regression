[Türkçe Oku](README.md)

# Izmir Housing Price Prediction — Multiple Linear Regression (OLS)

An end-to-end multiple linear regression project on a synthetic Izmir housing dataset (`1,006` rows, `12` columns). The project covers data cleaning, exploratory data analysis (EDA), variable selection (*Backward Elimination*), multicollinearity checking (*VIF*), and test set evaluation.

Instead of only printing the R² score, I also documented the reasoning behind key decisions: **Simpson's Paradox**, **choosing `median` over `mean` for missing values**, **`.map()` vs. `LabelEncoder`**, **testing categorical dummy groups together**, and **handling borderline p-values**.

---

## Project Summary

| Item | Value |
| :--- | :--- |
| **Dataset** | Synthetic Izmir housing data (`izmir_housing_prices.csv`) |
| **Size** | `1,006` rows → **`1,000` rows**, `12` columns (after removing `6` duplicates) |
| **Train / Test Split** | `80%` (`800` rows) / `20%` (`200` rows) — `random_state=42` |
| **Model** | Multiple Linear Regression (OLS — `statsmodels`) |
| **Final Features** | `10` independent variables + intercept (`const`) |
| **Train R² / Test R²** | **`0.9231`** / **`0.9189`** |
| **Test MAE / RMSE** | **`576,287 TL`** / **`723,332 TL`** |
| **Test MAPE** | **`9.02%`** |

---

## Dataset Columns

| Column | Description | Type |
| :--- | :--- | :--- |
| `district` | District (`Bornova`, `Buca`, `Karsiyaka`, `Urla`) | Categorical |
| `area_sqm` | Area in square meters (m²) | Numeric |
| `rooms` | Number of rooms | Numeric |
| `building_age` | Building age (`28` missing) | Numeric |
| `floor` | Floor number (`15` missing) | Numeric |
| `distance_to_metro_km` | Distance to metro in km (`22` missing) | Numeric |
| `has_parking` | Has parking? (`Yes` / `No`) | Binary |
| `has_elevator` | Has elevator? (`Yes` / `No`) | Binary |
| `has_balcony` | Has balcony? (`Yes` / `No`) | Binary |
| `wall_color` | Wall color (`Beige`, `LightGray`, `White`) | Categorical |
| `listing_day` | Day of the month the listing was posted | Numeric |
| `price_try` | Housing price in TRY — **target variable** | Numeric |

---

## Workflow

1. **Data Inspection & Cleaning:** Checked shape, data types, missing values, and duplicates. Removed `6` duplicate rows to get a clean dataset of `1,000` rows (`df_clean`).
2. **Exploratory Data Analysis (EDA):** Examined category counts, district-level summaries, boxplots, and a correlation heatmap. Found a confounding effect from `district` (*Simpson's Paradox*).
3. **Splitting, Imputation & Encoding:**
   * Split the data `80/20` into training (`800`) and test (`200`) sets.
   * To prevent *data leakage*, filled missing values using **only the training set medians** (`building_age = 15.00`, `floor = 6.00`, `distance_to_metro_km = 2.04`).
   * Encoded binary columns explicitly with `.map({"Yes": 1, "No": 0})`.
   * Encoded multi-category columns with `pd.get_dummies(..., drop_first=True, dtype=int)` (reference categories: `district → Bornova`, `wall_color → Beige`).
4. **OLS Modeling & Backward Elimination (α = 0.05):** Dropped insignificant variables step by step and tested multi-column dummy groups together using a joint F-test.
5. **VIF Check:** Checked multicollinearity between `area_sqm` and `rooms`. Neither exceeded the danger threshold (`10`), and both helped prediction accuracy, so both were kept.
6. **Test Evaluation & Error Analysis:** Compared training and test metrics, checked error behavior on cheaper vs. more expensive homes, and reviewed three simple diagnostic plots.

---
### Exploratory Data Analysis (EDA) Plots

![Price Distribution by District and Correlation Heatmap](output1.png)

*Left: price distribution by district (Urla stands out with the highest prices). Right: correlation heatmap of numeric features.*

---

## Backward Elimination Summary

| Model | Features (excl. `const`) | Dropped Variable | Train R² | Adj. R² | AIC | BIC |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| `model_full` | 14 | — | 0.9240 | 0.9227 | 23,936.0 | 24,006.3 |
| `model_s1` | 13 | `listing_day` (p = 0.3566) | 0.9239 | 0.9227 | 23,934.9 | 24,000.5 |
| `model_s2` | 11 | `wall_color` group (joint F-test, p = 0.0629) | 0.9234 | 0.9223 | 23,936.5 | 23,992.7 |
| **`model_be`** | **10** | `has_balcony` (p = 0.0641) | **0.9231** | **0.9221** | 23,938.0 | **23,989.5** |

---

## Final Model (`model_be`) Coefficients & VIF

Training set results (`n = 800`), with **`Bornova`** as the reference district:

| Variable | Coefficient (TL) | p-value | VIF | Meaning (other things equal) |
| :--- | :---: | :---: | :---: | :--- |
| `const` | +1,220,054 | <0.001 | — | Intercept term (`Bornova` baseline) |
| `area_sqm` | +44,360 | <0.001 | 5.86 | +1 m² ≈ +44k TL |
| `rooms` | +297,665 | <0.001 | 5.68 | +1 room ≈ +298k TL |
| `building_age` | -49,355 | <0.001 | 1.11 | +1 year older ≈ -49k TL |
| `floor` | +29,325 | <0.001 | 1.35 | +1 floor in same district ≈ +29k TL |
| `distance_to_metro_km` | -183,301 | <0.001 | 1.66 | +1 km farther from metro ≈ -183k TL |
| `has_parking` | +558,109 | <0.001 | 1.08 | Having parking ≈ +558k TL |
| `has_elevator` | +177,485 | 0.0054 | 1.09 | Having an elevator ≈ +177k TL |
| `district_Buca` | -844,376 | <0.001 | 1.55 | Average -844k TL vs. `Bornova` |
| `district_Karsiyaka` | +1,124,367 | <0.001 | 1.43 | Average +1.12M TL vs. `Bornova` |
| `district_Urla` | +2,569,251 | <0.001 | 2.54 | Average +2.57M TL vs. `Bornova` |

---

## Train vs. Test Performance & Error Analysis

| Metric | Train (`n = 800`) | Test (`n = 200`) |
| :--- | :---: | :---: |
| **R²** | 0.9231 | **0.9189** |
| **MAE** | 582,099 TL | **576,287 TL** |
| **RMSE** | 750,556 TL | **723,332 TL** |
| **MAPE** | — | **9.02%** |
| **\|Error\| ≤ 1M TL** | 84.8% | **85.5%** |

* **No overfitting:** Train and test metrics are very close (average test house price: `7,358,475 TL`).
* **Low vs. high price error check:** Splitting training predictions at the median (`7,260,179 TL`), the lower half has an MAE of **`559,852 TL`** and the upper half has **`604,346 TL`**. There is no big gap between them.
* **Test MAE by district:** Karşıyaka `489,908 TL`, Buca `515,596 TL`, Bornova `579,639 TL`, Urla `834,451 TL`.
* **Largest errors:** Only `6` of `800` training rows have an error above `2M TL` (`5` in Urla, `1` in Buca). The two biggest outliers are expensive homes in Urla: row `594` (actual `14,855,000 TL`, predicted `9,756,618 TL`) and row `991` (actual `14,485,000 TL`, predicted `10,016,064 TL`). The test set has `3` errors above `2M TL` (largest in Urla: `+3,375,912 TL`).
* **Visual checks:** Checked three plots — *Residuals vs. Predicted* (spread around zero), *Error Distribution* (bell-shaped around zero), and *Actual vs. Predicted* (points close to the diagonal line).

---
![Residual Analysis and Actual vs. Predicted Plots](output2.png)

## Key Decisions & Q&A Notes

### 1. File Format: `.xlsx` vs. `.csv`
* `.xlsx` is a binary file, cannot be previewed directly on GitHub, and needs extra libraries. Re-saving `.csv` files in Excel with Turkish locale settings can also break `;` and `,` separators. Keeping the dataset as a plain **`.csv`** file and loading it with `pd.read_csv()` is cleaner and safer.

### 2. Simpson's Paradox (`distance_to_metro_km` and `floor`)
* Looking at all districts together, `distance_to_metro_km` has a **positive** correlation with `price_try` (`+0.10`), which looks strange.
* Once split by **`district`**, the correlation turns **negative in every single district**:
  * **Buca:** `r = -0.25` (median price `5,062,500 TL`, median distance `2.99 km`)
  * **Bornova:** `r = -0.23` (median price `6,820,000 TL`, median distance `1.32 km`)
  * **Karşıyaka:** `r = -0.19` (median price `8,370,000 TL`, median distance `1.59 km`)
  * **Urla:** `r = -0.27` (median price `10,955,000 TL`, median distance `5.43 km`)
* The same pattern appears for **`floor`** (overall `r = -0.226`, because Urla has the highest prices and mostly low-rise homes with median floor `1.0` vs. `7.0` elsewhere).
* When `district` is included in the regression, both coefficients show their true direction (`distance_to_metro_km = -183,301 TL/km`, `floor = +29,325 TL/floor`).

### 3. Missing Values: `Mean` vs. `Median`
* Missing value stats in `df_clean` (`n = 1,000`):
  * `building_age` (`28` missing): `mean = 15.64`, `median = 15.00`, `skew = 0.20`, `3×IQR` extremes `0`
  * `floor` (`15` missing): `mean = 6.12`, `median = 6.00`, `skew = 0.23`, `3×IQR` extremes `0`
  * `distance_to_metro_km` (`22` missing): `mean = 2.85`, `median = 2.05`, `skew = 2.35`, `1.5×IQR` outliers `73`, **`3×IQR` extremes `27`** (all missing rows are in central districts: Bornova `12`, Buca `4`, Karşıyaka `6`, Urla `0`)
* Because `distance_to_metro_km` is right-skewed (`|mean - median| / std = 29.5%`, vs. `2.7%` for `floor` and `6.5%` for `building_age`), missing values were filled using **only the training set medians**.

### 4. Binary Encoding: `.map()` vs. `LabelEncoder`
* On this dataset both produce `No = 0, Yes = 1`. However, `LabelEncoder` assigns codes alphabetically (which can reverse Turkish `Var`/`Yok` or `Evet`/`Hayir`), is designed for target variables (`y`), turns `NaN` into a separate class, and crashes on unseen test labels. Using **`.map({"Yes": 1, "No": 0})`** keeps the mapping explicit and safe.

### 5. Noise Variable (`listing_day`) & Intercept (`const`)
* `listing_day` has almost zero correlation with price (`r = -0.00046`) and **`p = 0.3566`** in the full model, so it was dropped first.
* The intercept (`const`) is always kept even if `p > 0.05`; removing it forces the regression line through zero and breaks the dummy reference level.

### 6. Testing Categorical Groups Together (`wall_color` F-test)
* In the full model, `wall_color_White` looked significant on its own (`p = 0.0191`) while `wall_color_LightGray` did not (`p = 0.1434`).
* Dropping only `LightGray` merges light gray homes into the hidden reference (`Beige`), changing `White`'s coefficient from `145,001 TL` to **`98,521 TL`** and its p-value from `0.0200` to **`0.0668`**.
* Running a **joint F-test** on both columns gave `F = 2.7766`, **`p = 0.0629 > 0.05`**, so the whole `wall_color` group was dropped. The same test for `district` gave **`F = 390.8156`, `p < 0.001`**, so `district` was kept.

### 7. Borderline p-value (`has_balcony`)
* After dropping `listing_day` and `wall_color`, `has_balcony` had a coefficient of `+109,688 TL` (`1.48%` of the mean training price), **`p = 0.0641`**, and a `95%` confidence interval of **`[-6,442 TL, +225,818 TL]`** (includes zero).
* Dropping it reduced R² by only `0.0003` (`0.9234 → 0.9231`) while improving BIC by `3.20` points (`23,992.7 → 23,989.5`).

### 8. Multicollinearity & VIF (`area_sqm` & `rooms`)
* `area_sqm` and `rooms` are strongly correlated (`r = 0.91`), giving `VIF ≈ 5.7–5.9` (moderate warning zone, still below `10`).
* Dropping `rooms` lowered `area_sqm`'s VIF to `1.34` and its standard error from `1,940 TL` to `946 TL`, but reduced Train R² (`0.9231 → 0.9200`), Test R² (`0.9189 → 0.9160`), and increased Test RMSE (`723,332 TL → 736,433 TL`).
* Because both signs make sense and both have `p < 0.001`, **`rooms` was kept in the model**.

### 9. Calculating Residuals: `y_train - y_pred_train` (Not `y_train - y_test`)
* An error is always *actual price − predicted price* for the **same** home. `y_train` (`800` rows) and `y_test` (`200` rows) contain completely different houses with no overlap. Training residuals are `y_train - y_pred_train`, and test errors are `y_test - y_pred_test`.

---

## Setup & Usage

Required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn statsmodels
```

Place `izmir_housing_prices.csv` and the Python script in the same folder and run the script.
