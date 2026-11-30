# EXNO-3-DS: Feature Encoding and Transformation

## AIM
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

## ALGORITHM
**STEP 1:** Read the given Data.

**STEP 2:** Clean the Data Set using Data Cleaning Process.

**STEP 3:** Apply Feature Encoding for the feature in the data set.

**STEP 4:** Apply Feature Transformation for the feature in the data set.

**STEP 5:** Save the data to the file.

---

## FEATURE ENCODING

### 1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.

### 2. Label Encoding
Label encoding is a simple and straightforward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called a label.

### 3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in only log₂(n) features.

### 4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal (do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

---

## METHODS USED FOR DATA TRANSFORMATION

### 1. Function Transformation
- Log Transformation
- Reciprocal Transformation
- Square Root Transformation
- Square Transformation

### 2. Power Transformation
- Box-Cox method
- Yeo-Johnson method

### Feature Scaling (also applied)
- Standardization (`StandardScaler`)
- Min-Max Scaling (`MinMaxScaler`)
- Normalization (`Normalizer`)

---

## DATASETS USED

| Dataset | File | Shape | Description |
|---|---|---|---|
| Dataset 1 | `Data_to_Transform.csv` | 10000 × 4 | Numerical columns with different skewness: Moderate Positive, Highly Positive, Moderate Negative, Highly Negative |
| Dataset 2 | `data.csv` | 10 × 7 | Categorical data: `id`, `bin_1`, `bin_2`, `City`, `Ord_1`, `Ord_2`, `Target` |
| Dataset 3 | `Encoding Data.csv` | 10 × 5 | Categorical data: `id`, `bin_1`, `bin_2`, `nom_0`, `ord_2` |

## LIBRARIES USED
`pandas`, `numpy`, `scikit-learn`, `category_encoders`

---

## CODING AND OUTPUT

### 1. Install and Import Libraries
```python
%pip install scikit-learn

import pandas as pd
import numpy as np
from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer
)

print("All libraries imported successfully!")
```
**Output:**
```
All libraries imported successfully!
```

### 2. Read the Data
```python
import pandas as pd

df1 = pd.read_csv("Data_to_Transform.csv")
df2 = pd.read_csv("data.csv")
df3 = pd.read_csv("Encoding Data.csv")

print("All three datasets loaded successfully!")
```
**Output:**
```
All three datasets loaded successfully!
```

```python
print("DATASET 1")
display(df1.head())

print("DATASET 2")
display(df2.head())

print("DATASET 3")
display(df3.head())
```
**Output:**

Dataset 1

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.899990 | 2.895074 | 11.180748 | 9.027485 |
| 1 | 1.113554 | 2.962385 | 10.842938 | 9.009762 |
| 2 | 1.156830 | 2.966378 | 10.817934 | 9.006134 |
| 3 | 1.264131 | 3.000324 | 10.764570 | 9.000125 |
| 4 | 1.323914 | 3.012109 | 10.753117 | 8.981296 |

Dataset 2

| | id | bin_1 | bin_2 | City | Ord_1 | Ord_2 | Target |
|---|---|---|---|---|---|---|---|
| 0 | 0 | F | N | Delhi | Hot | High School | 0 |
| 1 | 1 | F | Y | Bangalore | Warm | Masters | 1 |
| 2 | 2 | M | N | Mumbai | Very Hot | Diploma | 1 |
| 3 | 3 | M | Y | Chennai | Cold | Bachelors | 0 |
| 4 | 4 | M | Y | Delhi | Cold | Bachelors | 1 |

Dataset 3

| | id | bin_1 | bin_2 | nom_0 | ord_2 |
|---|---|---|---|---|---|
| 0 | 0 | F | N | Red | Hot |
| 1 | 1 | F | Y | Blue | Warm |
| 2 | 2 | F | N | Blue | Cold |
| 3 | 3 | F | N | Green | Warm |
| 4 | 4 | T | N | Red | Cold |

### 3. Data Cleaning

**Dataset information**
```python
print("Dataset 1 Information")
df1.info()

print("Dataset 2 Information")
df2.info()

print("Dataset 3 Information")
df3.info()
```
**Output (summary):**
- Dataset 1: 10000 entries, 4 columns, all `float64`, no null values.
- Dataset 2: 10 entries, 7 columns (`id`, `Target` are `int64`; the rest are strings), no null values.
- Dataset 3: 10 entries, 5 columns (`id` is `int64`; the rest are strings), no null values.

**Check the columns**
```python
print("Dataset 1 - Columns:")
print(df1.columns)

print("\nDataset 2 - Columns:")
print(df2.columns)

print("\nDataset 3 - Columns:")
print(df3.columns)
```

**Check for missing values**
```python
print("Dataset 1 Missing Values:")
print(df1.isnull().sum())

print("\nDataset 2 Missing Values:")
print(df2.isnull().sum())

print("\nDataset 3 Missing Values:")
print(df3.isnull().sum())
```
**Output:** every column in all three datasets shows `0` missing values, so no imputation was required.

**Identify categorical and numerical columns**
```python
print("DATASET 1")

categorical = df1.select_dtypes(include=['object', 'category']).columns
numerical = df1.select_dtypes(include=np.number).columns

print("Categorical Columns:", list(categorical))
print("Numerical Columns:", list(numerical))
```
**Output:**
```
DATASET 1
Categorical Columns: []
Numerical Columns: ['Moderate Positive Skew', 'Highly Positive Skew', 'Moderate Negative Skew', 'Highly Negative Skew']
```

---

## FEATURE ENCODING (Dataset 3)

### 4. Label Encoding
```python
from sklearn.preprocessing import LabelEncoder

df_encoded = df3.copy()

le = LabelEncoder()

for col in df_encoded.select_dtypes(include=['object']).columns:
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

print("After Label Encoding:")
display(df_encoded.head())
```
**Output:**

| | id | bin_1 | bin_2 | nom_0 | ord_2 |
|---|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 2 | 1 |
| 1 | 1 | 0 | 1 | 0 | 2 |
| 2 | 2 | 0 | 0 | 0 | 0 |
| 3 | 3 | 0 | 0 | 1 | 2 |
| 4 | 4 | 1 | 0 | 2 | 0 |

### 5. One Hot Encoding
```python
df_onehot = pd.get_dummies(df3, dtype=int)

print("After One-Hot Encoding:")
display(df_onehot.head())
```
**Output:**

| | id | bin_1_F | bin_1_T | bin_2_N | bin_2_Y | nom_0_Blue | nom_0_Green | nom_0_Red | ord_2_... |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 1 | 0 | 1 | 0 | 0 | 0 | 1 | ... |
| 1 | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 | ... |
| 2 | 2 | 1 | 0 | 1 | 0 | 1 | 0 | 0 | ... |
| 3 | 3 | 1 | 0 | 1 | 0 | 0 | 1 | 0 | ... |
| 4 | 4 | 0 | 1 | 1 | 0 | 0 | 0 | 1 | ... |

### 6. Ordinal Encoding
```python
df_ordinal = df3.copy()

for col in df_ordinal.select_dtypes(include=['object']).columns:
    oe = OrdinalEncoder()
    df_ordinal[[col]] = oe.fit_transform(df_ordinal[[col]])

print("After Ordinal Encoding:")
display(df_ordinal.head())
```
**Output:**

| | id | bin_1 | bin_2 | nom_0 | ord_2 |
|---|---|---|---|---|---|
| 0 | 0 | 0.0 | 0.0 | 2.0 | 1.0 |
| 1 | 1 | 0.0 | 1.0 | 0.0 | 2.0 |
| 2 | 2 | 0.0 | 0.0 | 0.0 | 0.0 |
| 3 | 3 | 0.0 | 0.0 | 1.0 | 2.0 |
| 4 | 4 | 1.0 | 0.0 | 2.0 | 0.0 |

> **Note:** `OrdinalEncoder` with default settings assigns integers in alphabetical order (e.g. Cold=0, Hot=1, Warm=2). To follow the true order (Cold < Warm < Hot), pass `categories=[['Cold', 'Warm', 'Hot']]`.

### 7. Binary Encoding
```python
%pip install category_encoders
```
```python
import category_encoders as ce

df_binary = df3.copy()

cat_cols = df_binary.select_dtypes(
    include=['object', 'category', 'string']
).columns.tolist()

if cat_cols:
    encoder = ce.BinaryEncoder(cols=cat_cols)
    df_binary = encoder.fit_transform(df_binary)
    print("Binary Encoding Applied Successfully!")
else:
    print("No categorical text columns found.")

display(df_binary.head())
```
**Output:**
```
Binary Encoding Applied Successfully!
```

| | id | bin_1_0 | bin_1_1 | bin_2_0 | bin_2_1 | nom_0_0 | nom_0_1 | ord_2_0 | ord_2_1 |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 |
| 1 | 1 | 0 | 1 | 1 | 0 | 1 | 0 | 1 | 0 |
| 2 | 2 | 0 | 1 | 0 | 1 | 1 | 0 | 1 | 1 |
| 3 | 3 | 0 | 1 | 0 | 1 | 1 | 1 | 1 | 0 |
| 4 | 4 | 1 | 0 | 0 | 1 | 0 | 1 | 1 | 1 |

---

## FEATURE SCALING AND TRANSFORMATION (Dataset 1)

### 8. Standardization
```python
from sklearn.preprocessing import StandardScaler

df_standard = df1.copy()

num_cols = df_standard.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

scaler = StandardScaler()
df_standard[num_cols] = scaler.fit_transform(df_standard[num_cols])

print("After Standardization:")
display(df_standard.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | -2.491292 | -1.649283 | 2.533425 | 1.627275 |
| 1 | -2.386969 | -1.613529 | 2.368234 | 1.617749 |
| 2 | -2.365829 | -1.611408 | 2.356007 | 1.615799 |
| 3 | -2.313414 | -1.593376 | 2.329911 | 1.612569 |
| 4 | -2.284210 | -1.587116 | 2.324311 | 1.602449 |

### 9. Min-Max Scaling
```python
from sklearn.preprocessing import MinMaxScaler

df_minmax = df1.copy()

num_cols = df_minmax.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

scaler = MinMaxScaler()
df_minmax[num_cols] = scaler.fit_transform(df_minmax[num_cols])

print("After Min-Max Scaling:")
display(df_minmax.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.000000 | 0.000000 | 1.000000 | 1.000000 |
| 1 | 0.013954 | 0.004441 | 0.980715 | 0.998897 |
| 2 | 0.016782 | 0.004704 | 0.979287 | 0.998671 |
| 3 | 0.023793 | 0.006944 | 0.976241 | 0.998297 |
| 4 | 0.027699 | 0.007721 | 0.975587 | 0.997125 |

### 10. Normalization
```python
from sklearn.preprocessing import Normalizer

df_normalized = df1.copy()

num_cols = df_normalized.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

scaler = Normalizer()
df_normalized[num_cols] = scaler.fit_transform(df_normalized[num_cols])

print("After Normalization:")
display(df_normalized.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.061280 | 0.197124 | 0.761289 | 0.614675 |
| 1 | 0.077070 | 0.205030 | 0.750451 | 0.623575 |
| 2 | 0.080159 | 0.205545 | 0.749592 | 0.624049 |
| 3 | 0.087762 | 0.208296 | 0.747327 | 0.624831 |
| 4 | 0.091992 | 0.209296 | 0.747179 | 0.624064 |

### 11. Log Transformation
```python
df_log = df1.copy()

num_cols = df_log.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

for col in num_cols:
    if (df_log[col].dropna() >= 0).all():
        df_log[col] = np.log1p(df_log[col])

print("After Log Transformation:")
display(df_log.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.641849 | 1.359713 | 11.180748 | 9.027485 |
| 1 | 0.748371 | 1.376846 | 10.842938 | 9.009762 |
| 2 | 0.768640 | 1.377853 | 10.817934 | 9.006134 |
| 3 | 0.817191 | 1.386375 | 10.764570 | 9.000125 |
| 4 | 0.843253 | 1.389317 | 10.753117 | 8.981296 |

### 12. Reciprocal Transformation
```python
df_reciprocal = df1.copy()

num_cols = df_reciprocal.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

for col in num_cols:
    if (df_reciprocal[col].dropna() != 0).all():
        df_reciprocal[col] = 1 / df_reciprocal[col]

print("After Reciprocal Transformation:")
display(df_reciprocal.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 1.111123 | 0.345414 | 0.089439 | 0.110773 |
| 1 | 0.898026 | 0.337566 | 0.092226 | 0.110991 |
| 2 | 0.864431 | 0.337112 | 0.092439 | 0.111035 |
| 3 | 0.791057 | 0.333297 | 0.092897 | 0.111110 |
| 4 | 0.755336 | 0.331993 | 0.092996 | 0.111343 |

### 13. Square Root Transformation
```python
df_sqrt = df1.copy()

num_cols = df_sqrt.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

for col in num_cols:
    if (df_sqrt[col].dropna() >= 0).all():
        df_sqrt[col] = np.sqrt(df_sqrt[col])

print("After Square Root Transformation:")
display(df_sqrt.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.948678 | 1.701492 | 11.180748 | 9.027485 |
| 1 | 1.055251 | 1.721158 | 10.842938 | 9.009762 |
| 2 | 1.075560 | 1.722317 | 10.817934 | 9.006134 |
| 3 | 1.124336 | 1.732144 | 10.764570 | 9.000125 |
| 4 | 1.150615 | 1.735543 | 10.753117 | 8.981296 |

### 14. Square Transformation
```python
df_square = df1.copy()

num_cols = df_square.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

df_square[num_cols] = df_square[num_cols] ** 2

print("After Square Transformation:")
display(df_square.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.809983 | 8.381452 | 125.009116 | 81.495480 |
| 1 | 1.240002 | 8.775724 | 117.569305 | 81.175811 |
| 2 | 1.338256 | 8.799396 | 117.027691 | 81.110452 |
| 3 | 1.598027 | 9.001942 | 115.875961 | 81.002257 |
| 4 | 1.752749 | 9.072800 | 115.629522 | 80.663680 |

### 15. Box-Cox Transformation
```python
from sklearn.preprocessing import PowerTransformer

df_boxcox = df1.copy()

num_cols = df_boxcox.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

for col in num_cols:
    values = df_boxcox[col].dropna()

    if (values > 0).all() and values.nunique() > 1:
        pt = PowerTransformer(method='box-cox', standardize=False)
        df_boxcox[[col]] = pt.fit_transform(df_boxcox[[col]])

print("After Box-Cox Transformation:")
display(df_boxcox.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | -0.103432 | 0.812909 | 11.180748 | 9.027485 |
| 1 | 0.109628 | 0.825921 | 10.842938 | 9.009762 |
| 2 | 0.149502 | 0.826679 | 10.817934 | 9.006134 |
| 3 | 0.244374 | 0.833058 | 10.764570 | 9.000125 |
| 4 | 0.294988 | 0.835247 | 10.753117 | 8.981296 |

### 16. Yeo-Johnson Transformation
```python
df_yeojohnson = df1.copy()

num_cols = df_yeojohnson.select_dtypes(include=np.number).columns
num_cols = num_cols.drop('id', errors='ignore')

for col in num_cols:
    values = df_yeojohnson[col].dropna()

    if values.nunique() > 1:
        pt = PowerTransformer(method='yeo-johnson', standardize=False)
        df_yeojohnson[[col]] = pt.fit_transform(df_yeojohnson[[col]])

print("After Yeo-Johnson Transformation:")
display(df_yeojohnson.head())
```
**Output:**

| | Moderate Positive Skew | Highly Positive Skew | Moderate Negative Skew | Highly Negative Skew |
|---|---|---|---|---|
| 0 | 0.690865 | 0.839656 | 29.137804 | 51.081495 |
| 1 | 0.815560 | 0.845576 | 27.885271 | 50.898049 |
| 2 | 0.839629 | 0.845921 | 27.793300 | 50.860538 |
| 3 | 0.897735 | 0.848834 | 27.597359 | 50.798440 |
| 4 | 0.929191 | 0.849835 | 27.555367 | 50.604092 |

---

## SAVING THE DATA TO FILES
```python
df_encoded.to_csv("Label_Encoded.csv", index=False)
df_onehot.to_csv("OneHot_Encoded.csv", index=False)
df_ordinal.to_csv("Ordinal_Encoded.csv", index=False)
df_binary.to_csv("Binary_Encoded.csv", index=False)

df_standard.to_csv("Standardized.csv", index=False)
df_minmax.to_csv("MinMax_Scaled.csv", index=False)
df_normalized.to_csv("Normalized.csv", index=False)

df_log.to_csv("Log_Transformed.csv", index=False)
df_reciprocal.to_csv("Reciprocal_Transformed.csv", index=False)
df_sqrt.to_csv("SquareRoot_Transformed.csv", index=False)
df_square.to_csv("Square_Transformed.csv", index=False)

df_boxcox.to_csv("BoxCox_Transformed.csv", index=False)
df_yeojohnson.to_csv("YeoJohnson_Transformed.csv", index=False)

print("All processed datasets saved successfully!")
```
**Output:**
```
All processed datasets saved successfully!
```

**Verify the saved files**
```python
import os

files = [
    "Label_Encoded.csv", "OneHot_Encoded.csv", "Ordinal_Encoded.csv", "Binary_Encoded.csv",
    "Standardized.csv", "MinMax_Scaled.csv", "Normalized.csv",
    "Log_Transformed.csv", "Reciprocal_Transformed.csv", "SquareRoot_Transformed.csv",
    "Square_Transformed.csv", "BoxCox_Transformed.csv", "YeoJohnson_Transformed.csv"
]

for file in files:
    if os.path.exists(file):
        print(file, "- Saved Successfully")
    else:
        print(file, "- Not Found")
```
**Output:** all 13 files print `- Saved Successfully`.

| Category | Output File |
|---|---|
| Encoding | `Label_Encoded.csv`, `OneHot_Encoded.csv`, `Ordinal_Encoded.csv`, `Binary_Encoded.csv` |
| Scaling | `Standardized.csv`, `MinMax_Scaled.csv`, `Normalized.csv` |
| Function Transformation | `Log_Transformed.csv`, `Reciprocal_Transformed.csv`, `SquareRoot_Transformed.csv`, `Square_Transformed.csv` |
| Power Transformation | `BoxCox_Transformed.csv`, `YeoJohnson_Transformed.csv` |

---

[FET.ipynb - JupyterLab.pdf](https://github.com/user-attachments/files/35612897/FET.ipynb.-.JupyterLab.pdf)


## SUMMARY

**Summary of Experiment 3: Feature Encoding and Transformation**

**Aim:** To read the given data, clean it, apply feature encoding and transformation, and save the processed data to files.

**Data and cleaning:** Three datasets were used. Dataset 1 has 10,000 rows of numerical data with different skewness. Datasets 2 and 3 are small categorical datasets of 10 rows each. All were checked using `info()` and `isnull().sum()`, and no missing values were found.

**Feature encoding (on the categorical dataset):**
- **Label Encoding** gives each category an integer value.
- **One-Hot Encoding** creates a separate 0/1 column for each category.
- **Ordinal Encoding** maps categories to ordered integers.
- **Binary Encoding** converts category codes into binary digits, using fewer columns than one-hot.

**Scaling and transformation (on the numerical dataset):**
- **Scaling:** Standardization, Min-Max Scaling, and Normalization.
- **Function transformations:** Log, Reciprocal, Square Root, and Square.
- **Power transformations:** Box-Cox and Yeo-Johnson.

**Observation:** Log, Square Root, and Box-Cox did not change the negative-skew columns, because the code only applies them when all values are non-negative (or positive).

**Output:** 13 processed CSV files were saved and verified.

**Result:** The categorical data was converted to numerical form and the skewed data was scaled and transformed, making it suitable for machine learning models.


## RESULT
The given data was read and cleaned (no missing values were found in any of the three datasets). Feature Encoding (Label, One-Hot, Ordinal and Binary Encoding) was applied to the categorical data, and Feature Scaling and Transformation (Standardization, Min-Max, Normalization, Log, Reciprocal, Square Root, Square, Box-Cox and Yeo-Johnson) was applied to the skewed numerical data. All 13 processed datasets were saved as CSV files successfully.
