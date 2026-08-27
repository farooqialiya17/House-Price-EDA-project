# House Price EDA and Data Cleaning
# Beginner-friendly project based only on the given problem statement.

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

INPUT_FILE = "02_house_price.csv"
OUTPUT_FILE = "outputs/cleaned_house_price.csv"


# ---------------------------------------------------------
# 1. Load the dataset
# ---------------------------------------------------------
df = pd.read_csv(INPUT_FILE)

print("\nDATASET SHAPE")
print(df.shape)

print("\nCOLUMNS")
print(df.columns.tolist())

print("\nFIRST 5 ROWS")
print(df.head())

print("\nDATA TYPES")
print(df.dtypes)

print("\nBASIC STATISTICS")
print(df.describe())


# ---------------------------------------------------------
# 2. Find missing values and duplicate rows
# ---------------------------------------------------------
print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nDUPLICATE ROWS")
print(df.duplicated().sum())


# ---------------------------------------------------------
# 3. Identify impossible / invalid values
# ---------------------------------------------------------
invalid_area = df["area_sqft"] <= 0
invalid_bedrooms = ~df["bedrooms"].between(1, 5)
invalid_price = df["price_lakh"] <= 0

print("\nINVALID AREA ROWS (area_sqft <= 0)")
print(invalid_area.sum())

print("\nINVALID BEDROOM ROWS (bedrooms outside 1 to 5)")
print(invalid_bedrooms.sum())

print("\nINVALID PRICE ROWS (price_lakh <= 0)")
print(invalid_price.sum())


# ---------------------------------------------------------
# 4. Find price outliers using the IQR method
# ---------------------------------------------------------
q1 = df["price_lakh"].quantile(0.25)
q3 = df["price_lakh"].quantile(0.75)
iqr = q3 - q1

lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

price_outliers = df[
    (df["price_lakh"] < lower_bound) |
    (df["price_lakh"] > upper_bound)
]

print("\nPRICE OUTLIER CHECK")
print("Q1:", q1)
print("Q3:", q3)
print("IQR:", iqr)
print("Lower bound:", lower_bound)
print("Upper bound:", upper_bound)
print("Number of price outliers:", len(price_outliers))
print(price_outliers)


# ---------------------------------------------------------
# 5. Plot area and price distributions
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.hist(df["area_sqft"].dropna(), bins=30, edgecolor="black")
plt.title("Area Distribution")
plt.xlabel("Area (sqft)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/area_distribution.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.hist(df["price_lakh"].dropna(), bins=30, edgecolor="black")
plt.title("Price Distribution")
plt.xlabel("Price (Lakh)")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig("outputs/price_distribution.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.boxplot(df["price_lakh"].dropna(), vert=True)
plt.title("Price Outlier Check")
plt.ylabel("Price (Lakh)")
plt.tight_layout()
plt.savefig("outputs/price_outliers_boxplot.png")
plt.show()


# ---------------------------------------------------------
# 6. Analyze relationships
# ---------------------------------------------------------
plt.figure(figsize=(7, 5))
plt.scatter(df["area_sqft"], df["price_lakh"], alpha=0.7)
plt.title("Area vs Price")
plt.xlabel("Area (sqft)")
plt.ylabel("Price (Lakh)")
plt.tight_layout()
plt.savefig("outputs/area_vs_price.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(df["bedrooms"], df["price_lakh"], alpha=0.7)
plt.title("Bedrooms vs Price")
plt.xlabel("Bedrooms")
plt.ylabel("Price (Lakh)")
plt.tight_layout()
plt.savefig("outputs/bedrooms_vs_price.png")
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(df["age_years"], df["price_lakh"], alpha=0.7)
plt.title("Age vs Price")
plt.xlabel("Age (Years)")
plt.ylabel("Price (Lakh)")
plt.tight_layout()
plt.savefig("outputs/age_vs_price.png")
plt.show()


# ---------------------------------------------------------
# 7. Correlation heatmap
# ---------------------------------------------------------
correlation = df.corr(numeric_only=True)

plt.figure(figsize=(8, 6))
plt.imshow(correlation, cmap="coolwarm", aspect="auto")
plt.colorbar(label="Correlation")

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45,
    ha="right"
)
plt.yticks(range(len(correlation.columns)), correlation.columns)

# Show correlation numbers inside the heatmap
for i in range(len(correlation.columns)):
    for j in range(len(correlation.columns)):
        plt.text(j, i, f"{correlation.iloc[i, j]:.2f}",
                 ha="center", va="center")

plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("outputs/correlation_heatmap.png")
plt.show()


# ---------------------------------------------------------
# 8. Clean the data
# ---------------------------------------------------------

# Remove duplicate rows
cleaned = df.drop_duplicates().copy()

# Replace invalid values with NaN
cleaned.loc[cleaned["area_sqft"] <= 0, "area_sqft"] = np.nan
cleaned.loc[~cleaned["bedrooms"].between(1, 5), "bedrooms"] = np.nan
cleaned.loc[cleaned["price_lakh"] <= 0, "price_lakh"] = np.nan

# Fill missing numerical values using the median
median_values = cleaned.median(numeric_only=True)
cleaned = cleaned.fillna(median_values)

print("\nMEDIAN VALUES USED FOR MISSING DATA")
print(median_values)

print("\nMISSING VALUES AFTER CLEANING")
print(cleaned.isnull().sum())


# ---------------------------------------------------------
# 9. Create price_per_sqft
# ---------------------------------------------------------
# price_lakh -> rupees, then divide by area
cleaned["price_per_sqft"] = (
    cleaned["price_lakh"] * 100000
) / cleaned["area_sqft"]


# ---------------------------------------------------------
# 10. Create one additional meaningful feature
# ---------------------------------------------------------
# Average area available per bedroom
cleaned["area_per_bedroom"] = (
    cleaned["area_sqft"] / cleaned["bedrooms"]
)


# ---------------------------------------------------------
# 11. Save the cleaned dataset
# ---------------------------------------------------------
cleaned.to_csv(OUTPUT_FILE, index=False)

print("\nCLEANED DATASET SHAPE")
print(cleaned.shape)

print("\nFINAL DATASET PREVIEW")
print(cleaned.head())

print("\nFINAL COLUMNS")
print(cleaned.columns.tolist())


# ---------------------------------------------------------
# 12. Separate X and y
# ---------------------------------------------------------
# Target = price_lakh
y = cleaned["price_lakh"]

# Input features = original predictor columns + area_per_bedroom.
# price_per_sqft is not used as an input feature because it is
# calculated directly from the target price_lakh.
X = cleaned[
    [
        "area_sqft",
        "bedrooms",
        "age_years",
        "distance_city_km",
        "area_per_bedroom"
    ]
]

print("\nX SHAPE")
print(X.shape)

print("\ny SHAPE")
print(y.shape)

print("\nX COLUMNS")
print(X.columns.tolist())

print("\nTARGET COLUMN")
print(y.name)
