# House Price EDA Project

This project follows only the supplied Problem 2: House Price details.

## Files
- `02_house_price.csv` - original supplied dataset
- `House_Price_Analysis.ipynb` - beginner-friendly notebook
- `house_price_analysis.py` - runnable Python script
- `requirements.txt` - required Python packages
- `outputs/cleaned_house_price.csv` - cleaned dataset
- `outputs/*.png` - requested plots

## Run in VS Code
1. Open this folder in VS Code.
2. Install packages:
   `pip install -r requirements.txt`
3. Run:
   `python house_price_analysis.py`

The script performs only the requested EDA, cleaning, feature creation, and X/y separation. No prediction model is added.

## Dataset checks found
- Original rows: 1020
- Duplicate rows: 20
- Missing values: 10 in each predictor column; 0 in `price_lakh`
- Invalid `area_sqft <= 0`: 5
- Invalid `bedrooms` outside 1–5: 5 explicit invalid values (10 is the invalid value)
- Invalid `price_lakh <= 0`: 5
- Price IQR outlier rows: 5
- Rows after duplicate removal: 1000
- Missing values after cleaning: 0
