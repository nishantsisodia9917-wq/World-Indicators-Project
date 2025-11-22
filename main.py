import pandas as pd
import numpy as np
import statsmodels.api as sm

# ---------- Helper functions ----------
def find_column(df, candidates):
    cols_lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
    for cand in candidates:
        if cand:
            for col in df.columns:
                if cand.lower() in col.lower():
                    return col
    return None

def safe_numeric(series):
    return pd.to_numeric(series, errors='coerce')

# ---------- Load CSV ----------
df = pd.read_csv("World Indicators.csv")
print("Loaded dataframe with shape:", df.shape)
print("Columns found:", df.columns.tolist())

# ---------- Detect needed columns ----------
country_col   = find_column(df, ["Country", "Country Name", "name"])
year_col      = find_column(df, ["Year"])
population_col = find_column(df, ["Population", "Pop"])
continent_col = find_column(df, ["Continent", "Region"])

le_female_col = find_column(df, ["Life Expectancy Female", "Life Expectancy (Female)", "LE Female"])
birth_rate_col = find_column(df, ["Birth Rate", "Crude Birth Rate"])
gdp_col = find_column(df, ["GDP", "GDP (current US$)", "GDP US$"])
health_exp_col = find_column(df, ["Health Exp % GDP", "Health Expenditure (% of GDP)"])
infant_mort_col = find_column(df, ["Infant Mortality", "Infant Mortality Rate"])
le_male_col = find_column(df, ["Life Expectancy Male", "LE Male"])

print("\nDetected columns:")
print(" country:", country_col)
print(" year:", year_col)
print(" population:", population_col)
print(" continent:", continent_col)
print(" le_female:", le_female_col)
print(" birth_rate:", birth_rate_col)
print(" gdp:", gdp_col)
print(" health_exp:", health_exp_col)
print(" infant_mort:", infant_mort_col)
print(" le_male:", le_male_col)

# ---------- Validate essential ----------
required = [country_col, year_col, population_col]
if any(x is None for x in required):
    raise ValueError("Missing required columns for US population model.")

# ---------- US Model ----------
us_mask = df[country_col].astype(str).str.contains("United States|USA|America", case=False, regex=True)
us_df = df[us_mask].copy()

if us_df.empty:
    raise ValueError("No USA rows detected in dataset.")

us_df[year_col] = safe_numeric(us_df[year_col])
us_df[population_col] = safe_numeric(us_df[population_col])
us_df = us_df.dropna(subset=[year_col, population_col])

X_us = sm.add_constant(us_df[year_col])
y_us = us_df[population_col]

model_us = sm.OLS(y_us, X_us).fit()
print("\nUS Model Summary:")
print(model_us.summary())

# Predict population
year_to_predict = 2015
pred_2015 = model_us.predict([1, year_to_predict])[0]
print(f"\nPredicted US population in {year_to_predict}: {pred_2015:,}")

# ---------- Europe section ----------
predictor_columns = {
    "birth": birth_rate_col,
    "gdp": gdp_col,
    "health": health_exp_col,
    "infant": infant_mort_col,
    "le_male": le_male_col
}

missing = [k for k,v in predictor_columns.items() if v is None]
if missing:
    raise ValueError("Missing predictor columns: " + ", ".join(missing))

if continent_col:
    europe_df = df[df[continent_col].astype(str).str.contains("Europe", case=False)]
else:
    europe_df = df.copy()

for col in predictor_columns.values():
    europe_df[col] = safe_numeric(europe_df[col])
europe_df[le_female_col] = safe_numeric(europe_df[le_female_col])

europe_df = europe_df.dropna(
    subset=[le_female_col] + list(predictor_columns.values())
)

if europe_df.empty:
    raise ValueError("Europe dataset empty after cleaning.")

# Backward elimination
current_preds = list(predictor_columns.values())

def build(df_local, preds):
    X = sm.add_constant(df_local[preds])
    y = df_local[le_female_col]
    return sm.OLS(y, X).fit()

print("\nRunning backward elimination...")
while True:
    model = build(europe_df, current_preds)
    pvals = model.pvalues.drop("const")
    if pvals.max() > 0.05:
        drop = pvals.idxmax()
        print(" Dropping:", drop, "p =", pvals.max())
        current_preds.remove(drop)
    else:
        break

final_model = build(europe_df, current_preds)
print("\nFinal predictors:", current_preds)
print(final_model.summary())

# Example prediction
example_row = {c: europe_df[c].mean() for c in current_preds}
pred_val = final_model.predict([ [1] + list(example_row.values()) ])[0]
print("\nPredicted example LE Female:", round(pred_val, 2))
