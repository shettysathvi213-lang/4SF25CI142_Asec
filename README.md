# 4SF25CI142_Asec
# Milestone-2: Exploratory Data Analysis (EDA) & Feature Engineering — Google Play Store Apps

## Project Overview
This project performs end-to-end **Data Cleaning**, **Exploratory Data Analysis (EDA)**, and **Feature Engineering** on the **Google Play Store Apps** dataset (`googleplaystore.csv`). The goal is to transform raw, noisy marketplace listings into an analysis-ready dataset, uncover statistically supported insights about app ratings, installs, monetization, and update recency, and engineer 20 domain-relevant, leakage-free features for downstream analytics or machine learning.

## Dataset Source
- **Dataset:** Google Play Store Apps (`googleplaystore.csv`)
- **Source URL:** https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv
- **Domain:** Mobile Application Marketplace & Consumer Software Analytics
- **Raw Dimensions:** 10,841 rows × 13 columns (8.263 MB in memory)
- **Snapshot Range:** App updates spanning May 21, 2010 to August 8, 2018

## Objectives
1. Load and inspect the raw Play Store dataset (schema, dimensions, memory footprint, and sample records).
2. Audit and resolve data quality issues: missing values, corrupted/shifted rows, exact and near-duplicate app listings, string-encoded numerical columns, and extreme outliers.
3. Perform univariate, bivariate, and multivariate EDA with statistical testing and visualizations to document 12 data-backed insights.
4. Engineer 20 meaningful features across temporal, mathematical, categorical, binned, group-aggregation, and App Store Optimization (ASO) families while enforcing data leakage safeguards.
5. Validate all transformations, document assumptions and limitations, and export the final processed dataset.

## Repository Structure
```text
.
├── PlayStore_EDA_Feature_Engineering.ipynb   # Complete executed notebook (Tasks 1–5)
├── googleplaystore.csv                       # Original raw dataset
├── googleplaystore_cleaned_featured.csv      # Cleaned & feature-engineered dataset
└── README.md                                 # Project documentation
```

## Methodology & Transformation Summary

| Stage | Rows | Columns | Missing Values | Duplicate Apps | Memory (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Raw Dataset | 10,841 | 13 | 1,487 | 1,181 | 8.263 |
| Cleaned Dataset | 9,659 | 15 | 0 | 0 | 4.834 |
| Final Engineered Dataset | 9,659 | 35 | 0 | 0 | 8.135 |

### Key Cleaning Steps
- **Corrupted Record Removal:** Dropped row `10472` (*Life Made WI-Fi Touchscreen Photo Frame*), where a missing `Category` shifted columns left (`Rating = 19.0`, `Category = '1.9'`).
- **Deduplication:** Sorted by `Reviews` and `Installs` descending and deduplicated by `App` (`keep='first'`), removing 1,181 duplicate rows (483 exact + 698 stale snapshots) while retaining the most complete record for all **9,659 unique apps**.
- **Type Parsing:** Converted `Reviews` and `Installs` to `int64`, `Price` to `float64`, `Size` (`M`/`k`) to `Size_MB`, and `Last Updated` to `datetime64[ns]`.
- **Missing Value Handling:** Imputed 1 missing `Type` as `'Free'` (`Price = 0`), imputed `Rating` (1,463 nulls) and `Size_MB` (1,228 `'Varies with device'` entries) using category medians while preserving `Rating_Was_Missing` and `Size_Varies_With_Device` indicator flags, and filled minor nulls in `Current Ver` (8) and `Android Ver` (2).
- **Outlier Treatment:** Audited via IQR and Z-score; retained genuine market leaders (1B+ installs) and 23 novelty luxury apps (`Price > $50`, up to `$400.00`), handling skew via log transforms and explicit tier binning.

## Key EDA Findings
1. **Free-First Ecosystem:** 92.2% of unique apps (8,905) are Free; only 7.8% (754) are Paid.
2. **Left-Skewed Ratings:** Observed ratings (n = 8,196) have a median of 4.30 and mean of 4.173 (skewness = -1.745).
3. **Category Concentration:** `FAMILY` (1,874), `GAME` (946), and `TOOLS` (829) account for 37.8% of unique apps; the top 5 categories make up 46.2%.
4. **Listings vs. Installs:** `GAME` (13.46B installs) and `COMMUNICATION` (11.04B installs across just 315 apps) lead total install volume.
5. **Paid Apps Rate Higher:** Paid apps earn a statistically higher observed rating (mean 4.262, median 4.40) than Free apps (mean 4.166, median 4.30; Mann-Whitney $U = 2{,}647{,}794,\ p = 8.11 \times 10^{-11}$).
6. **Reviews–Installs Power Law:** `log1p(Installs)` and `log1p(Reviews)` are strongly correlated ($r = 0.9588$).
7. **Update Recency Advantage:** 65.1% of apps (6,287) were updated in 2018, averaging a 4.234 rating and 100,000 median installs versus 10,000 median installs for apps last updated in 2013–2017.
8. **Novelty Pricing Outliers:** 23 apps priced above `$50` (including *"I'm Rich"* variants up to `$400.00`) heavily skew raw price statistics (skewness = 22.53).
9. **Price vs. Quality:** Among standard paid apps (`<= $50`), higher price shows no meaningful positive correlation with user rating.
10. **Category Monetization Differences:** `PERSONALIZATION` (21.5% paid), `MEDICAL` (20.8% paid), and `BOOKS_AND_REFERENCE` (12.6% paid) have the highest share of paid listings.
11. **Category Rating Spread:** `EVENTS` (4.455) and `BOOKS_AND_REFERENCE` (4.382) average the highest ratings, while `DATING` (4.006) and `MAPS_AND_NAVIGATION` (4.053) rank lowest.
12. **Audience & App Size:** 81.8% of apps (7,903) are rated `Everyone`, median app size is 11.0 MB, and 12.7% use dynamic APK sizing (`Varies with device`).

## Engineered Features (20 Features)

| Category | Feature Name | Logic / Purpose |
| :--- | :--- | :--- |
| **Date & Time** | `Last_Updated_Year` | Year of latest update; captures release cohort |
| **Date & Time** | `Last_Updated_Month` | Month of latest update; captures seasonal release cycles |
| **Date & Time** | `Days_Since_Last_Update` | Days elapsed relative to dataset snapshot (`2018-08-08`), avoiding look-ahead leakage |
| **Date & Time** | `Is_Recently_Updated` | Binary flag (`1` if updated within 180 days of snapshot) |
| **Mathematical** | `Log_Installs` | `log1p(Installs)` to normalize 9-order-of-magnitude skew |
| **Mathematical** | `Log_Reviews` | `log1p(Reviews)` to normalize heavy right-skew |
| **Mathematical** | `Review_To_Install_Ratio` | `Reviews / (Installs + 1)` capped at 1.0; measures user feedback engagement |
| **Mathematical** | `Estimated_Min_Revenue_USD` | `Price * Installs`; conservative floor for upfront paid gross revenue |
| **Categorical / Parsed** | `Is_Paid` | Binary monetization indicator (`1` = Paid, `0` = Free) |
| **Categorical / Parsed** | `Primary_Genre` | First genre extracted from semicolon-delimited `Genres` |
| **Categorical / Parsed** | `Genre_Count` | Count of genres assigned to an app (multi-genre complexity) |
| **Categorical / Parsed** | `Min_Android_Major_Ver` | Numeric minimum Android OS version parsed from `Android Ver` |
| **Binning** | `Price_Tier` | 5 pricing brackets from `Free` to `Luxury/Novelty (>$50)` |
| **Binning** | `Install_Tier` | 5 reach tiers from `Micro (<1K)` to `Mega (100M+)` |
| **Binning** | `Rating_Tier` | 4 quality bands from `Low (<=3.5)` to `Excellent (>4.5)` |
| **Aggregation** | `Category_App_Count` | Total unique apps in the same category (market competition) |
| **Aggregation** | `Category_Median_Installs` | Median installs within the app's category (benchmark reach) |
| **Aggregation** | `Installs_Relative_To_Category` | Ratio of app installs to its category median (relative dominance) |
| **Domain / ASO** | `App_Name_Length` | Character length of app title (App Store Optimization signal) |
| **Domain / ASO** | `Engagement_Quality_Score` | Composite score weighting `Rating` by normalized `Log_Reviews` |

*Note on Data Leakage:* In supervised modeling predicting `Rating`, exclude target-derived features (`Rating_Tier`, `Engagement_Quality_Score`, `Rating_Was_Missing`) and fit category-level imputations and aggregations strictly on the training split.

## Assumptions & Limitations
- **2018 Static Snapshot:** Metrics reflect Play Store data up to August 8, 2018.
- **Lower-Bound Install Brackets:** Installs are reported in stepped brackets (`10,000+`, `1,000,000+`), making `Estimated_Min_Revenue_USD` a conservative lower bound.
- **Unobserved Monetization:** In-app purchases (IAP), subscriptions, and ad revenue are not captured in `Price`.
- **Imputed Values:** Category-median imputation was applied to missing ratings and `'Varies with device'` sizes; filter on `Rating_Was_Missing == 0` when analyzing strictly observed ratings.

## Instructions to Run

### 1. Prerequisites
Install Python 3.9+ and the required libraries:
```bash
pip install pandas numpy matplotlib seaborn scipy jupyter
```

### 2. Run the Notebook
Keep `PlayStore_EDA_Feature_Engineering.ipynb` and `googleplaystore.csv` in the same directory, then launch Jupyter:
```bash
jupyter notebook PlayStore_EDA_Feature_Engineering.ipynb
```
Click **Kernel → Restart & Run All** to reproduce all cleaning steps, statistical tests, visualizations, and regenerate `googleplaystore_cleaned_featured.csv`.

