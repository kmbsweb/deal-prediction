# Deal Prediction

This repository contains a Next.js application for deal value prediction based on a log-linear regression model trained on licensing deal data.

## Statistical Analysis Summary

The model was trained using `python modeling_pls.py` with 78 samples out of 80.

Key regression results:

- Dependent variable: `Log_Value`
- Model: Ordinary Least Squares (OLS)
- R-squared: `0.539`
- Adjusted R-squared: `0.388`
- Number of observations: `78`
- F-statistic: `3.574` (p = `9.50e-05`)
- Intercept: `18.4028`
- Standard error of residuals: `0.9194`

Significant positive coefficients in this model include:

- `Licensee_Type_Global_Big_Pharma`: `0.9784` (p = 0.013)
- `Clinical_Stage_Phase1`: `2.6523` (p = 0.020)
- `Clinical_Stage_Phase1_or2`: `2.3974` (p = 0.000)
- `Clinical_Stage_Phase2`: `2.8173` (p = 0.003)
- `Clinical_Stage_Phase2_or3`: `1.8098` (p = 0.005)
- `Clinical_Stage_Platform_MultiStage`: `2.1746` (p = 0.001)
- `Clinical_Stage_Preclinical`: `1.6287` (p = 0.019)
- `Clinical_Stage_Preclinical_or_Phase1`: `1.7895` (p = 0.003)

Many category-level features have wide confidence intervals and are not statistically significant at the 5% level, but the model still uses them to calculate predicted deal values.

## Application

The app is implemented using:

- Next.js 14+ with App Router
- TypeScript
- Tailwind CSS
- Lucide React icons
- Recharts for the waterfall chart

The UI provides:

- Year slider (`Year_Since_2023`)
- Indication category selection
- Licensee type selection
- Clinical stage selection
- Predicted deal value with 95% interval
- Waterfall chart showing feature contributions
- Similar historical deals list

## Docker

Build and start using Docker Compose on port `3001`:

```bash
docker compose up -d
```

The service will be available at `http://localhost:3001`.
