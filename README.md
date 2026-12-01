# Intelligent Air Route Optimisation for UK Domestic Aviation

![Python](https://img.shields.io/badge/python-3.x-blue)
![Models](https://img.shields.io/badge/models-XGBoost%20%7C%20SARIMAX%20%7C%20LSTM%20%7C%20Seasonal--Na%C3%AFve-orange)
![Data](https://img.shields.io/badge/data-UK%20CAA%202015--2025-lightgrey)
[![IEEE Xplore](https://img.shields.io/badge/IEEE%20Xplore-11647994-00629B)](https://ieeexplore.ieee.org/abstract/document/11647994)
![License](https://img.shields.io/badge/license-MIT-green)

> Machine learning forecasts of passenger demand and load factor on UK domestic air routes, turned into transparent capacity recommendations (increase, maintain, reduce) and a Public Service Obligation (PSO) candidate score. XGBoost cut RMSE by about 16% against a seasonal-naïve baseline.

**Published paper:** [Intelligent Air Route Optimisation for UK Domestic Aviation Through Machine Learning-Based Passenger Demand and Load Factor Analytics](https://ieeexplore.ieee.org/abstract/document/11647994) (IEEE Xplore)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Data Sources](#data-sources)
- [Methodology](#methodology)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
- [Key Insights](#key-insights)
- [From Forecast to Decision: Route Optimisation Framework](#from-forecast-to-decision-route-optimisation-framework)
- [PSO Eligibility Scoring](#pso-eligibility-scoring)
- [Conclusion](#conclusion)
- [Getting Started](#getting-started)
- [Repository Structure](#repository-structure)
- [Citation](#citation)
- [Authors](#authors)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Project Overview

**Background.** UK airports handled roughly 295 million terminal passengers in 2024, almost matching the pre-pandemic record of about 300 million in 2019. Domestic services matter for regional connectivity, but the market is short-haul, strongly seasonal, exposed to rail competition and shaped by Public Service Obligation (PSO) policy. When forecasts are poor, airlines end up with too much capacity (empty seats, revenue loss) or too little (spilled demand). Integrated forecasting and planning studies for the post-COVID UK domestic network are scarce.

**What this project does**

- Forecasts **monthly passenger demand** and **load factor (LF)** on UK domestic routes.
- Benchmarks four approaches: **Seasonal-Naïve** (baseline), **SARIMAX** (statistical), **XGBoost** (tree boosting) and **LSTM** (sequence model).
- Translates forecasts into a **staged, rule-based capacity decision framework** for airlines (increase, maintain or reduce frequency and gauge).
- Adds a transparent **PSO eligibility score** that ranks routes for regional-connectivity policy review.

**Who it is for.** Airline network and revenue planners, airports, and transport policymakers working on regional connectivity and PSO decisions.

**Tech stack.** Python, pandas, NumPy, scikit-learn, XGBoost, statsmodels (SARIMAX), a deep learning library for the LSTM, Matplotlib / seaborn.

<img width="817" height="477" alt="2025-10-18 15 52 28" src="https://github.com/user-attachments/assets/7cfd2265-7549-4a64-8c46-56f4914d05a3" />

*Terminal passengers at UK airports, 2015–2025. The 2025 figure is a partial year.*

---

## Objectives

**Aim:** develop and evaluate ML models that predict passenger demand and load factor on UK domestic air routes to support data-driven route optimisation, resource management and policy.

1. Identify temporal, spatial and seasonal patterns in passenger demand across major and minor airports.
2. Analyse historical trends and structural shifts, including COVID-19.
3. Develop and compare demand forecasting models against statistical baselines.
4. Design an ML framework for demand- and connectivity-based route recommendations.
5. Propose strategies for airline resource allocation (aircraft deployment, scheduling, crew planning).
6. Identify critical routes for regional access and PSO eligibility to support policy and government intervention.

---

## Data Sources

| Dataset | Source | Used for |
|---|---|---|
| **Domestic route passenger statistics** (monthly) | [UK Civil Aviation Authority, UK airport data 2025](https://www.caa.co.uk/data-and-analysis/uk-aviation-market/airports/uk-airport-data/uk-airport-data-2025/) | Route-level passenger demand |
| **Load factor statistics** | [UK CAA, latest quarterly statistics](https://www.caa.co.uk/data-and-analysis/uk-aviation-market/airports/uk-airport-data/latest-quarterly-statistics/) | Load factor proxy |
| **Airport reference data** | [OurAirports](https://ourairports.com/data/) | ICAO codes, airport locations, route distance |

**Coverage:** 2015–2025, monthly, UK domestic routes. The data were accessed in October 2025. All sources are public and anonymised, and no personal data are processed.

**Two sample sizes**

| Purpose | Routes | Why |
|---|---|---|
| **Model evaluation** | 125 | A core, stable network with reliable history, suited to rigorous model comparison |
| **Operational forecasts and capacity recommendations** | 753 | All routes in the cleaned dataset, including seasonal, intermittent and newly launched routes |

**Cleaning and integration**

- Airport name standardisation and text normalisation, removal of redundant suffixes and resolution of naming aliases.
- Integration of route, load factor and airport reference data into one time-series panel.

**Engineered features**

| Group | Features |
|---|---|
| Lagged demand | Lags of 1, 3, 6 and 12 months to capture autoregressive structure |
| Cyclical encoding | Sine and cosine transforms of month of year to preserve seasonality |
| Disruption flags | Binary indicators for the COVID-19 shock and recovery periods |
| Spatial | Origin–destination distance (`distance_km`) and island-connectivity flags |

**Limitations of the data.** Load factor is a *proxy* built from bucket midpoints and throughput scaling, because flight-level seat data were not available. It may be biased on atypical routes.

---

## Methodology

### 1. Validation design

| Item | Setting |
|---|---|
| Training | Data through 2023 |
| Hold-out test | 2024 (the most recent 12 months per route, forecast horizon H = 12) |
| Minimum history | At least *N*<sub>min</sub> months per route |
| Cross-validation | k-fold CV for routes with enough history, as a robustness check |
| Tuning | Grid search with early stopping to limit overfitting |
| Uncertainty | Block bootstrap over holdout months for confidence intervals |

### 2. Models

| Model | Role |
|---|---|
| **Seasonal-Naïve** | Baseline: repeats the value from the same month of the previous year |
| **SARIMAX** | Statistical model with exogenous disruption indicators |
| **XGBoost** | Gradient-boosted trees on lagged, cyclical, disruption and spatial features |
| **LSTM** | Recurrent neural network for sequence modelling |

### 3. Joint modelling of demand and load factor

Passenger demand ($y_{r,t}$) and load factor ($l_{r,t}$) are modelled together so that forecasts are *capacity-aware*: the outputs answer both "how many passengers will fly?" and "what utilisation does that imply?".

---

## Evaluation Metrics

For route *r* over a holdout horizon of *H* = 12 months, with actual $y_{r,t}$ and forecast $\hat{y}_{r,t}$:

$$
\text{RMSE} = \sqrt{\frac{1}{H}\sum_{t=1}^{H}\left(y_{r,t}-\hat{y}_{r,t}\right)^2}
\qquad
\text{MAPE} = \frac{100}{H}\sum_{t=1}^{H}\left|\frac{y_{r,t}-\hat{y}_{r,t}}{y_{r,t}}\right|
$$

| Aggregation | Meaning |
|---|---|
| **Macro / unweighted (median route)** | Every route counts equally, so it reflects the typical route |
| **Micro / passenger-weighted** | Large routes count more, so it reflects network-level impact |

Reporting both matters because high-volume routes behave differently from the long tail of thin regional routes. MAE is also used to assess the load factor model.

---

## Results

### Which model wins most often? (125 evaluation routes)

| Model | Routes where best | Share |
|---|---|---|
| **XGBoost** | **78** | **62.4%** |
| Seasonal-Naïve | 35 | 28.0% |
| SARIMAX | 12 | 9.6% |
| LSTM | 0 | 0.0% |

### XGBoost vs. Seasonal-Naïve baseline

**RMSE (passengers)**

| Scope | Baseline | XGBoost | Reduction | Reduction % |
|---|---|---|---|---|
| Unweighted (median route) | 1,732.53 | 1,462.54 | 269.98 | **15.58%** |
| Passenger-weighted | 7,906.68 | 6,604.99 | 1,301.69 | **16.46%** |

**MAPE**

| Scope | Baseline | XGBoost | Reduction (pp) | Reduction % |
|---|---|---|---|---|
| Unweighted (median route) | 14.97% | 12.29% | 2.68 | **17.89%** |
| Passenger-weighted | 21.21% | 20.35% | 0.86 | **4.07%** |

### Load factor prediction (holdout, median across routes)

| Metric | Value |
|---|---|
| MAE | ≈ 0.0875 |
| RMSE | ≈ 0.108 |
| MAPE | ≈ 11.30% |

Route-month load factors cluster in the **0.70–0.90** range, consistent with typical airline operating targets, with a tail of persistently low-utilisation services.

### Capacity recommendations (12-month forecasts, 753 routes)

| Recommendation | Routes |
|---|---|
| Increase frequency / upgauge | 285 |
| Maintain / monitor | 255 |
| Reduce frequency / downgauge | 213 |

---

## Key Insights

1. **Demand is strongly seasonal.** Summer peaks and winter troughs are clear across 2015–2025. Monthly demand peaked in August 2018 (4,352,795 passengers) and collapsed to a trough of 32,712 in April 2020, about a 99% fall. Recovery is real but more volatile than before the pandemic.
2. **The network is hub-and-spoke and highly concentrated.** Demand is dominated by connections to London. Edinburgh–Heathrow, Glasgow–Heathrow and Belfast City–Heathrow are among the highest-volume pairs, with a long tail of thin regional and island lifeline routes.
3. **Distance matters.** Geographic constraints shape demand in non-linear ways, which supports including route distance as a regressor.
4. **Gradient boosting is the best default, not the best everywhere.** XGBoost wins on about six in ten routes and gives the largest gains on high-volume routes. A seasonal-naïve baseline is still best on roughly 28% of routes, and the LSTM never wins, probably because many routes are too sparse for a data-hungry model.
5. **Gains are larger on the median route than the weighted network for MAPE.** MAPE falls about 18% on the median route but only about 4% when weighted by passengers, so the biggest routes are the hardest to improve in percentage terms.
6. **Forecasts can drive decisions.** Turning forecasts into explicit rules gives planners recommendations they can read and audit.

<img width="934" height="480" alt="image" src="https://github.com/user-attachments/assets/989cc732-ef50-4623-8e33-558d4522b385" />


<img width="897" height="673" alt="image" src="https://github.com/user-attachments/assets/42adda80-5e68-415a-9caf-159d6e5a7440" />


---

## From Forecast to Decision: Route Optimisation Framework

A staged, rule-based, drop-down algorithm converts route-level forecasts into capacity actions.

<img width="650" height="1038" alt="image" src="https://github.com/user-attachments/assets/f84c71b7-b4f7-4ff0-bc02-b8dfd9b8c845" />


| Stage | What happens |
|---|---|
| **1. Forecast generation** | Inputs are historical route volumes, temporal features (seasonality, trend, disruption flags) and spatial features (distance, connectivity). Outputs are forecast demand $\hat{y}_{r,t+h}$ and predicted load factor $\widehat{LF}_{r,t+h}$ |
| **2. Demand change assessment** | $\Delta\text{Demand}_r = \frac{\hat{y}_{r,t+h}-y_{r,t}}{y_{r,t}}\times 100$. Growth if ≥ +15%, decline if ≤ −15%, otherwise stable |
| **3. Load factor evaluation** | High utilisation if $\widehat{LF}$ ≥ 85%, low if ≤ 60%, otherwise acceptable |
| **4. Integrated decision logic** | Applied sequentially per route (rules below) |
| **5. Operational outputs** | Schedule adjustment, fleet assignment, crew and slot planning |

**Decision rules**

| Action | Condition | Interpretation |
|---|---|---|
| **Increase frequency / upgauge** | ΔDemand ≥ +15% **and** LF ≥ 85% | Strong growth with high utilisation signals unmet demand |
| **Reduce frequency / downgauge** | ΔDemand ≤ −15% **or** LF ≤ 60% | Declining demand or persistent under-utilisation signals excess capacity |
| **Maintain / monitor** | Neither condition met | Demand and utilisation are within acceptable bounds |

**Strategic uses:** short-term (12-month) operational planning, identifying inefficient routes, medium-term network optimisation, input to PSO and regional assessment, reducing optimism bias in planning, and evidence for regional connectivity support.

---

## PSO Eligibility Scoring

A simple, transparent composite score ranks routes for policy dialogue. Each component is min-max scaled to [0, 1]:

$$
\text{PSO}_r = 0.35\,\bigl(1-\text{scale01}(\bar{y}_r)\bigr) + 0.30\,\mathbb{1}_{\{\text{island}\}} + 0.20\,\text{scale01}(\text{dist}_r) + 0.15\,\bigl(1-\text{scale01}(\Delta_r)\bigr)
$$

| Weight | Component | Rationale |
|---|---|---|
| 0.35 | Low demand | Thin routes are less commercially viable |
| 0.30 | Island route | Island communities depend on air links |
| 0.20 | Long distance | Limits surface-mode substitution |
| 0.15 | Weak post-COVID recovery | Signals ongoing commercial fragility |

<img width="897" height="673" alt="image" src="https://github.com/user-attachments/assets/df129f40-9fe6-4198-85f7-1a8f3271ca2b" />


The top 25 candidates are dominated by long-distance routes involving island or peripheral airports (for example Newquay–Sumburgh, London City–Sumburgh, Luton–Sumburgh and Southend–Stornoway), with composite scores close to 1.0.

> **Use as a screening tool only.** The score gives structured evidence for policy review. It does not replace statutory or political judgement, and ranked routes should be checked against actual service patterns before any use.

---

## Conclusion

**Summary.** Machine learning outperforms classical baselines for UK domestic demand forecasting. Across 125 evaluated routes, XGBoost was best on 78, and it cut RMSE by about 16% (and MAPE by about 4%) when weighted by passenger volume, and by about 16% RMSE and 18% MAPE on the median route. Extending to load factor links "how many passengers will fly" to "what capacity follows", and the decision framework and PSO score make the outputs usable by airlines and policymakers.

**Recommendations**

1. Use **XGBoost as the default route-level OD demand model**, with Seasonal-Naïve as a robust baseline and fallback.
2. Embed the increase / maintain / reduce framework in scheduling and fleet planning, and tune thresholds to airline strategy and available capacity.
3. Treat ranked PSO candidates as a quantitative screening input for policy review, not a substitute for judgement.

### Limitations

- **Load factor is a proxy**, derived from bucket midpoints and throughput scaling rather than actual seats, so it can be biased on atypical routes.
- **Accuracy was measured on 125 routes**, but recommendations cover 753. Sparse, seasonal and new routes are not covered by the accuracy figures.
- **Structural breaks** can degrade SARIMAX-type forecasts unless captured by exogenous indicators, and regime shifts may require re-estimation.
- **The LSTM is data hungry**, and on sparse or low-variance routes simpler models can dominate.
- **Decision thresholds** (±15% demand change, 85% / 60% load factor) are rule-based defaults and should be tuned.

### Future work

- Add richer exogenous data: rail service competitiveness, fares, GDP proxies and special events.
- Replace the LF proxy with comprehensive seat capacity data (aircraft type, seats offered) and model load factor directly as passengers divided by seats.

---

Core dependencies: `pandas`, `numpy`, `scikit-learn`, `xgboost`, `statsmodels`, a deep learning library for the LSTM (e.g. `tensorflow` or `torch`), `matplotlib`, `seaborn`, `jupyter`.

**Data:** download the CAA route and load factor tables and the OurAirports files (links in [Data Sources](#data-sources)) and place them in `data/raw/`.

**Run:**

## Repository Structure

> Suggested layout. Adjust to match your repository.

```
<repo-name>/
├── data/
│   ├── raw/              # CAA route, load factor and OurAirports files
│   └── processed/        # Cleaned route-month panel with engineered features
├── notebooks/            # EDA, model benchmarking, decision framework, PSO score
├── src/                  # Cleaning, features, models, evaluation, decision rules
├── images/               # Figures used in this README
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Citation

If you use this work, please cite the paper:

```
J. Ogunlola, C. Olalere, D. T. Aremu, B. Alao-Olatunji, O. Onabolu, and
O. V. Omolade, "Intelligent Air Route Optimisation for UK Domestic Aviation
Through Machine Learning-Based Passenger Demand and Load Factor Analytics,"
[Conference/Journal name], [Year]. [Online]. Available:
https://ieeexplore.ieee.org/abstract/document/11647994
```

```bibtex
@inproceedings{ogunlola_uk_route_optimisation,
  author    = {Ogunlola, John and Olalere, Christiana and Aremu, Dan Taiye and Alao-Olatunji, Blessing and Onabolu, Oluwakemi and Omolade, Opeyemi Victor},
  title     = {{Intelligent Air Route Optimisation for UK Domestic Aviation Through Machine Learning-Based Passenger Demand and Load Factor Analytics}},
  booktitle = {[Conference name]},
  year      = {[Year]},
  doi       = {[DOI]},
  url       = {https://ieeexplore.ieee.org/abstract/document/11647994}
}
```

---

## Authors

| Author | Affiliation | ORCID |
|---|---|---|
| John Ogunlola | Research and Doctoral College, University of Greater Manchester | [0009-0001-1546-1526](https://orcid.org/0009-0001-1546-1526) |
| Christiana Olalere | BPP University School of Technology, BPP University | [0009-0000-2687-568X](https://orcid.org/0009-0000-2687-568X) |
| Dan Taiye Aremu | School of Computing and Digital Media, London Metropolitan University | [0009-0000-9381-3083](https://orcid.org/0009-0000-9381-3083) |
| Blessing Alao-Olatunji | Research and Doctoral College, University of Greater Manchester | [0009-0005-5665-8164](https://orcid.org/0009-0005-5665-8164) |
| Oluwakemi Onabolu | Salford Business School, University of Salford | [0009-0001-1085-4240](https://orcid.org/0009-0001-1085-4240) |
| Opeyemi Victor Omolade | Research and Doctoral College, University of Greater Manchester | [0009-0007-6034-0778](https://orcid.org/0009-0007-6034-0778) |

**Contact:** open an issue on this repository, or email the lead author at johnogunlola@ieee.org.

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for details. The underlying CAA and OurAirports data are subject to their own terms of use.

---

## Acknowledgements

- UK Civil Aviation Authority for the route-level passenger and load factor statistics.
- OurAirports for open airport reference data.
- The XGBoost, scikit-learn, statsmodels and pandas communities.
