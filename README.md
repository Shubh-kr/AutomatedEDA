# AutomatedEDA

Boosting EDA using powerful Python packages — demonstrated on a real-world car sales advertisement dataset.

## Overview

This project shows how to apply automated EDA tools (`ydata-profiling`, `sweetviz`, `autoviz`) alongside manual analysis to understand a dataset quickly and thoroughly. The dataset contains ~9,500 car sale advertisements from Ukraine with 10 features (price, mileage, engine type, brand/model, year, etc.).

## Dataset

| Column | Description |
|--------|-------------|
| `car` | Manufacturer brand |
| `price` | Seller's asking price (USD) |
| `body` | Body type (sedan, crossover, van, hatch, …) |
| `mileage` | Mileage in '000 km |
| `engV` | Engine volume in '000 cc |
| `engType` | Fuel type (Petrol, Diesel, Gas) |
| `registration` | Ukrainian registration (yes/no) |
| `year` | Production year (1953–2016) |
| `model` | Specific model name |
| `drive` | Drive type (front, rear, full) |

Source: private car sale advertisements collected in Ukraine.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

**Run the notebook:**
```bash
jupyter notebook eda_carsale_dataset.ipynb
```

**Use the pipeline directly in Python:**
```python
from eda_pipeline import load_data, preprocess, generate_profile_report

df = load_data()
df = preprocess(df)
generate_profile_report(df, "reports/my_report.html")
```

**Run tests:**
```bash
pytest tests/ -v
```

## Key Findings

- **Top brands:** Volkswagen and Mercedes-Benz dominate listings
- **Most expensive:** Bentley Mulsanne (~$547,800); cheapest: GAZ 21 (~$259)
- **Most common body:** Sedan; most common drive: front-wheel
- **Peak registrations:** 2008
- **Price drivers:** Year (positive) and mileage (negative) are most correlated with price
- **Petrol cars** show the strongest price appreciation over recent years

## Generated Reports

All HTML reports are saved to the `reports/` directory (not tracked in git):

| File | Contents |
|------|----------|
| `carsale_report.html` | Profiling before preprocessing |
| `carsale_before_preprocessing_2.html` | After initial cleaning |
| `carsale_after_preprocessing.html` | After full preprocessing |
| `sweetviz_car_report.html` | Sweetviz visual analysis |

## Project Structure

```
AutomatedEDA/
├── eda_carsale_dataset.ipynb   # Main analysis notebook
├── eda_pipeline.py             # Reusable preprocessing module
├── car_ad.csv                  # Dataset
├── requirements.txt
├── tests/
│   └── test_pipeline.py
├── reports/                    # Generated HTML reports (git-ignored)
└── .github/workflows/ci.yml
```

## License

MIT, see [LICENSE](LICENSE).
