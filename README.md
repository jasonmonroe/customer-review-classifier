# Customer Review Classification & Summarization

![Hero Image](data/hero.png)

In the contemporary digital landscape, customer reviews serve as a critical indicator of consumer satisfaction for e-commerce platforms and online service providers. Aspect-based Sentiment Analysis enables fine-grained evaluation of customer feedback by isolating sentiments related to specific features or attributes (e.g., display quality, keyboard responsiveness, or customer support).

Leveraging Large Language Models (LLMs) facilitates rapid, accurate extraction of core sentiments from feedback, optimizing evaluation processes and supporting product refinements. This project focuses on utilizing and fine-tuning open-source LLMs to automate aspect-based classification and summarization of customer reviews.

---

## Table of Contents

- [Project Objectives](#project-objectives)
- [Project Structure](#project-structure)
- [Setup and Installation](#setup-and-installation)
- [Usage & CLI Options](#usage--cli-options)
  - [Basic Execution](#basic-execution)
  - [Command-Line Arguments](#command-line-arguments)
  - [Usage Examples](#usage-examples)
- [License](#license)

---

## Project Objectives

- **Overall Sentiment Prediction:** Classify general sentiment across customer review data.
- **Aspect-Level Sentiment Analysis:** Extract and classify granular sentiments tied to specific product/service attributes.
- **Automated Summarization:** Generate concise, actionable summaries of customer feedback using LLMs.
- **Model Fine-Tuning & Evaluation:** Train and evaluate models on domain-specific datasets to improve accuracy and operational relevance.

---

## Project Structure

```text
customer-review-classifier/
├── main.py                     # CLI entry point for data seeding, EDA, and model execution
├── requirements.txt            # Python dependencies
├── data/                       # Dataset storage
│   ├── hero.png                # Hero graphic / banner image
│   └── source_data.csv         # Standard input dataset
├── models/
│   └── sentiment_model.joblib  # Exported model artifact (AdaBoost / Classifier)
├── src/
│   ├── config.py               # Application configurations and constants
│   ├── eda.py                  # Exploratory Data Analysis module
│   ├── modeling.py             # Model training, prediction, and helper functions
│   ├── pre_processing.py      # Data loading and cleaning pipelines
│   ├── seeder.py               # Synthetic dataset generator module
│   └── utils.py                # Logging, plotting, and common utilities
└── venv/                       # Virtual environment (git-ignored)


## Setup and Installation

```
git clone [https://github.com/your-username/customer-review-classifier.git](https://github.com/your-username/customer-review-classifier.git)
cd customer-review-classifier
```

1. **Create a virtual environment:**
   ```bash
   python -m venv venv
   ```

2. **Activate the environment:**
   - MacOS/Linux: `source venv/bin/activate`
   - Windows: `venv\Scripts\activate`

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## Run script
```
+-----------------------------------------------------------------------------------------------------------------------------------+
| Flag         | Type  | Default              | Description                                                                          |
+-----------------------------------------------------------------------------------------------------------------------------------+
| --seed       | flag  | False                | Triggers the seeder to generate synthetic dataset at data/seeder_data.csv.          |
| --seed-value | int   | None                 | Optional integer seed value for Random Number Generator (RNG) when seeding data.    |
| --eda        | flag  | False                | Performs Exploratory Data Analysis and outputs dataset summary overview statistics. |
| --data       | str   | data/source_data.csv | File path to input CSV data file.                                                   |
| --test-size  | float | 0.2                  | Fraction of dataset to allocate for model testing split (range: 0.0 to 1.0).        |
| --model-dir  | str   | Config default       | Target directory where the trained model artifact will be saved.                    |
| --model-name | str   | Config default       | Output filename for the saved model artifact.                                       |
+-----------------------------------------------------------------------------------------------------------------------------------+
```

Usage Examples
1. Standard Run with Default Parameters
Runs the default pipeline using data/source_data.csv:

```bash
python main.py
```

2. Generate Synthetic Data with a Specific Seed
Runs the seeder utility to create synthetic data using a fixed random seed for reproducibility:

```bash
python main.py --seed --seed-value 42
```

3. Run Exploratory Data Analysis (EDA)
Prints summary statistics and analysis for a specified CSV dataset:

```bash
python main.py --eda --data data/source_data.csv
```

4. Train Model with Custom Dataset and Split Configuration
Train the classification model using custom data, test split ratio, and save destination:

```bash
python main.py --data data/seeder_data.csv --test-size 0.25 --model-dir models/ --model-name sentiment_model.joblib
```

5. Combined Workflow (EDA + Custom Train/Test Split)
```bash
python main.py --eda --test-size 0.15 --model-name custom_adaboost.joblib
```


```