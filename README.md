# Customer Review Classification & Summarization

In the contemporary digital landscape, customer reviews serve as a critical indicator of consumer satisfaction for
e-commerce platforms and online service providers. They provide actionable insights for continuous improvement and
inform strategic business decisions. Aspect-based Sentiment Analysis plays a vital role in this context by enabling
fine-grained evaluation of customer feedback, isolating sentiments related to specific features or attributes of a
product or service, such as the display quality, keyboard responsiveness, or customer support of a laptop.

Furthermore, the emergence of Large Language Models (LLMs) has fundamentally transformed the approach businesses take
towards summarizing customer reviews and case documents. Leveraging LLMs facilitates the rapid and accurate extraction
of core sentiments from extensive feedback, thereby optimizing the evaluation process and supporting the refinement of
products and services. This capability significantly enhances operational efficiency and contributes to improved
customer satisfaction, higher sales, and increased revenue.

This project also focuses on fine-tuning LLMs to improve the accuracy and relevance of generated summaries. By training
these models on domain-specific datasets, the quality of output is elevated, making the summaries more meaningful and
practical for business applications.

Engaging in this final project on Customer Review Aspect-based Classification and Summarization—with a particular
emphasis on model fine-tuning—provides essential machine learning expertise transferable to real-world business
challenges. Through hands-on implementation with open-source LLMs, participants gain the necessary skills to build
effective solutions that can serve as a robust proof-of-concept, laying the groundwork for scalable deployment and
integration in production environments.

Project Objective
This project leverages a Large Language Model to automate the aspect-based classification and summarization of customer
reviews for business applications. The primary objectives are to predict overall review sentiment, determine
aspect-level sentiment, and generate comprehensive summaries of customer feedback. Model performance will be rigorously
evaluated using established assessment methodologies to ensure accuracy and reliability across the specified tasks.


```text
customer-review-classifier/
├── main.py                     # Application entry point
├── requirements.txt            # Python dependencies
├── data/                       # Data storage (sample_data.csv, etc.)
│   ├── source_data.csv        # Sample data file
├── models/
│   ├── sentiment_model.joblib # Model definition for ADA Boost Classifier
├── src/
│   ├── config.py           # Configuration constants
│   ├── eda.py              # Exploratory Data Analysis logic
│   ├── modeling.py         # Data model helper functions
│   ├── pre_processing.py   # Handles data loading and preprocessing
│   └── seeder.py           # Creates fake data to test with if requested
│   └── utils.py            # Helper functions and plotting
└── venv/                    # Virtual environment
```

## Setup and Installation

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
python main.py
```
