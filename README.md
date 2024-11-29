# Startup Valuation Prediction
## Insper 2024.2 - Antônio Martins & Pedro Portella

## Introduction

This project aims to predict the **valuation** (in billions of dollars) of startups based on information extracted from a dataset of unicorn startups. The dataset was obtained from Kaggle: [Unicorn Startups Dataset](https://www.kaggle.com/datasets/ramjasmaurya/unicorn-startups).

By predicting a company's valuation, valuable insights can be provided to investors and stakeholders about the potential growth and investment opportunities in emerging startups.

## Project Goal

- **Objective**: Predict the valuation of a company (in billions of dollars).

## Data Description

The dataset used is `unicorns_till_sep_2022.csv`, containing information about unicorn startups up to September 2022. Key features include:

- **Company**: Name of the company.
- **Valuation ($B)**: Company's valuation in billions of dollars.
- **Date Joined**: Date when the company achieved unicorn status.
- **Country**: Country where the company is headquartered.
- **City**: City where the company is headquartered.
- **Industry**: Industries in which the company operates.
- **Investors**: List of investors.

### Data Sample

An example of how the data is structured:

| Company        | Valuation ($B) | Date Joined | Country       | City         | Industry                        | Investors                                                                                 |
|-----------------|----------------|-------------|---------------|--------------|---------------------------------|------------------------------------------------------------------------------------------|
| ByteDance      | $140           | 4/7/2017    | China         | Beijing      | Artificial intelligence         | Sequoia Capital China, SIG Asia Investments, Sina Weibo, Softbank Group                 |
| SpaceX         | $127           | 12/1/2012   | United States | Hawthorne    | Other                           | Founders Fund, Draper Fisher Jurvetson, Rothenberg Ventures                              |
| SHEIN          | $100           | 7/3/2018    | China         | Shenzhen     | E-commerce & direct-to-consumer | Tiger Global Management, Sequoia Capital China, Shunwei Capital Partners                |
| Stripe         | $95            | 1/23/2014   | United States | San Francisco| Fintech                         | Khosla Ventures, LowercaseCapital, capitalG                                             |
| Canva          | $40            | 1/8/2018    | Australia     | Surry Hills  | Internet software & services    | Sequoia Capital China, Blackbird Ventures, Matrix Partners                              |
| Checkout.com   | $40            | 5/2/2019    | United Kingdom| London       | Fintech                         | Tiger Global Management, Insight Partners, DST Global                                   |

## Data Collection and Preprocessing

### Data Versioning with DVC

[Data Version Control (DVC)](https://dvc.org/) is used for data versioning, ensuring that every change to the dataset is traceable and reproducible. The raw and processed data are stored in the `data/` directory, with DVC tracking the `unicorns_till_sep_2022.csv` file.

### Preprocessing Steps

Implemented in `src/preprocess-v2.py`, the preprocessing pipeline includes:

- **Data Cleaning**: Converting the `Valuation ($B)` column to numeric format by removing special characters.
- **Date Handling**: Converting the `Date Joined` column to datetime format and filling missing values with the median date.
- **Feature Engineering**:
  - Calculating the company's age in days (`Company Age (Days)`) from a reference date.
  - Standardizing and splitting the `Industry` and `Investors` columns into lists.
- **Categorical Encoding**:
  - Limiting unique investors and industries to the top categories, labeling others as "Other".
  - One-Hot Encoding for the `Country` and `City` columns.
  - MultiLabel Binarization for the `Industry` and `Investors` columns.
- **Saving Encoders**: Encoders are saved using `joblib` to ensure consistent transformations during prediction.

### Logging

Logging is configured to provide in depth view of preprocessing step, helping to debug and ensure transparency in the data pipeline.

## Model Training

### Training Pipeline

In the script `src/train-v2.py`, the following steps are performed:

- **Data Splitting**: Dividing the dataset into training and testing sets.
- **Hyperparameter Tuning**: Using `GridSearchCV` to find the best parameters for a `RandomForestRegressor`.
- **Model Evaluation**:
  - Calculating Mean Squared Error (MSE), Mean Absolute Error (MAE), and Coefficient of Determination (R²).
  - Identifying the most important features.
- **Final Model Training**: Retraining the model on the entire dataset with the best-found parameters.
- **Model Saving**: Storing the trained model in the `models/` directory.

### Logging

Detailed logging captures the training process, hyperparameter tuning progress, and any issues encountered.

## Prediction Service

### Prediction Script

The script `src/predict-v2.py` handles prediction requests:

- **Input Parsing**: Validates and parses the JSON input.
- **Data Transformation**: Applies the same preprocessing steps using the saved encoders.
- **Prediction**: Uses the trained model to predict the valuation.
- **Output Formatting**: Returns the prediction in a JSON response.

### Logging

Logs are generated for each prediction request, recording successes and errors for monitoring and debugging purposes.

## MLOps Details

### Automated Deployment Pipeline

An automated pipeline is set up using GitHub Actions and AWS services:

- **Continuous Integration**: On each push to the `main` branch, the workflow defined in `.github/workflows/deploy.yml` is triggered.
- **Dockerization**: The application is containerized using Docker, with the image built from `Dockerfile-ECR-Docker`.
- **AWS Deployment**:
  - **ECR**: Docker images are pushed to Amazon Elastic Container Registry.
  - **Lambda**: AWS Lambda functions are created or updated using the latest Docker image.
  - **API Gateway**: An API Gateway is configured to expose the Lambda function via a REST API.
- **Infrastructure as Code**: The deployment process is scripted in `deploy/deploy_aws_resources.py`.

### Data Versioning

DVC ensures that data versions align with code versions, promoting reproducibility and enabling team collaboration without data conflicts.

### Logging

Consistent logging across scripts provides visibility into the application's behavior, facilitating monitoring and alerting when deployed.

## Repository Organization

The project structure is as follows:

```
├── Dockerfile-ECR-Docker
├── Dockerfile-Lambda-Layer
├── README.md
├── data
│   ├── processed_unicorns.csv
│   ├── raw/
│   ├── unicorns_till_sep_2022.csv
│   └── unicorns_till_sep_2022.csv.dvc
├── deploy
│   ├── deploy_aws_resources.py
│   └── test_aws_gateway.py
├── env/
├── models
│   ├── city_ohe_model.pkl
│   ├── country_ohe_model.pkl
│   ├── industry_mlb_model.pkl
│   ├── investors_mlb_model.pkl
│   └── valuation_model.pkl
├── notebooks
│   ├── data_exploration.ipynb
│   └── preprocess.ipynb
├── requirements.txt
├── src
│   ├── __init__.py
│   ├── model.py
│   ├── predict-v2.py
│   ├── preprocess-v2.py
│   ├── train-v2.py
│   └── ...
└── tests
    ├── test_api_gateway.py
    └── test_docker.py
```

Additional directories:

- `.dvc/`: Contains DVC configurations and cache.
- `.github/`: Contains the GitHub Actions workflow files.

## Reproducing the Project

To reproduce and run the project:

1. **Clone the Repository**:

   ```bash
   git clone https://github.com/insper-classroom/24-2-mlops-project-blimos_do_ariel.git
   cd 24-2-mlops-project-blimos_do_ariel
   ```

2. **Set Up the Environment**:

   ```bash
   python -m venv env
   source env/bin/activate  # On Windows use `env\Scripts\activate`
   pip install -r requirements.txt
   ```

3. **Data Versioning with DVC**:

   ```bash
   dvc pull
   ```

4. **Run Preprocessing**:

   ```bash
   python src/preprocess-v2.py
   ```

5. **Train the Model**:

   ```bash
   python src/train-v2.py
   ```

6. **Deploy to AWS**:

   Ensure AWS credentials are configured and run:

   ```bash
   python deploy/deploy_aws_resources.py
   ```

7. **Test the Deployment**:

   Use `tests/test_api_gateway.py` or tools like Postman to test the API endpoint.

## Conclusion

The project successfully predicts the valuation of startups using a robust machine learning pipeline. By integrating MLOps practices such as data versioning, logging, and automated deployment, the model is maintainable, reproducible, and scalable for production use.

## Acknowledgements

- **Data Source**: The dataset was obtained from [Kaggle - Unicorn Startups Dataset](https://www.kaggle.com/datasets/ramjasmaurya/unicorn-startups).
- **Tools and Libraries**: This project utilizes Python libraries such as `pandas`, `scikit-learn`, `joblib`, `boto3`, and others.