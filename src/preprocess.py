import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
import joblib
import os
import logging
import traceback

# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)  # Set to DEBUG for more detailed logs

# Create a console handler
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)

# Define the logging format
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
console_handler.setFormatter(formatter)

# Add the handler to the logger if not already added
if not logger.handlers:
    logger.addHandler(console_handler)

def main():
    logger.info("Starting data preprocessing script.")
    try:
        # Load the data
        file_path = '../data/unicorns_till_sep_2022.csv'
        logger.info(f"Loading data from {file_path}.")
        unicorns = pd.read_csv(file_path)
        logger.info("Data loaded successfully.")

        # Convert 'Valuation ($B)' to numeric by removing '$' and 'B'
        logger.info("Converting 'Valuation ($B)' to numeric.")
        unicorns['Valuation ($B)'] = unicorns['Valuation ($B)'].replace('[\$,B]', '', regex=True).astype(float)
        logger.info("'Valuation ($B)' converted successfully.")

        # Convert 'Date Joined' to datetime format
        logger.info("Converting 'Date Joined' to datetime format.")
        unicorns['Date Joined'] = pd.to_datetime(unicorns['Date Joined'], errors='coerce')

        # Extract 'Year Joined', 'Month Joined', 'Day Joined'
        logger.info("Extracting 'Year Joined', 'Month Joined', and 'Day Joined'.")
        unicorns['Year Joined'] = unicorns['Date Joined'].dt.year
        unicorns['Month Joined'] = unicorns['Date Joined'].dt.month
        unicorns['Day Joined'] = unicorns['Date Joined'].dt.day

        # Drop the original 'Date Joined' column
        logger.info("Dropping the 'Date Joined' column.")
        unicorns.drop(columns=['Date Joined'], inplace=True)
        logger.info("'Date Joined' column dropped successfully.")

        # Replace '&' in 'Industry' with ',' to unify separators
        logger.info("Standardizing separators in 'Industry' by replacing '&' and '/' with ','.")
        unicorns['Industry'] = unicorns['Industry'].str.replace('&', ',').str.replace('/', ',')

        # Convert 'Investors' and 'Industry' columns to lists of strings
        logger.info("Converting 'Investors' and 'Industry' columns to lists of strings.")
        unicorns['Investors'] = unicorns['Investors'].apply(
            lambda x: [inv.strip() for inv in x.split(',')] if isinstance(x, str) else ["No Investors"]
        )
        unicorns['Industry'] = unicorns['Industry'].apply(
            lambda x: [ind.strip() for ind in x.split(',')] if isinstance(x, str) else ["No Industry"]
        )
        logger.info("'Investors' and 'Industry' columns converted to lists successfully.")

        # Initialize MultiLabelBinarizer for both columns
        logger.info("Initializing MultiLabelBinarizer for 'Investors' and 'Industry'.")
        mlb_investors = MultiLabelBinarizer()
        mlb_industry = MultiLabelBinarizer()

        # Initialize OneHotEncoder for Country and City
        logger.info("Initializing OneHotEncoder for 'Country' and 'City'.")
        ohe_country = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        ohe_city = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

        # Fit and transform the 'Investors' and 'Industry' columns
        logger.info("Fitting and transforming 'Investors' and 'Industry' columns.")
        investors_encoded = mlb_investors.fit_transform(unicorns['Investors'])
        industry_encoded = mlb_industry.fit_transform(unicorns['Industry'])
        logger.info("'Investors' and 'Industry' columns encoded successfully.")

        # Fit and transform the 'Country' and 'City' columns
        logger.info("Fitting and transforming 'Country' and 'City' columns.")
        country_encoded = ohe_country.fit_transform(unicorns[['Country']])
        city_encoded = ohe_city.fit_transform(unicorns[['City']])
        logger.info("'Country' and 'City' columns encoded successfully.")

        # Convert encoded data to DataFrames with appropriate column names
        logger.info("Converting encoded data to DataFrames.")
        investors_df = pd.DataFrame(investors_encoded, columns=mlb_investors.classes_)
        industry_df = pd.DataFrame(industry_encoded, columns=mlb_industry.classes_)
        country_df = pd.DataFrame(country_encoded, columns=ohe_country.get_feature_names_out(['Country']))
        city_df = pd.DataFrame(city_encoded, columns=ohe_city.get_feature_names_out(['City']))
        logger.info("Encoded DataFrames created successfully.")

        # Concatenate encoded columns with the original data, dropping unnecessary columns
        logger.info("Concatenating encoded features with the original dataset.")
        unicorns = pd.concat([
            unicorns.drop(columns=['Investors', 'Industry', 'Country', 'City', 'Company']),
            investors_df, industry_df, country_df, city_df
        ], axis=1)
        logger.info("Encoded features concatenated successfully.")

        # Define the directory and save the MultiLabelBinarizers and OneHotEncoders
        logger.info("Saving encoders to the models directory.")
        model_output_dir = '../models/'
        os.makedirs(model_output_dir, exist_ok=True)
        joblib.dump(mlb_investors, os.path.join(model_output_dir, 'investors_mlb_model.pkl'))
        joblib.dump(mlb_industry, os.path.join(model_output_dir, 'industry_mlb_model.pkl'))
        joblib.dump(ohe_country, os.path.join(model_output_dir, 'country_ohe_model.pkl'))
        joblib.dump(ohe_city, os.path.join(model_output_dir, 'city_ohe_model.pkl'))
        logger.info("Encoders saved successfully.")

        # Save the processed data as a CSV file
        logger.info("Saving the processed data to CSV.")
        data_output_dir = '../data/'
        unicorns.to_csv(os.path.join(data_output_dir, 'processed_unicorns.csv'), index=False)
        logger.info("Processed data saved successfully.")

        logger.info("Data preprocessing completed successfully!")

    except Exception as e:
        # Log the exception with stack trace
        logger.error("An error occurred during data preprocessing.")
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()
