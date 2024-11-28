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
        logger.info("Converting 'Date Joined' to datetime.")
        unicorns['Date Joined'] = pd.to_datetime(unicorns['Date Joined'], errors='coerce')
        
        # Fill missing 'Date Joined' values with the median date
        logger.info("Filling missing 'Date Joined' values with median date.")
        unicorns['Date Joined'].fillna(unicorns['Date Joined'].median(), inplace=True)
        
        # Calculate 'Company Age (Days)' as the difference from the reference date
        logger.info("Calculating 'Company Age (Days)'.")
        reference_date = pd.to_datetime('2022-09-30')  # Reference date
        unicorns['Company Age (Days)'] = (reference_date - unicorns['Date Joined']).dt.days
        
        # Drop the original 'Date Joined' column
        logger.info("Dropping 'Date Joined' column.")
        unicorns.drop(columns=['Date Joined'], inplace=True)
        
        # Standardize separators in 'Industry'
        logger.info("Standardizing separators in 'Industry'.")
        unicorns['Industry'] = unicorns['Industry'].str.replace('&', ',').str.replace('/', ',')
        
        # Convert 'Investors' and 'Industry' to lists of strings
        logger.info("Converting 'Investors' and 'Industry' to lists of strings.")
        unicorns['Investors'] = unicorns['Investors'].apply(
            lambda x: [inv.strip() for inv in x.split(',')] if isinstance(x, str) else ["No Investors"]
        )
        unicorns['Industry'] = unicorns['Industry'].apply(
            lambda x: [ind.strip() for ind in x.split(',')] if isinstance(x, str) else ["No Industry"]
        )
        
        # Limit the number of unique investors to the top 50, grouping others into 'Other'
        logger.info("Limiting unique investors to top 50.")
        top_investors = unicorns['Investors'].explode().value_counts().nlargest(50).index.tolist()
        unicorns['Investors'] = unicorns['Investors'].apply(
            lambda x: [inv if inv in top_investors else 'Other' for inv in x]
        )
        # Ensure 'Other' is included in the list of investors
        unique_investors = unicorns['Investors'].explode().unique().tolist()
        if 'Other' not in unique_investors:
            unique_investors.append('Other')
        
        # Limit the number of unique industries to the top 20, grouping others into 'Other'
        logger.info("Limiting unique industries to top 20.")
        top_industries = unicorns['Industry'].explode().value_counts().nlargest(20).index.tolist()
        unicorns['Industry'] = unicorns['Industry'].apply(
            lambda x: [ind if ind in top_industries else 'Other' for ind in x]
        )
        # Ensure 'Other' is included in the list of industries
        unique_industries = unicorns['Industry'].explode().unique().tolist()
        if 'Other' not in unique_industries:
            unique_industries.append('Other')
        
        # Limit the 'City' column to the top 50 cities, replacing less frequent ones with 'Other'
        logger.info("Limiting 'City' to top 50 cities.")
        top_cities = unicorns['City'].value_counts().nlargest(50).index.tolist()
        unicorns['City'] = unicorns['City'].apply(lambda x: x if x in top_cities else 'Other')
        # Ensure 'Other' is included in the list of cities
        unique_cities = unicorns['City'].unique().tolist()
        if 'Other' not in unique_cities:
            unique_cities.append('Other')
        
        # Initialize encoders with all possible categories including 'Other'
        logger.info("Initializing encoders.")
        mlb_investors = MultiLabelBinarizer(classes=sorted(unique_investors))
        mlb_industry = MultiLabelBinarizer(classes=sorted(unique_industries))
        ohe_country = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
        ohe_city = OneHotEncoder(sparse_output=False, handle_unknown='ignore', categories=[sorted(unique_cities)])
        
        # Fit and transform the 'Investors' and 'Industry' columns
        logger.info("Fitting and transforming 'Investors' and 'Industry'.")
        investors_encoded = mlb_investors.fit_transform(unicorns['Investors'])
        industry_encoded = mlb_industry.fit_transform(unicorns['Industry'])
        
        # Fit and transform the 'Country' and 'City' columns
        logger.info("Fitting and transforming 'Country' and 'City'.")
        country_encoded = ohe_country.fit_transform(unicorns[['Country']])
        city_encoded = ohe_city.fit_transform(unicorns[['City']])
        
        # Convert encoded data to DataFrames with appropriate column names
        logger.info("Converting encoded data to DataFrames.")
        investors_df = pd.DataFrame(investors_encoded, columns=mlb_investors.classes_)
        industry_df = pd.DataFrame(industry_encoded, columns=mlb_industry.classes_)
        country_df = pd.DataFrame(country_encoded, columns=ohe_country.get_feature_names_out(['Country']))
        city_df = pd.DataFrame(city_encoded, columns=ohe_city.get_feature_names_out(['City']))
        
        # Concatenate encoded columns with the original data, dropping unnecessary columns
        logger.info("Concatenating encoded features with original data.")
        unicorns_processed = pd.concat([
            unicorns.drop(columns=['Investors', 'Industry', 'Country', 'City', 'Company']),
            investors_df, industry_df, country_df, city_df
        ], axis=1)
        
        # Save the encoders using joblib
        logger.info("Saving encoders.")
        model_output_dir = '../models/'
        os.makedirs(model_output_dir, exist_ok=True)
        joblib.dump(mlb_investors, os.path.join(model_output_dir, 'investors_mlb_model.pkl'))
        joblib.dump(mlb_industry, os.path.join(model_output_dir, 'industry_mlb_model.pkl'))
        joblib.dump(ohe_country, os.path.join(model_output_dir, 'country_ohe_model.pkl'))
        joblib.dump(ohe_city, os.path.join(model_output_dir, 'city_ohe_model.pkl'))
        logger.info("Encoders saved successfully.")
        
        # Save the processed data as a CSV file
        logger.info("Saving processed data to CSV.")
        data_output_dir = '../data/'
        unicorns_processed.to_csv(os.path.join(data_output_dir, 'processed_unicorns.csv'), index=False)
        logger.info("Processed data saved successfully.")
        
        logger.info("Data processing completed successfully!")
    
    except Exception as e:
        # Log the exception with stack trace
        logger.error("An error occurred during data preprocessing.")
        logger.error(f"Error: {e}")
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    main()
