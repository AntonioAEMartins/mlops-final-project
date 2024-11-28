import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
import joblib
import os

# Load the data
file_path = '../data/unicorns_till_sep_2022.csv'
unicorns = pd.read_csv(file_path)

# Convert 'Valuation ($B)' to numeric by removing '$' and converting to float
unicorns['Valuation ($B)'] = unicorns['Valuation ($B)'].replace('[\$]', '', regex=True).astype(float)

# Convert 'Date Joined' to datetime format
unicorns['Date Joined'] = pd.to_datetime(unicorns['Date Joined'], errors='coerce')
unicorns['Year Joined'] = unicorns['Date Joined'].dt.year
unicorns['Month Joined'] = unicorns['Date Joined'].dt.month
unicorns['Day Joined'] = unicorns['Date Joined'].dt.day
unicorns.drop(columns=['Date Joined'], inplace=True)

# Count the number of investors per company as a new column (Investor Count)
# unicorns['Investor Count'] = unicorns['Investors'].apply(lambda x: len(x.split(',')) if pd.notnull(x) else 0)

# Replace '&' in 'Industry' with ',' to unify separators
unicorns['Industry'] = unicorns['Industry'].str.replace('&', ',')

# Convert the 'Investors' and 'Industry' columns to lists of strings
unicorns['Investors'] = unicorns['Investors'].apply(lambda x: x.split(', ') if isinstance(x, str) else ["No Investors"])
unicorns['Industry'] = unicorns['Industry'].apply(lambda x: x.split(', ') if isinstance(x, str) else ["No Industry"])

# Initialize MultiLabelBinarizer for both columns
mlb_investors = MultiLabelBinarizer()
mlb_industry = MultiLabelBinarizer()

# Initialize OneHotEncoder for Country and City
ohe_country = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_city = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

# Fit and transform the data
investors_encoded = mlb_investors.fit_transform(unicorns['Investors'])
industry_encoded = mlb_industry.fit_transform(unicorns['Industry'])

# Fit and transform the data for Country and City
country_encoded = ohe_country.fit_transform(unicorns[['Country']])
city_encoded = ohe_city.fit_transform(unicorns[['City']])

# Convert to DataFrame and add appropriate column names
investors_df = pd.DataFrame(investors_encoded, columns=mlb_investors.classes_)
industry_df = pd.DataFrame(industry_encoded, columns=mlb_industry.classes_)

# Convert to DataFrame and add appropriate column names
country_df = pd.DataFrame(country_encoded, columns=ohe_country.get_feature_names_out(['Country']))
city_df = pd.DataFrame(city_encoded, columns=ohe_city.get_feature_names_out(['City']))

# Concatenate encoded columns with the original data
unicorns = pd.concat([
    unicorns.drop(columns=['Investors', 'Industry', 'Country', 'City', 'Company']),
    investors_df, industry_df, country_df, city_df
], axis=1)

# Define the directory and save the MultiLabelBinarizers
model_output_dir = '../models/'
os.makedirs(model_output_dir, exist_ok=True)
joblib.dump(mlb_investors, os.path.join(model_output_dir, 'investors_mlb_model.pkl'))
joblib.dump(mlb_industry, os.path.join(model_output_dir, 'industry_mlb_model.pkl'))
joblib.dump(ohe_country, os.path.join(model_output_dir, 'country_ohe_model.pkl'))
joblib.dump(ohe_city, os.path.join(model_output_dir, 'city_ohe_model.pkl'))

# Save the processed data as a CSV file
data_output_dir = '../data/'
unicorns.to_csv(os.path.join(data_output_dir, 'processed_unicorns.csv'), index=False)

print('Data processing completed successfully!')
