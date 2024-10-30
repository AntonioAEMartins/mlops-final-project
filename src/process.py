import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer
import joblib
import os

# Load the data
file_path = '../data/unicorns_till_sep_2022.csv'
unicorns = pd.read_csv(file_path)

# Convert 'Valuation ($B)' to numeric by removing '$' and commas
unicorns['Valuation ($B)'] = unicorns['Valuation ($B)'].replace('[\$,]', '', regex=True).astype(float)

# Convert 'Date Joined' to datetime format
unicorns['Date Joined'] = pd.to_datetime(unicorns['Date Joined'], errors='coerce')
unicorns['Year Joined'] = unicorns['Date Joined'].dt.year
unicorns['Month Joined'] = unicorns['Date Joined'].dt.month
unicorns['Day Joined'] = unicorns['Date Joined'].dt.day
unicorns.drop(columns=['Date Joined'], inplace=True)

# Count the number of investors per company as a new column (Investor Count)
unicorns['Investor Count'] = unicorns['Investors'].apply(lambda x: len(x.split(',')) if pd.notnull(x) else 0)

# Replace '&' in 'Industry' with ',' to unify separators
unicorns['Industry'] = unicorns['Industry'].str.replace('&', ',')

# Convert the 'Investors' and 'Industry' columns to lists of strings
unicorns['Investors'] = unicorns['Investors'].apply(lambda x: x.split(', ') if isinstance(x, str) else [])
unicorns['Industry'] = unicorns['Industry'].apply(lambda x: x.split(', ') if isinstance(x, str) else [])

# Initialize MultiLabelBinarizer for both columns
mlb_investors = MultiLabelBinarizer()
mlb_industry = MultiLabelBinarizer()

# Fit and transform the data
investors_encoded = mlb_investors.fit_transform(unicorns['Investors'])
industry_encoded = mlb_industry.fit_transform(unicorns['Industry'])

# Convert to DataFrame and add appropriate column names
investors_df = pd.DataFrame(investors_encoded, columns=mlb_investors.classes_)
industry_df = pd.DataFrame(industry_encoded, columns=mlb_industry.classes_)

# Concatenate encoded columns with the original data
unicorns = pd.concat([unicorns.drop(columns=['Investors', 'Industry']), investors_df, industry_df], axis=1)

# Define the directory and save the MultiLabelBinarizers
model_output_dir = '../models/'
os.makedirs(model_output_dir, exist_ok=True)
joblib.dump(mlb_investors, os.path.join(model_output_dir, 'investors_mlb_model.pkl'))
joblib.dump(mlb_industry, os.path.join(model_output_dir, 'industry_mlb_model.pkl'))

# Save the processed data as a CSV file
data_output_dir = '../data/'
unicorns.to_csv(os.path.join(data_output_dir, 'processed_unicorns.csv'), index=False)

print('Data processing completed successfully!')
