# Pre-processing Script Key Points:
# 
# 1. **Data Loading**: Load unicorn startup data from a CSV file.
# 
# 2. **Valuation Conversion**: Clean and convert the 'Valuation ($B)' column to a numeric float type by removing currency symbols and letters.
# 
# 3. **Date Handling**:
#    - Convert 'Date Joined' to datetime format.
#    - Fill missing 'Date Joined' values with the median date.
#    - Calculate 'Company Age (Days)' as the difference in days from a reference date ('2022-09-30').
#    - Drop the original 'Date Joined' column.
# 
# 4. **Industry and Investors Parsing**:
#    - Standardize separators in 'Industry' by replacing '&' and '/' with ','.
#    - Split 'Industry' and 'Investors' into lists, handling missing values.
# 
# 5. **Dimensionality Reduction**:
#    - Limit the number of unique investors to the top 50, grouping others into 'Other'.
#    - Limit the number of unique industries to the top 20, grouping others into 'Other'.
#    - Limit the 'City' column to the top 50 cities, replacing less frequent ones with 'Other'.
# 
# 6. **Encoding Categorical Variables**:
#    - Use `MultiLabelBinarizer` to encode 'Investors' and 'Industry' into binary variables.
#    - Use `OneHotEncoder` to encode 'Country' and 'City' into one-hot encoded variables.
# 
# 7. **Data Consolidation**:
#    - Combine the encoded features with the original dataset.
#    - Drop the original 'Investors', 'Industry', 'Country', 'City', and 'Company' columns.
# 
# 8. **Model Saving**:
#    - Save the fitted encoders (`MultiLabelBinarizer` and `OneHotEncoder` objects) using `joblib` for future use in the modeling pipeline.
# 
# 9. **Data Export**:
#    - Save the processed dataset to a CSV file for modeling.
# 
# 10. **Execution Confirmation**:
#     - Print a message indicating successful completion of the data processing.

import pandas as pd
from sklearn.preprocessing import MultiLabelBinarizer, OneHotEncoder
import joblib
import os

file_path = '../data/unicorns_till_sep_2022.csv'
unicorns = pd.read_csv(file_path)

unicorns['Valuation ($B)'] = unicorns['Valuation ($B)'].replace('[\$,B]', '', regex=True).astype(float)

unicorns['Date Joined'] = pd.to_datetime(unicorns['Date Joined'], errors='coerce')

unicorns['Date Joined'].fillna(unicorns['Date Joined'].median(), inplace=True)

reference_date = pd.to_datetime('2022-09-30')  # Data de referência
unicorns['Company Age (Days)'] = (reference_date - unicorns['Date Joined']).dt.days

unicorns.drop(columns=['Date Joined'], inplace=True)

unicorns['Industry'] = unicorns['Industry'].str.replace('&', ',').str.replace('/', ',')

unicorns['Investors'] = unicorns['Investors'].apply(
    lambda x: [inv.strip() for inv in x.split(',')] if isinstance(x, str) else ["No Investors"]
)
unicorns['Industry'] = unicorns['Industry'].apply(
    lambda x: [ind.strip() for ind in x.split(',')] if isinstance(x, str) else ["No Industry"]
)

top_investors = unicorns['Investors'].explode().value_counts().nlargest(50).index
unicorns['Investors'] = unicorns['Investors'].apply(
    lambda x: [inv if inv in top_investors else 'Other' for inv in x]
)

top_industries = unicorns['Industry'].explode().value_counts().nlargest(20).index
unicorns['Industry'] = unicorns['Industry'].apply(
    lambda x: [ind if ind in top_industries else 'Other' for ind in x]
)

top_cities = unicorns['City'].value_counts().nlargest(50).index
unicorns['City'] = unicorns['City'].apply(lambda x: x if x in top_cities else 'Other')

mlb_investors = MultiLabelBinarizer()
mlb_industry = MultiLabelBinarizer()
ohe_country = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
ohe_city = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

investors_encoded = mlb_investors.fit_transform(unicorns['Investors'])
industry_encoded = mlb_industry.fit_transform(unicorns['Industry'])
country_encoded = ohe_country.fit_transform(unicorns[['Country']])
city_encoded = ohe_city.fit_transform(unicorns[['City']])

investors_df = pd.DataFrame(investors_encoded, columns=mlb_investors.classes_)
industry_df = pd.DataFrame(industry_encoded, columns=mlb_industry.classes_)
country_df = pd.DataFrame(country_encoded, columns=ohe_country.get_feature_names_out(['Country']))
city_df = pd.DataFrame(city_encoded, columns=ohe_city.get_feature_names_out(['City']))

unicorns_processed = pd.concat([
    unicorns.drop(columns=['Investors', 'Industry', 'Country', 'City', 'Company']),
    investors_df, industry_df, country_df, city_df
], axis=1)

model_output_dir = '../models/'
os.makedirs(model_output_dir, exist_ok=True)
joblib.dump(mlb_investors, os.path.join(model_output_dir, 'investors_mlb_model.pkl'))
joblib.dump(mlb_industry, os.path.join(model_output_dir, 'industry_mlb_model.pkl'))
joblib.dump(ohe_country, os.path.join(model_output_dir, 'country_ohe_model.pkl'))
joblib.dump(ohe_city, os.path.join(model_output_dir, 'city_ohe_model.pkl'))

data_output_dir = '../data/'
unicorns_processed.to_csv(os.path.join(data_output_dir, 'processed_unicorns.csv'), index=False)

print('Data processing completed successfully!')
