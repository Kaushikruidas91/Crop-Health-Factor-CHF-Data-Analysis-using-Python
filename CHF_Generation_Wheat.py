import pandas as pd

# Load the weights and normalized data CSV files
weights_df = pd.read_csv("C:/AgriWork/CHF Work Wheat/Wheat CHF Variable CSV 2023-2024/Normalized/CHF_Wheat_All_Varialble_weight_results_2024.csv")  # Weightage CSV file
data_df = pd.read_csv("C:/AgriWork/CHF Work Wheat/Wheat CHF Variable CSV 2023-2024/Normalized/2024_CHF_Wheat_All_Variables_normalized.csv") # Normalized CSV file

# Select only the normalized feature columns and their weights
selected_columns = ['NDVI_Max_normalized', 'NDVI_CV_normalized', 'LSWI_Max_normalized', 
                    'LSWI_CV_normalized', 'VH_Max_normalized', 'VH_Sum_normalized', 
                    'Fapar_normalized', 'Rainfall_normalized', 'RainyDay_normalized']

# Ensure the selected columns match the weight feature order
weights_df = weights_df[weights_df['Feature'].isin(selected_columns)].set_index('Feature')
weights = weights_df['Weight'].reindex(selected_columns).values  # Get weights in the correct order

# Calculate CHFi for each observation
data_df['CHF'] = data_df[selected_columns].dot(weights)

# Save the CHFi results to a new CSV file
data_df.to_csv("C:/AgriWork/CHF Work Wheat/Wheat CHF Variable CSV 2023-2024/Normalized/UP_CHF_Wheat_results_2024.csv", index=False)

print("CHFi calculation completed and saved to CSV.")
