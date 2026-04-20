################################
######## Data Normalization #####
################################


import pandas as pd
import numpy as np

# Load the data
df = pd.read_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable.csv")

# Variables to normalize
columns_to_normalize_1 = ['NDVI_Max', 'LSWI_Max','Fapar', 'Rainfall_CHIRPS', 'VH_Max', 'VH_Sum']
columns_to_normalize_2 = ['CCV']

# Group by Strata_code and normalize
def normalize_group(group):
    for col in columns_to_normalize_1:
        group[col + '_normalized'] = (group[col] - group[col].min()) / (group[col].max() - group[col].min() + 1e-10)
    for col in columns_to_normalize_2:
        group[col + '_normalized'] = (group[col].max() - group[col]) / (group[col].max() - group[col].min() + 1e-10)
    return group

df_normalized = df.groupby("Strata_Code", group_keys=False).apply(normalize_group)

# Save normalized file
df_normalized.to_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable_normalized.csv", index=False)

# Prepare for entropy calculation
selected_columns = [col + '_normalized' for col in columns_to_normalize_1 + columns_to_normalize_2]


###############################
######## Entropy generation ######
###############################



# Entropy function
def calculate_entropy(column):
    column = column.clip(lower=1e-12)
    p_ij = column / column.sum()
    n = len(column)
    entropy = -(1 / np.log(n)) * np.sum(p_ij * np.log(p_ij))
    return entropy

# Calculate entropy for each variable per strata
entropy_df = df_normalized.groupby('Strata_Code')[selected_columns].agg(lambda col: calculate_entropy(col))
new_column_names = {
    col: 'Entropy_' + col.replace('_normalized', '') for col in selected_columns
}
entropy_df = entropy_df.rename(columns=new_column_names)
entropy_df.to_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable_Entropy.csv", index=True)

entropy_columns = list(new_column_names.values())

#################################
##### Weightage generation ######
################################## 

def compute_weight(entropy_row):
    m = len(entropy_row)
    entropy_sum = entropy_row.sum()
    weights = (1 - entropy_row) / (m - entropy_sum + 1e-10)
    return weights

# weights_df = entropy_df.copy()
# for i in range(len(weights_df)):
#     row = weights_df.loc[i, entropy_columns]
#     weights_df['Weighted'] = compute_weight(row)
    
weights_df = entropy_df.apply(compute_weight, axis = 1)
weights_column_names = {
    col: col.replace('Entropy_', 'Weights_') for col in entropy_columns
}
weights_df = weights_df.rename(columns=weights_column_names)
weights_df.to_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable_Weight.csv")



#### CHF Calculation ########
############################

import pandas as pd

# Load the normalized data and weights data
normalized_df = pd.read_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable_normalized.csv")  # Replace with your actual path
weights_df = pd.read_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Variable_Weight.csv")        # Replace with your actual path

# Rename weight columns to match normalized columns (drop "Weights_" and add "_normalized")
weights_df = weights_df.rename(columns={
    'Weights_NDVI_Max': 'NDVI_Max_normalized',
    'Weights_LSWI_Max': 'LSWI_Max_normalized',
    'Weights_Fapar': 'Fapar_normalized',
    'Weights_Rainfall_CHIRPS': 'Rainfall_CHIRPS_normalized',
    'Weights_VH_Max': 'VH_Max_normalized',
    'Weights_VH_Sum': 'VH_Sum_normalized',
    'Weights_CCV': 'CCV_normalized'
})

# Merge normalized data with weights using Strata_code
merged_df = normalized_df.merge(weights_df, on='Strata_Code', suffixes=('', '_weight'))

# Define normalized columns
normalized_cols = [
    'NDVI_Max_normalized',
    'LSWI_Max_normalized',
    'Fapar_normalized',
    'Rainfall_CHIRPS_normalized',
    'VH_Max_normalized',
    'VH_Sum_normalized',
    'CCV_normalized'
]

# Compute CHF for each row
merged_df['CHF'] = sum(
    merged_df[col] * merged_df[col + '_weight'] for col in normalized_cols
)

# Save to CSV
merged_df.to_csv(r"D:\CIPL_WORK\CHF_paddy\BAHRAICH_CHF_Work\Bahraich_All_CHF_Results_CHIRPS_data.csv", index=False)

# (Optional) To view the CHF values
print(merged_df[['Strata_Code', 'CHF']].head())