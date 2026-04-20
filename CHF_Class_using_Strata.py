import pandas as pd
import numpy as np

# Load CHF dataframe with 'Strata_code' and 'CHF'
df = pd.read_csv("C:/AgriWork/CHF Work Wheat/CHF Work 2024 2025/CHF Variable Wheat 2025/CHF_Work_with_Strata_code/CHF_final_results_by_Stratacode.csv")  # Update this path if needed

def classify_chf(group):
    # Calculate bin edges for the group
    min_val = group['CHF'].min()
    max_val = group['CHF'].max()
    bins = np.linspace(min_val, max_val, num=6)  # 5 classes = 6 bin edges
    
    # Assign class from 1 to 5
    group['CHF_Class'] = pd.cut(group['CHF'], bins=bins, labels=[1, 2, 3, 4, 5], include_lowest=True)
    return group

# Apply classification by Strata_code
df_classified = df.groupby('Strata_code', group_keys=False).apply(classify_chf)

# Save the result
df_classified.to_csv("C:/AgriWork/CHF Work Wheat/CHF Work 2024 2025/CHF Variable Wheat 2025/CHF_Work_with_Strata_code/CHF_Final_results_Classified.csv", index=False)

# Optional: view result
print(df_classified[['Strata_code', 'CHF', 'CHF_Class']].head())
