import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set aesthetic parameters for seaborn
sns.set_theme(style="darkgrid")
plt.rcParams['figure.figsize'] = (14, 6)

def load_data(data_dir="kaggle_data"):
    """Loads the primary datasets for the Store Sales competition."""
    print("Loading datasets...")
    # Assuming you downloaded the CSVs into a 'data' directory
    train = pd.read_csv(os.path.join(data_dir, 'train.csv'), parse_dates=['date'])
    stores = pd.read_csv(os.path.join(data_dir, 'stores.csv'))
    oil = pd.read_csv(os.path.join(data_dir, 'oil.csv'), parse_dates=['date'])
    
    print(f"Train shape: {train.shape}")
    print(f"Stores shape: {stores.shape}")
    print(f"Oil shape: {oil.shape}")
    
    return train, stores, oil

def basic_overview(df, name="Dataset"):
    """Prints a basic overview of missing values and data types."""
    print(f"\n--- {name} Overview ---")
    print(df.info())
    print("\nMissing Values:")
    print(df.isnull().sum())
    print("-" * 30)

def main():
    # 1. Load Data
    # Update the path if your data is stored elsewhere!
    train, stores, oil = load_data('kaggle_data')
    
    # 2. Basic Information Check
    basic_overview(train, "Train Data")
    basic_overview(oil, "Oil Data")
    basic_overview(stores, "Stores Data")
    # 3. Merge Data for Deeper Context
    # Merging store info and oil prices into the main training set
    print("\nMerging datasets for analysis...")
    train_merged = train.merge(stores, on='store_nbr', how='left')
    train_merged = train_merged.merge(oil, on='date', how='left')
    
    # 4. Visualization: Overall Total Sales Over Time
    print("Generating: Total Sales Over Time...")
    daily_sales = train.groupby('date')['sales'].sum().reset_index()
    
    plt.figure()
    sns.lineplot(data=daily_sales, x='date', y='sales', color='b')
    plt.title('Total Daily Sales Across All Stores (2013 - 2017)', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Total Sales')
    plt.tight_layout()
    plt.show()
    
    # 5. Visualization: Average Sales by Store Type
    print("Generating: Average Sales by Store Type...")
    plt.figure()
    sns.boxplot(data=train_merged, x='type', y='sales', showfliers=False, palette='Set2')
    plt.title('Distribution of Sales by Store Type (Outliers Hidden)', fontsize=16)
    plt.xlabel('Store Type')
    plt.ylabel('Sales')
    plt.tight_layout()
    plt.show()

    # 6. Visualization: Oil Prices Over Time
    print("Generating: Oil Price Trend...")
    plt.figure()
    sns.lineplot(data=oil, x='date', y='dcoilwtico', color='r')
    plt.title('Daily Oil Prices (WTI)', fontsize=16)
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()