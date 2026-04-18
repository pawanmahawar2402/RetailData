import pandas as pd

def analyze_retail_data(file_path):
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        
        # Group by ProductCategory and sum TotalAmount
        category_totals = df.groupby('ProductCategory')['TotalAmount'].sum()
        
        # Find the category with the maximum TotalAmount
        max_category = category_totals.idxmax()
        max_amount = category_totals.max()
        
        print(f"Product Category with Maximum Total Amount: {max_category}")
        print(f"Total Amount: {max_amount:.2f}")
        
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    file_path = 'Retail_Transaction_Dataset.csv'
    analyze_retail_data(file_path)
