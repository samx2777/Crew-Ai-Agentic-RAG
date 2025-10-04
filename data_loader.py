"""
Data loader and initialization script.
Loads CSV data and initializes the vector stores.
"""

import os
import pandas as pd
from typing import Tuple, Optional
from vector_store import initialize_vector_stores


def load_csv_data(
    catalog_path: str = "catalog.csv",
    support_path: str = "support_kb.csv", 
    orders_path: str = "orders.csv",
    profit_path: str = "profit_statement.csv"
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load CSV data files.
    
    Args:
        catalog_path: Path to catalog CSV file
        support_path: Path to support knowledge base CSV file
        orders_path: Path to orders CSV file
        profit_path: Path to profit statement CSV file
        
    Returns:
        Tuple of (catalog_df, support_df, orders_df, profit_df)
    """
    
    # Load catalog data
    try:
        catalog_df = pd.read_csv(catalog_path)
        print(f"Loaded catalog data: {len(catalog_df)} records")
    except FileNotFoundError:
        print(f"Catalog file not found: {catalog_path}")
        catalog_df = pd.DataFrame()
    except Exception as e:
        print(f"Error loading catalog: {e}")
        catalog_df = pd.DataFrame()
    
    # Load support data
    try:
        support_df = pd.read_csv(support_path)
        print(f"Loaded support data: {len(support_df)} records")
    except FileNotFoundError:
        print(f"Support file not found: {support_path}")
        support_df = pd.DataFrame()
    except Exception as e:
        print(f"Error loading support data: {e}")
        support_df = pd.DataFrame()
    
    # Load orders data
    try:
        orders_df = pd.read_csv(orders_path)
        print(f"Loaded orders data: {len(orders_df)} records")
    except FileNotFoundError:
        print(f"Orders file not found: {orders_path}")
        orders_df = pd.DataFrame()
    except Exception as e:
        print(f"Error loading orders data: {e}")
        orders_df = pd.DataFrame()
    
    # Load profit statement data
    try:
        profit_df = pd.read_csv(profit_path)
        print(f"Loaded profit statement data: {len(profit_df)} records")
    except FileNotFoundError:
        print(f"Profit statement file not found: {profit_path}")
        profit_df = pd.DataFrame()
    except Exception as e:
        print(f"Error loading profit statement data: {e}")
        profit_df = pd.DataFrame()
    
    return catalog_df, support_df, orders_df, profit_df


def create_sample_data():
    """Create sample CSV files if they don't exist."""
    
    # Sample catalog data
    catalog_data = {
        'product_id': [1, 2, 3, 4, 5],
        'product_name': [
            'Wireless Mouse - Ergonomic wireless mouse with 2.4GHz USB receiver ($19.99)',
            'Gaming Keyboard - Mechanical keyboard with RGB backlight ($59.99)',
            'Noise Cancelling Headphones - Bluetooth over-ear headphones with noise cancellation ($129.99)',
            '4K Monitor - 27-inch 4K UHD display with HDMI and DisplayPort ($299.99)',
            'Laptop Stand - Adjustable aluminum laptop stand for desks ($39.99)'
        ],
        'category': ['Accessories', 'Gaming', 'Audio', 'Monitors', 'Accessories'],
        'price': [19.99, 59.99, 129.99, 299.99, 39.99],
        'in_stock': [True, True, True, False, True]
    }
    
    # Sample support knowledge base data
    support_data = {
        'id': [1, 2, 3, 4, 5],
        'question': [
            'Q: How do I redeem a gift voucher? A: Enter your gift voucher code at checkout to redeem the balance.',
            'Q: What payment methods are accepted? A: We accept credit cards, debit cards, PayPal, and gift vouchers.',
            'Q: Do you offer student discounts? A: Yes, students can register with a valid ID for a 10% discount.',
            'Q: How long is the warranty period? A: Most products come with a 1-year manufacturer warranty.',
            'Q: Can I return a product? A: Yes, you can return products within 30 days of purchase in original condition.'
        ],
        'category': ['Payment', 'Payment', 'Discounts', 'Warranty', 'Returns']
    }
    
    # Sample orders data
    orders_data = {
        'order_id': [5001, 5002, 5003, 5004, 5005, 5006, 5007],
        'customer_name': [
            'Alice Smith', 'Bob Johnson', 'Carol Davis', 'David Wilson', 
            'Eva Brown', 'Frank Miller', 'Chris Johnson'
        ],
        'product': [
            'Wireless Mouse', 'Gaming Keyboard', 'Headphones', 
            '4K Monitor', 'Laptop Stand', 'Gaming Keyboard', 'Smartwatch'
        ],
        'order_date': [
            '2024-08-15', '2024-08-16', '2024-08-17', 
            '2024-08-18', '2024-08-19', '2024-08-20', '2024-08-22'
        ],
        'status': [
            'Delivered', 'Shipped', 'Processing', 
            'Delivered', 'Shipped', 'Delivered', 'Processing'
        ],
        'total': [19.99, 59.99, 129.99, 299.99, 39.99, 59.99, 199.99]
    }
    
    # Sample profit statement data
    profit_data = {
        'year': [2024, 2024, 2024, 2024, 2024, 2024, 2024],
        'month': ['January', 'February', 'March', 'April', 'May', 'June', 'July'],
        'profit': [15000, 18000, 22000, 19000, 25000, 28000, 32000],
        'expenses': [8000, 9000, 10000, 8500, 11000, 12000, 13000],
        'amount': [23000, 27000, 32000, 27500, 36000, 40000, 45000],
        'hot_selling_product': [
            'Wireless Mouse', 'Gaming Keyboard', 'Headphones', 
            '4K Monitor', 'Smartwatch', 'Smart TV', 'Bluetooth Speaker'
        ]
    }
    
    # Create DataFrames
    catalog_df = pd.DataFrame(catalog_data)
    support_df = pd.DataFrame(support_data)
    orders_df = pd.DataFrame(orders_data)
    profit_df = pd.DataFrame(profit_data)
    
    # Save to CSV files
    catalog_df.to_csv('catalog.csv', index=False)
    support_df.to_csv('support_kb.csv', index=False)
    orders_df.to_csv('orders.csv', index=False)
    profit_df.to_csv('profit_statement.csv', index=False)
    
    print("Sample CSV files created successfully!")
    
    return catalog_df, support_df, orders_df, profit_df


def initialize_data(force_create_sample: bool = False):
    """
    Initialize the data and vector stores.
    
    Args:
        force_create_sample: If True, create sample data even if CSV files exist
    """
    
    print("Initializing data...")
    
    # Check if CSV files exist or if we should create sample data
    csv_files = ['catalog.csv', 'support_kb.csv', 'orders.csv', 'profit_statement.csv']
    missing_files = [f for f in csv_files if not os.path.exists(f)]
    
    if missing_files or force_create_sample:
        if force_create_sample:
            print("Creating sample data (forced)...")
        else:
            print(f"Creating sample data (missing files: {missing_files})...")
        catalog_df, support_df, orders_df, profit_df = create_sample_data()
    else:
        print("Loading existing CSV files...")
        catalog_df, support_df, orders_df, profit_df = load_csv_data()
    
    # Initialize vector stores
    print("Initializing vector stores...")
    try:
        initialize_vector_stores(catalog_df, support_df, orders_df, profit_df)
        print("Vector stores initialized successfully!")
    except Exception as e:
        print(f"Error initializing vector stores: {e}")
        raise
    
    return catalog_df, support_df, orders_df, profit_df


def get_data_summary():
    """Get a summary of the loaded data."""
    
    try:
        catalog_df, support_df, orders_df, profit_df = load_csv_data()
        
        summary = {
            "catalog": {
                "records": len(catalog_df),
                "columns": list(catalog_df.columns) if not catalog_df.empty else [],
            },
            "support": {
                "records": len(support_df),
                "columns": list(support_df.columns) if not support_df.empty else [],
            },
            "orders": {
                "records": len(orders_df),
                "columns": list(orders_df.columns) if not orders_df.empty else [],
            },
            "profit_statement": {
                "records": len(profit_df),
                "columns": list(profit_df.columns) if not profit_df.empty else [],
            }
        }
        
        return summary
        
    except Exception as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import sys
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1].lower() in ['--sample', '-s']:
            # Create sample data
            create_sample_data()
        elif sys.argv[1].lower() in ['--summary', '-info']:
            # Show data summary
            summary = get_data_summary()
            print("Data Summary:")
            for dataset, info in summary.items():
                if "error" in info:
                    print(f"  {dataset}: Error - {info['error']}")
                else:
                    print(f"  {dataset}: {info['records']} records, columns: {info['columns']}")
        elif sys.argv[1].lower() in ['--init', '-i']:
            # Initialize data and vector stores
            initialize_data(force_create_sample='--force' in sys.argv)
        else:
            print("Usage:")
            print("  python data_loader.py --sample     # Create sample CSV files")
            print("  python data_loader.py --summary    # Show data summary")
            print("  python data_loader.py --init       # Initialize vector stores")
            print("  python data_loader.py --init --force  # Force recreate sample data and initialize")
    else:
        # Default: initialize data
        initialize_data()