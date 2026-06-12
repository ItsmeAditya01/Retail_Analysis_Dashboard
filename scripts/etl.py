"""
ETL & Database Setup
This script performs Extract, Transform, Load operations:
1. Reads raw CSV data
2. Cleans column headers and data
3. Handles missing values
4. Loads data into SQL database
"""

import os
import re
import sys
import pandas as pd
import numpy as np
from datetime import datetime
import logging
from sqlalchemy import text

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from database.db_config import get_engine, get_connection_string


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('etl_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class ETLPipeline:
    """
    ETL Pipeline for customer sales data.
    
    Handles extraction from CSV, transformation/cleaning, and loading to database.
    """
    
    def __init__(self, raw_data_path, table_name='sales_transactions'):
        """
        Initialize ETL Pipeline.
        
        Args:
            raw_data_path (str): Path to raw CSV file
            table_name (str): Target database table name
        """
        self.raw_data_path = raw_data_path
        self.table_name = table_name
        self.df = None
        self.cleaned_df = None
        
    def extract(self):
        """
        Extract data from CSV file.
        
        Returns:
            pd.DataFrame: Raw data
        """
        logger.info(f"Extracting data from {self.raw_data_path}")
        
        try:
            # Read CSV file
            self.df = pd.read_csv(self.raw_data_path, encoding='utf-8')
            logger.info(f"Successfully loaded {len(self.df)} records")
            logger.info(f"Columns: {list(self.df.columns)}")
            
            return self.df
        
        except FileNotFoundError:
            logger.error(f"File not found: {self.raw_data_path}")
            raise
        except Exception as e:
            logger.error(f"Error reading CSV: {str(e)}")
            raise
    
    def transform(self):
        """
        Transform and clean the data.
        
        Steps:
        1. Clean column headers (snake_case)
        2. Handle missing values
        3. Convert data types
        4. Remove duplicates
        5. Filter invalid records
        
        Returns:
            pd.DataFrame: Cleaned data
        """
        logger.info("Starting data transformation...")
        
        if self.df is None:
            raise ValueError("No data to transform. Run extract() first.")
        
        # Create a copy for transformation
        self.cleaned_df = self.df.copy()
        
        # Step 1: Clean column headers
        logger.info("Cleaning column headers...")
        # debugger starts here to check original columns
        cleaned_cols = self._clean_column_names(self.cleaned_df.columns)
        logger.info(f"Original columns count: {len(self.cleaned_df.columns)}")
        logger.info(f"Cleaned columns count: {len(cleaned_cols)}")
        logger.info(f"Cleaned columns preview: {cleaned_cols}")
        self.cleaned_df.columns = cleaned_cols
        #debugger ends here

        self.cleaned_df.columns = self._clean_column_names(self.cleaned_df.columns)
        logger.info(f"Cleaned columns: {list(self.cleaned_df.columns)}")
        
        # Step 2: Handle missing values
        logger.info("Handling missing values...")
        initial_nulls = self.cleaned_df.isnull().sum()
        logger.info(f"Initial null counts:\n{initial_nulls[initial_nulls > 0]}")
        
        # Fill numerical columns with 0
        numerical_cols = ['quantity', 'unit_price', 'customer_id']
        for col in numerical_cols:
            if col in self.cleaned_df.columns:
                self.cleaned_df[col] = self.cleaned_df[col].fillna(0)
        
        # Fill text columns with 'Unknown'
        text_cols = ['description', 'country']
        for col in text_cols:
            if col in self.cleaned_df.columns:
                self.cleaned_df[col] = self.cleaned_df[col].fillna('Unknown')
        
        # Fill invoice_no and stock_code with placeholder
        if 'invoice_no' in self.cleaned_df.columns:
            self.cleaned_df['invoice_no'] = self.cleaned_df['invoice_no'].fillna('UNKNOWN')
        if 'stock_code' in self.cleaned_df.columns:
            self.cleaned_df['stock_code'] = self.cleaned_df['stock_code'].fillna('UNKNOWN')
        
        final_nulls = self.cleaned_df.isnull().sum()
        logger.info(f"Final null counts:\n{final_nulls[final_nulls > 0]}")
        
        # Step 3: Convert data types
        logger.info("Converting data types...")
        
        # Convert InvoiceDate to datetime
        if 'invoice_date' in self.cleaned_df.columns:
            try:
                self.cleaned_df['invoice_date'] = pd.to_datetime(
                    self.cleaned_df['invoice_date'],
                    format='%Y-%m-%d %H:%M:%S',
                    errors='coerce'
                )
                # Fill any failed conversions with a default date
                if self.cleaned_df['invoice_date'].isnull().any():
                    logger.warning(f"Found {self.cleaned_df['invoice_date'].isnull().sum()} invalid dates")
                    self.cleaned_df['invoice_date'] = self.cleaned_df['invoice_date'].fillna(
                        pd.Timestamp('2010-01-01')
                    )
            except Exception as e:
                logger.error(f"Error converting invoice_date: {str(e)}")
        
        # Ensure quantity is integer
        if 'quantity' in self.cleaned_df.columns:
            self.cleaned_df['quantity'] = self.cleaned_df['quantity'].astype(int)
        
        # Ensure unit_price is float
        if 'unit_price' in self.cleaned_df.columns:
            self.cleaned_df['unit_price'] = self.cleaned_df['unit_price'].astype(float)
        
        # Ensure customer_id is float (nullable)
        if 'customer_id' in self.cleaned_df.columns:
            self.cleaned_df['customer_id'] = self.cleaned_df['customer_id'].astype(float)
        
        # Step 4: Remove duplicates
        logger.info("Removing duplicates...")
        initial_records = len(self.cleaned_df)
        self.cleaned_df = self.cleaned_df.drop_duplicates()
        duplicates_removed = initial_records - len(self.cleaned_df)
        logger.info(f"Removed {duplicates_removed} duplicate records")
        
        # Step 5: Filter invalid records
        logger.info("Filtering invalid records...")
        
        # Remove records with negative quantity or price
        invalid_mask = (
            (self.cleaned_df['quantity'] < 0) | 
            (self.cleaned_df['unit_price'] < 0)
        )
        invalid_count = invalid_mask.sum()
        
        if invalid_count > 0:
            logger.warning(f"Found {invalid_count} records with negative values")
            self.cleaned_df = self.cleaned_df[~invalid_mask]
        
        # Data quality summary
        logger.info("=" * 50)
        logger.info("Data Quality Summary:")
        logger.info(f"Total records after cleaning: {len(self.cleaned_df)}")
        logger.info(f"Date range: {self.cleaned_df['invoice_date'].min()} to {self.cleaned_df['invoice_date'].max()}")
        logger.info(f"Unique customers: {self.cleaned_df['customer_id'].nunique()}")
        logger.info(f"Unique products: {self.cleaned_df['stock_code'].nunique()}")
        logger.info(f"Countries: {self.cleaned_df['country'].nunique()}")
        logger.info("=" * 50)
        
        return self.cleaned_df
    
    def load(self, if_exists='replace', chunksize=10000):
        """
        Load cleaned data into SQL database.
        
        Args:
            if_exists (str): How to behave if table exists ('replace', 'append', 'fail')
            chunksize (int): Number of rows to write at a time
            
        Returns:
            bool: True if successful
        """
        logger.info(f"Loading data to database table: {self.table_name}")
        
        if self.cleaned_df is None:
            raise ValueError("No cleaned data to load. Run transform() first.")
        
        try:
            # Get database engine
            engine = get_engine()
            
            # Log connection details
            logger.info(f"Database connection: {get_connection_string()}")
            
            # Load data to SQL
            logger.info(f"Writing {len(self.cleaned_df)} records to database...")
            
            self.cleaned_df.to_sql(
                name=self.table_name,
                con=engine,
                if_exists=if_exists,
                index=False,
                chunksize=chunksize,
                method='multi'  # Use multi-row INSERT for better performance
            )
            
            logger.info(f"✓ Successfully loaded {len(self.cleaned_df)} records to {self.table_name}")
            
            # Verify the load
            with engine.connect() as conn:
                result = conn.execute(text(f"SELECT COUNT(*) FROM {self.table_name}"))
                count = result.fetchone()[0]
                logger.info(f"✓ Verified: {count} records in database")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading data to database: {str(e)}")
            raise
    
    def run(self, if_exists='replace'):
        """
        Run the complete ETL pipeline.
        
        Args:
            if_exists (str): How to behave if table exists
            
        Returns:
            pd.DataFrame: Cleaned data
        """
        logger.info("=" * 50)
        logger.info("Starting ETL Pipeline")
        logger.info("=" * 50)
        
        start_time = datetime.now()
        
        try:
            # Extract
            self.extract()
            
            # Transform
            self.transform()
            
            # Load
            self.load(if_exists=if_exists)
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            logger.info("=" * 50)
            logger.info(f"✓ ETL Pipeline completed successfully in {duration:.2f} seconds")
            logger.info("=" * 50)
            
            return self.cleaned_df
            
        except Exception as e:
            logger.error(f" ETL Pipeline failed: {str(e)}")
            raise
    
    @staticmethod
    def _clean_column_names(columns):
        """
        Clean column names to snake_case.
        
        Args:
            columns: DataFrame columns
            
        Returns:
            list: Cleaned column names
        """
        cleaned = []
        # below is og
        # for col in columns:

        for col in columns:
             col = str(col)

            # # Convert to lowercase
            # col = col.lower()
            # # Replace spaces and special characters with underscore
            # col = col.replace(' ', '_').replace('-', '_').replace('.', '_')
            # # Remove multiple consecutive underscores
            # while '__' in col:
            #     col = col.replace('__', '_')
            # # Remove leading/trailing underscores
            # col = col.strip('_')
            # cleaned.append(col)

            # this changed to handle camelCase and PascalCase as well
             col = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', col)

            # Lowercase
             col = col.lower()

            # Replace special chars
             col = re.sub(r'[^\w]+', '_', col)

            # Remove extra underscores
             col = re.sub(r'_+', '_', col).strip('_')

             cleaned.append(col)
        
        return cleaned


def main():
    """
    Main function to run ETL pipeline.
    """
    # Configuration
    RAW_DATA_PATH = os.path.join('data', 'raw', 'sales_data.csv')
    
    # Check if file exists
    if not os.path.exists(RAW_DATA_PATH):
        logger.error(f"Raw data file not found: {RAW_DATA_PATH}")
        logger.info("Please ensure your CSV file is located at: data/raw/sales_data.csv")
        return
    
    # Initialize and run ETL pipeline
    etl = ETLPipeline(raw_data_path=RAW_DATA_PATH)
    
    try:
        cleaned_data = etl.run(if_exists='replace')
        
        # Optionally save cleaned data to CSV for backup
        output_path = os.path.join('data', 'processed', 'cleaned_sales_data.csv')
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cleaned_data.to_csv(output_path, index=False)
        logger.info(f"Cleaned data also saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
