# Data-Science-Project

### Dataset: https://www.kaggle.com/datasets/pratyushpuri/grocery-store-sales-dataset-in-2025-1900-record

## Project Objective:


### Dataset Description:
This comprehensive synthetic dataset contains 1,980 records from a 
multi-location grocery store chain, capturing detailed transaction data across various store 
locations, product categories, customer interactions, and promotional activities. The 
dataset spans approximately 2 years of sales data (2023-2025) and provides insights into 
customer purchasing behavior, store performance, product popularity, and promotional 
effectiveness.
Dataset Size: Total Records : 1,980 rows
Total Columns : 11 columns
(Customer_id, store_name, transaction_date, aisle, product_name, quantity, unit_price, 
total_amount, discount_amount, final_amount)

### Research Question:

Do grocery stores differ significantly in their prices for the same branded products? Are some grocery stores consistently more expensive than others across different product categories? Does the price difference between grocery stores vary by product category?

### Planned Analysis

1. Name and keep note of each grocery stores
2. Make a category for grocery items, make sure each item such as Apple exists for 
each store. Divide it using the aisles data into categories such as fruit, dairy, poultry,
etc. 
3. Make sure the items are all from the same brand or type. 
4. Make chart of average unit price of each category where for example, Apple goes 
under the category ‘fruit’.
5. Use unit_price price and remove/ignore discount_amount, I am trying to compare 
base prices of items across the stores.

## How to Run:

Just run with streamlit, please run the ai-assisted.py
The codes are all connected from there. 

 Use: streamlit run code\ai-assisted.py
 or
 what I used: python -m streamlit run "file location of ai-assisted.py"
