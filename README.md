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

# Completed Analysis

1. Identified the 9 grocery stores in the dataset. Rows with a missing store name (25) were
labelled "Unknown" and kept, but left out of store-to-store comparisons.
2. Checked that every product is sold at every store, so each product can be compared
fairly across all stores.
3. Found that the aisle column was unreliable (every product appeared in every aisle, e.g.
chicken under personal hygiene), so I created my own categories from the product names:
Produce, Dairy & Chilled, Meat & Seafood, and Pantry & Bakery.
4. Used unit_price only and ignored discount_amount and final_amount, to compare base prices
across stores. final_amount also contained logical errors (negative values).
5. Checked for outliers using the IQR rule within each product and each store, and used a
Wilcoxon signed-rank test to show the flagged prices do not change store averages, so all
data was kept.
6. Created a price index (each price divided by that product's typical price) so stores could
be compared on the same scale regardless of which products they sold.
7. Ran a one-way ANOVA to test whether stores charge different prices for the same products
(p = 0.0958, not significant at α = 0.05).
8. Made visualizations including store price index with 95% confidence intervals and a
store × category heatmap to see if any store is consistently more expensive.
9. Trained a Linear Regression (baseline) and Random Forest (advanced) model to predict
unit_price. Both performed poorly (R² below 0), showing price cannot be predicted from
store, product, or quantity.
10. Integrated an AI assistant (Gemini through LangChain) into the Streamlit app to suggest
data cleaning steps, plots, statistical tests, machine learning models, and a conclusion.
Each suggestion was evaluated and accepted, modified, or rejected with a justification.
11. Built the full analysis as a Streamlit app with tabs, and added a button to export the
whole report as a PDF.
