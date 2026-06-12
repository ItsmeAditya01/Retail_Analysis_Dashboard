# Retail Sales Analysis

## Overview

Retail Sales Analysis is a data analytics and machine learning project designed to extract actionable business insights from retail transaction data. The project performs end-to-end data processing, customer segmentation, sales forecasting, and interactive visualization through a dashboard.

The dataset was collected from Kaggle, transformed using ETL processes, stored in a MySQL database, and analyzed using Python-based data science tools.

---

## Objectives

* Analyze retail sales performance and customer behavior.
* Segment customers based on purchasing patterns using RFM analysis.
* Forecast future sales using historical sales data.
* Provide business insights through an interactive dashboard.

---

## Tech Stack

### Programming & Data Processing

* Python
* Pandas
* NumPy

### Database

* MySQL

### Machine Learning

* Scikit-learn

### Visualization & Dashboard

* Streamlit
* Plotly
* Matplotlib
* [Dashboard Screenshots](Screenshots/)

---

## Project Workflow

### 1. Data Collection

* Collected raw retail sales dataset from Kaggle.

### 2. ETL Pipeline

* Extracted raw data.
* Cleaned and transformed the dataset.
* Handled missing values and data inconsistencies.
* Loaded the processed data into a MySQL database.

### 3. Customer Segmentation

Performed RFM (Recency, Frequency, Monetary) analysis and applied K-Means clustering to categorize customers into three segments:

* High Value Customers
* Regular Customers
* At-Risk / Low Engagement Customers

This segmentation helps businesses design targeted marketing and retention strategies.

### 4. Sales Forecasting

Built a predictive model using historical sales data to forecast retail sales for the next month.

The forecasting model uses the previous year's sales trends to estimate future performance and support business planning.

### 5. Dashboard & Visualization

Developed an interactive Streamlit dashboard featuring:

* Sales trend analysis
* Customer segmentation insights
* Forecasted sales visualization
* Interactive charts and business KPIs

Visualizations were created using:

* Plotly
* Matplotlib

---

## Key Outputs

### Customer Segmentation

* Generated customer clusters using K-Means clustering.
* Classified customers into 3 meaningful business segments based on RFM metrics.

### Sales Prediction

* Predicted the upcoming month's sales using historical sales data.
* Visualized forecast results for easier interpretation.

### Data Management

* Successfully implemented ETL workflows.
* Stored cleaned and structured data in MySQL for efficient querying and analysis.

---


