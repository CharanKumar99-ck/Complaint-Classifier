# Complaint Classifier

Classifies CFPB consumer complaints into 5 financial product categories using TF-IDF with Logistic Regression and Linear SVM.

*Coursework project (M508 Big Data Analytics, MSc Data Science, AI & Digital Business, Gisma University of Applied Sciences).*

## Problem
Companies receive many consumer complaints, and sorting them by hand is slow. This project tests whether a machine-learning model can read the complaint text and predict the product category it belongs to (multi-class text classification).

Categories: Mortgage, Debt collection, Credit reporting, Credit card, Bank account or service.

## Data
- Source: [Consumer Complaint Database (Kaggle)](https://www.kaggle.com/datasets/selener/consumer-complaint-database), based on the CFPB Consumer Complaint Database.
- 1,282,355 records in total; 331,646 usable complaints after keeping the 5 categories and removing complaints without a text narrative.
- Balanced sample: 3,000 complaints per category (15,000 total), 80% train / 20% test.
- The data file (`rows.csv`) is not included in this repository because of its size.

## Method
1. Map related product labels into 5 categories
2. Remove records with no complaint text
3. Balanced sampling (3,000 per category, random_state=42)
4. Clean the text (lowercase, remove masked "XXXX" values and non-letters)
5. TF-IDF features (5,000 features, English stop words removed)
6. Train Logistic Regression and Linear SVM on the same split
7. Evaluate with accuracy, classification report and confusion matrix

## Results (test set, 3,000 complaints)
| Model | Accuracy |
|---|---|
| Logistic Regression | 85.8% |
| Linear SVM | 84.7% |

The most common confusions are between Credit reporting and Debt collection, and between Credit card and Bank account or service, which use similar vocabulary.

## How to run
1. Download `rows.csv` from the Kaggle link above and put it in the same folder as the notebook.
2. Install the libraries: `pip install pandas scikit-learn matplotlib seaborn jupyter`
3. Open `ComplaintClassifier.ipynb` in Jupyter and run all cells. Loading the file can take a few minutes.

## Limitations
- Many complaints have no text narrative and could not be used.
- The test set is balanced, so it does not reflect the real distribution of complaints.
- TF-IDF is limited to 5,000 features.
- Results come from one train-test split, and no baseline or cross-validation was run.

## Planned improvements
- Add a baseline (most-frequent class)
- 5-fold cross-validation for both models
- Error analysis: misclassified examples and top words per category
