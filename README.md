CreditWise Loan System

Machine Learning based loan approval prediction for SecureTrust Bank

Applied Project | B.Tech AI, 3rd Year | School of AI, Galgotias University | Session 2026-27

Overview

SecureTrust Bank offers personal and home loans across urban and rural India. Loan officers currently verify each application by hand (income proofs, employment, credit history), which is slow, biased and inconsistent. This causes two problems:

Good customers get rejected, so the bank loses business.
High-risk customers get approved, so the bank takes losses.

CreditWise is a supervised machine learning system that learns from historical applications and predicts whether a loan should be Approved or Rejected before final human verification.

Dataset
Item	Detail
Records	1,000 applicants
Columns	20 (18 features + Applicant_ID + target)
Target	Loan_Approved (1 = Approved, 0 = Rejected)
Class balance	About 70% Rejected / 30% Approved (702 / 298 after imputation)
Missing values	50 per column (5%)
Column	Description
Applicant_ID	Unique applicant ID (dropped before training)
Applicant_Income / Coapplicant_Income	Monthly income of applicant / co-applicant
Employment_Status	Salaried / Self-employed / Contract / Unemployed
Age, Marital_Status, Dependents, Gender	Personal details
Credit_Score	Credit bureau score
Existing_Loans	Number of running loans
DTI_Ratio	Debt-to-income ratio
Savings, Collateral_Value	Savings balance, value of collateral
Loan_Amount, Loan_Term	Amount requested, duration in months
Loan_Purpose	Home / Education / Personal / Business / Car
Property_Area	Urban / Semi-urban / Rural
Education_Level	Graduate / Not Graduate
Employer_Category	Government / Private / MNC / Business / Unemployed
Loan_Approved	Target
Workflow
Data Collection -> Preprocessing -> Feature Selection -> Model Training -> Evaluation -> Prediction
Preprocessing
Missing values: mean imputation for numeric columns, most-frequent for categorical (SimpleImputer).
Encoding: LabelEncoder for education and target; OneHotEncoder (drop first) for the 6 nominal columns.
Scaling: StandardScaler on numeric features (used for Logistic Regression and KNN).
Feature handling: dropped Applicant_ID; reviewed the correlation heatmap.
Split: 80:20 train-test, random_state = 42 (stratified for Decision Tree and Random Forest).
Models and why we used them
Model	Why we used it	Result
Logistic Regression	Simple, fast, interpretable baseline for a yes/no outcome	Good baseline, beaten by tree models
K-Nearest Neighbors (k=1)	Checks whether similar applicants got similar decisions	Weakest; k=1 memorises noise
Decision Tree	Splits on cut-offs like a loan officer (credit score above X, DTI below Y); easy to explain	Best accuracy, precision and F1
Random Forest (100 trees)	Many trees voting reduces overfitting and gives feature importance	Highest recall, best ROC-AUC
Results (test set, 200 applicants)
Model	Accuracy	Precision	Recall	F1-score
Logistic Regression	86%	79%	75%	77%
KNN (k=1)	59.5%	34.3%	38.3%	36.2%
Decision Tree	92.0%	82.4%	93.3%	87.5%
Random Forest	91.5%	78.7%	98.3%	87.4%

ROC-AUC: Random Forest 0.94, Decision Tree 0.92.

Confusion matrices (rows = actual, columns = predicted):

	Decision Tree		Random Forest	
	Rejected	Approved	Rejected	Approved
Actual Rejected	128	12	124	16
Actual Approved	4	56	1	59

Which model to pick? Decision Tree is best overall. Random Forest is nearly equal on F1 and is the safer choice if wrongly rejecting a good customer costs the bank more than wrongly approving a risky one.

Key findings
Credit score is decisive: no applicant below 650 was approved; above 650 roughly half were.
DTI ratio works against approval (correlation with approval about -0.44).
Random Forest feature importance: Credit_Score 32.6% and DTI_Ratio 31.1% together account for about 64%.
Gender, area and education show little effect.
How to run
Clone the repository and open CreditwiseLoanSystemProject.ipynb in Google Colab or Jupyter.
Make sure the dataset is named loan approval data.csv (the notebook reads this file name).
In Colab, run the upload cell and select the CSV. In Jupyter, remove the google.colab upload cell and place the CSV next to the notebook.
Run all cells.

Requirements: Python 3, pandas, numpy, matplotlib, seaborn, scikit-learn.

bash
pip install pandas numpy matplotlib seaborn scikit-learn
Repository structure
.
├── CreditwiseLoanSystemProject.ipynb   # Full pipeline: EDA, preprocessing, models, evaluation
├── loan approval data.csv              # Dataset
├── CreditWise_Loan_System_Presentation.pptx   # Project presentation
└── README.md
Limitations
Small dataset (1,000 records) with 5% missing values filled by mean / mode.
Imbalanced target (about 70:30) and a single train-test split; no cross-validation or hyperparameter tuning yet.
Imputation is applied before the split, which can leak a little information; fitting it on the training set only would be stricter.
Logistic Regression was evaluated on a non-stratified split, so its comparison is not perfectly like-for-like.
Notebook only; no web interface yet.
Future scope
Collect more data; add cross-validation and GridSearch tuning.
Handle class imbalance (class weights, SMOTE).
Add explainability (SHAP) and a fairness audit by gender and area.
Deploy as a Streamlit / Flask web app with real-time scoring.
Team
Team: [Team Name]
Members: [Name 1 (Adm No.)], [Name 2 (Adm No.)]
Faculty Guide: [Guide Name]

School of AI, Galgotias University | Session 2026-27

This model is a decision-support tool. A human loan officer makes the final decision.
