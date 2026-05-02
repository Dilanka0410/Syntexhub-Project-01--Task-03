🚢 Titanic Dataset — Exploratory Data Analysis (EDA)
A Python-based exploratory data analysis of the Titanic test dataset (tested.csv), performed in a Jupyter Notebook. This project uncovers patterns and factors that influenced passenger survival.

📁 Project Structure
├── Untitled.ipynb      # Main Jupyter Notebook with full EDA
├── tested.csv          # Titanic test dataset (418 passengers)
└── README.md           # Project documentation

📊 Dataset Overview
PropertyValueRows418Columns12SourceTitanic test set (tested.csv)
Columns
ColumnTypeDescriptionPassengerIdintUnique passenger identifierSurvivedcategorySurvival (0 = No, 1 = Yes)PclasscategoryTicket class (1st, 2nd, 3rd)NameobjectPassenger nameSexcategoryGenderAgeintAge in yearsSibSpint# of siblings/spouses aboardParchint# of parents/children aboardTicketobjectTicket numberFarefloatPassenger fareCabinobjectCabin number (dropped — >70% null)EmbarkedcategoryPort of embarkation (C / Q / S)

🛠️ Libraries Used

NumPy — numerical computations
Pandas — data loading and manipulation
Matplotlib — base plotting
Seaborn — statistical visualizations


🔍 Analysis Steps
1. Data Loading & Inspection

Loaded tested.csv into a Pandas DataFrame
Reviewed first/last rows (head(), tail())
Checked shape, column names, data types, and descriptive statistics

2. Missing Value Handling
ColumnMissing CountStrategyAge86Filled with column meanFare1Filled with column meanCabin327Dropped (>70% missing)
3. Data Type Conversion
The following columns were cast to appropriate types:

Survived, Pclass, Sex, Embarked → category
Age → int

4. Univariate Analysis

Survival distribution — 266 did not survive, 152 survived
Passenger class — 3rd class: 218 | 1st class: 107 | 2nd class: 93
Gender split — Male: ~63.6% | Female: ~36.4%
Embarkation port — Southampton (S): 270 | Cherbourg (C): 102 | Queenstown (Q): 46

5. Visualizations

Count plots for Survived, Pclass, Sex, Embarked
Correlation heatmap (numerical features, coolwarm palette, 15×15 figure)


💡 Key Insights
FindingDetailFare → SurvivalPassengers who paid higher fares were more likely to survive. Lower fare correlated with lower survival chance.Class → Survival1st class passengers had the highest survival rate; 3rd class had the lowest.Embarkation → SurvivalPassengers from Cherbourg (C) had higher survival rates; those from Southampton (S) had lower rates.

▶️ Getting Started
Prerequisites
bashpip install numpy pandas matplotlib seaborn jupyter
Run the Notebook
bashjupyter notebook Untitled.ipynb
Make sure tested.csv is in the same directory as the notebook before running.

📌 Notes

This analysis uses the test split of the classic Titanic dataset (commonly found on Kaggle).
The notebook was built with Python 3.14 and Jupyter.
