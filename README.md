# Predicting Movie Box Office Revenue

**Module:** LDS7003M – Artificial Intelligence and Machine Learning  
**Group project:** Abishkar Joshi, Barsha Adhikary, Nabina Thapa and Samikshya Tharu

## Project overview

This project predicts movie box office revenue using supervised machine learning. It uses information that can be available before a film's release, such as production budget, runtime, genre, production details and release timing.

Audience ratings, vote counts and popularity are explored during exploratory data analysis (EDA) but excluded from the models to reduce the risk of post-release data leakage. The notebook presents the complete workflow, from data exploration and preparation to baseline modelling, feature selection, hyperparameter tuning and final evaluation.

## Repository structure

```text
Movie Box Office Revenue Prediction/
├── code/
│   └── Movie_Box_Office_Revenue.ipynb
├── data/
│   └── movies_raw.csv
├── README.md
└── requirements.txt
```

A separate `outputs/` folder is generated when the notebook exports the cleaned datasets.

## Data

- **Source:** Christiawan (2026), _TMDB Raw Movie Dataset (2010–2025) – 17,978 Records_, Zenodo.
- **Dataset:** [TMDB Raw Movie Dataset](https://doi.org/10.5281/zenodo.21920642)
- **File:** `data/movies_raw.csv` (17,978 rows × 16 columns).
- **Target variable:** `revenue` (movie box office earnings in US dollars).
- **Modelling dataset:** 6,777 movies with reported revenue; 4,090 also have reported budgets.

Zero values in budget, revenue and runtime are treated as potentially missing or unreported values. Records without revenue are excluded because their target is unknown. Median imputation retains records with missing predictor values. Budget deletion is also evaluated for comparison.

## Technologies and libraries

- Python 3 and Jupyter Notebook / Google Colab
- Pandas and NumPy for data manipulation and numerical computation
- Matplotlib and Seaborn for data visualisation
- Scikit-learn for preprocessing, pipelines, regression, feature selection, cross-validation, tuning and evaluation

## Installation and execution

### Local Jupyter Notebook

1. Extract the ZIP or clone the repository.
2. Open a terminal in the project root.
3. Install the required libraries:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

5. Open `code/Movie_Box_Office_Revenue.ipynb` and run all cells in order.

### Google Colab

1. Upload `code/Movie_Box_Office_Revenue.ipynb` to Google Colab.
2. Upload `data/movies_raw.csv` through Colab's Files panel, keeping the filename unchanged.
3. If a dependency is missing, install it with `!pip install pandas numpy matplotlib seaborn scikit-learn`.
4. Run all cells in order. Grid search may take several minutes depending on the runtime.

## Machine learning workflow

1. **EDA and preprocessing:** examine distributions, missing values, outliers, trends and correlations; engineer release-date, genre, language and production features.
2. **Initial modelling (Part 2):** use eight pre-release predictors: budget, runtime, release year, release month, genre count, production company count, country count and language count. Compare Multiple Linear Regression, Lasso Regression and Random Forest Regression.
3. **Validation:** split 6,777 records into 5,421 training and 1,356 test movies (80:20, random state 42). Use five-fold cross-validation on the training set, fitting preprocessing within each fold. Compare training and validation R² to identify overfitting.
4. **Missing-budget comparison:** compare median imputation and budget deletion on the same validation records with known budgets.
5. **Optimisation (Part 3):** compare raw and logarithmic revenue transformations and expanded feature sets; investigate RFE and RFECV; tune Lasso and Random Forest with GridSearchCV.
6. **Final evaluation:** assess the chosen models on the independent test set and examine residuals, prediction plots and permutation importance.

## Evaluation metrics

- **R² (coefficient of determination):** measures the proportion of revenue variation explained by the model. Higher is better.
- **RMSE (root mean squared error):** measures error in dollars and gives larger errors more weight. Lower is better.
- **MAE (mean absolute error):** average absolute prediction error in dollars. Lower is better.
- **R² (log scale):** evaluates predictions after applying the log1p transformation to actual and predicted revenue.

## Key results

Final test-set performance (1,356 held-out movies, as recorded in the notebook):

| Model             |         R² |        RMSE ($) |        MAE ($) | R² (log scale) |
| ----------------- | ---------: | --------------: | -------------: | -------------: |
| Random Forest     | **0.5728** | **108,454,500** | **35,822,750** |     **0.5608** |
| Linear Regression |     0.4579 |     122,175,800 |     41,250,220 |         0.5116 |
| Lasso Regression  |     0.4553 |     122,464,500 |     41,277,710 |         0.5114 |

The tuned Random Forest gives the strongest final test performance, explaining approximately 57.28% of the observed variation in revenue. It also has the lowest RMSE and MAE. In the initial comparison, the linear models generalise more consistently than the untuned Random Forest, which shows a substantial training–validation gap.

## Limitations

Missing financial records can introduce selection bias, and median imputation reduces budget variability. Predictions are uncertain, especially for films with unusually high revenue. The random split measures generalisation to randomly held-out movies rather than future releases specifically. Predictions should support, rather than replace, informed decision-making.

## Conclusion

The project demonstrates a complete regression workflow using pre-release movie information. Careful handling of missing data, comparison of models, feature engineering and tuning improve the analysis. Random Forest performs best on the held-out data, while Linear Regression and Lasso provide simpler and more interpretable reference models.

## GitHub repository

[Project repository (placeholder)](https://github.com/your-username/movie-box-office-revenue-prediction)

Replace this sample URL with the actual repository link before submission.
