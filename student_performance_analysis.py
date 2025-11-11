import pandas as pd # type: ignore
import matplotlib.pyplot as plt #type:ignore
import seaborn as sns #type:ignore
from sklearn.preprocessing import OneHotEncoder, StandardScaler    # pyright: ignore[reportMissingModuleSource]
from sklearn.model_selection import train_test_split # pyright: ignore[reportMissingModuleSource]
from sklearn.linear_model import LinearRegression # pyright: ignore[reportMissingModuleSource]
from sklearn.metrics import mean_squared_error, r2_score # pyright: ignore[reportMissingModuleSource]
from scipy.stats import f_oneway, chi2_contingency # type: ignore

# Part A: Data Loading & Preprocessing
# Load the student performance dataset from CSV file
student_performance_data = pd.read_csv('Math-Students.csv')
print("Dataset shape:", student_performance_data.shape)

# Create new features to enhance predictive power
# Calculate average of first two period grades as an early performance indicator
student_performance_data['average_first_two_grades'] = (student_performance_data['G1'] + student_performance_data['G2']) / 2
# Create binary indicator for passing students (G3 >= 10)
student_performance_data['is_passing_student'] = (student_performance_data['G3'] >= 10).astype(int)
# Create interaction feature between study time and absences
student_performance_data['study_time_absence_interaction'] = student_performance_data['studytime'] * student_performance_data['absences']
# Create interaction feature between past failures and absences
student_performance_data['failures_absence_interaction'] = student_performance_data['failures'] * student_performance_data['absences']

# Encode categorical variables using one-hot encoding
categorical_columns = ['school', 'sex', 'address', 'famsize', 'Pstatus', 'Mjob', 'Fjob', 'reason', 'guardian',
                      'schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
categorical_encoder = OneHotEncoder(sparse_output=False, drop='first')
encoded_categorical_features = categorical_encoder.fit_transform(student_performance_data[categorical_columns])
encoded_categorical_dataframe = pd.DataFrame(encoded_categorical_features, columns=categorical_encoder.get_feature_names_out(categorical_columns))
# Drop original categorical columns and concatenate encoded ones
student_performance_data = student_performance_data.drop(categorical_columns, axis=1)
student_performance_data = pd.concat([student_performance_data, encoded_categorical_dataframe], axis=1)

# Store a copy of the data before scaling for statistical tests that need original values
original_student_data = student_performance_data.copy()

# Scale numeric features to standardize them for better model performance
numeric_feature_columns = ['age', 'Medu', 'Fedu', 'traveltime', 'studytime', 'failures', 'famrel', 'freetime',
                          'goout', 'Dalc', 'Walc', 'health', 'absences', 'G1', 'G2', 'G3', 'average_first_two_grades', 
                          'study_time_absence_interaction', 'failures_absence_interaction']
numeric_feature_scaler = StandardScaler()
student_performance_data[numeric_feature_columns] = numeric_feature_scaler.fit_transform(student_performance_data[numeric_feature_columns])

# Part B: First EDA
# Display descriptive statistics for key variables
print("\nDescriptive Statistics:")
print(student_performance_data[['G1', 'G2', 'G3', 'studytime']].describe())

# Create distribution plots for each grade period
grade_distribution_figure, grade_distribution_axes = plt.subplots(1, 3, figsize=(12, 4))
for grade_index, grade_column in enumerate(['G1', 'G2', 'G3']):
    sns.histplot(student_performance_data[grade_column], kde=True, ax=grade_distribution_axes[grade_index])
    grade_distribution_axes[grade_index].set_title(f'{grade_column} Distribution')
plt.tight_layout()
plt.savefig('grade_distributions.png')
plt.close()

# Create bar plots showing relationship between parental education and final grades
parental_education_figure, parental_education_axes = plt.subplots(1, 2, figsize=(10, 4))
student_performance_data.groupby('Medu')['G3'].mean().plot(kind='bar', ax=parental_education_axes[0], title="Mother's Education vs G3")
student_performance_data.groupby('Fedu')['G3'].mean().plot(kind='bar', ax=parental_education_axes[1], title="Father's Education vs G3")
plt.tight_layout()
plt.savefig('parental_education.png')
plt.close()

# Create correlation heatmap to visualize relationships between numeric features
numeric_feature_correlations = student_performance_data[numeric_feature_columns].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(numeric_feature_correlations, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('correlation_heatmap.png')
plt.close()

# Print key correlations with final grade
print("\nKey correlations with G3:")
print(f"G1-G3: {numeric_feature_correlations.loc['G1', 'G3']:.3f}")
print(f"G2-G3: {numeric_feature_correlations.loc['G2', 'G3']:.3f}")
print(f"Study time-G3: {numeric_feature_correlations.loc['studytime', 'G3']:.3f}")

# Part C: Feature Engineering (already done above)
# List the engineered features created during preprocessing
print("\nFeatures created: average_first_two_grades, is_passing_student, study_time_absence_interaction, failures_absence_interaction")

# Part D: Statistical Tests
# Perform ANOVA to test if study time significantly affects final grades
study_time_grade_groups = [group['G3'].values for group_name, group in original_student_data.groupby('studytime')]
anova_f_statistic, anova_p_value = f_oneway(*study_time_grade_groups)
print(f"\nANOVA - Study time effect: F={anova_f_statistic:.3f}, p={anova_p_value:.3f}")

# Perform Chi-square test to check association between internet access and passing
internet_pass_contingency_table = pd.crosstab(original_student_data['internet'], original_student_data['is_passing_student'])
chi_square_statistic, chi_square_p_value, _, _ = chi2_contingency(internet_pass_contingency_table)
print(f"Chi-square - Internet vs Pass: chi2={chi_square_statistic:.3f}, p={chi_square_p_value:.3f}")

# Create visualizations for the statistical test results
statistical_test_figure, statistical_test_axes = plt.subplots(1, 2, figsize=(10, 4))
sns.boxplot(data=original_student_data, x='studytime', y='G3', ax=statistical_test_axes[0])
statistical_test_axes[0].set_title(f'Study Time vs G3 (p={anova_p_value:.3f})')
internet_pass_rate = original_student_data.groupby('internet')['is_passing_student'].mean()
internet_pass_rate.plot(kind='bar', ax=statistical_test_axes[1], title=f'Internet vs Pass Rate (p={chi_square_p_value:.3f})')
plt.tight_layout()
plt.savefig('statistical_tests.png')
plt.close()

# Part E: Machine Learning
# Prepare features and target for modeling
predictor_features = student_performance_data.drop(['G3', 'is_passing_student'], axis=1)
target_final_grades = original_student_data['G3']

# Split data into training and testing sets
features_train, features_test, grades_train, grades_test = train_test_split(
    predictor_features, target_final_grades, test_size=0.2, random_state=42
)

# Train a linear regression model
linear_regression_model = LinearRegression()
linear_regression_model.fit(features_train, grades_train)
# Make predictions on test set
predicted_grades = linear_regression_model.predict(features_test)

# Calculate model performance metrics
root_mean_squared_error = mean_squared_error(grades_test, predicted_grades, squared=False)
coefficient_of_determination = r2_score(grades_test, predicted_grades)

print("\nModel Performance:")
print(f"RMSE: {root_mean_squared_error:.3f}")
print(f"R²: {coefficient_of_determination:.3f}")

# Analyze feature importance based on regression coefficients
feature_importance_analysis = pd.DataFrame({
    'feature_name': predictor_features.columns,
    'regression_coefficient': linear_regression_model.coef_
}).sort_values('regression_coefficient', key=abs, ascending=False)
print("\nTop 5 Important Features:")
print(feature_importance_analysis.head(5))

# Create visualizations for model evaluation
model_evaluation_figure, model_evaluation_axes = plt.subplots(1, 2, figsize=(10, 4))
model_evaluation_axes[0].scatter(grades_test, predicted_grades, alpha=0.6)
model_evaluation_axes[0].plot([grades_test.min(), grades_test.max()], [grades_test.min(), grades_test.max()], 'r--')
model_evaluation_axes[0].set_xlabel('Actual Grades')
model_evaluation_axes[0].set_ylabel('Predicted Grades')
model_evaluation_axes[0].set_title(f'Actual vs Predicted (R²={coefficient_of_determination:.3f})')

feature_importance_analysis.head(10)['regression_coefficient'].plot(kind='barh', ax=model_evaluation_axes[1])
model_evaluation_axes[1].set_title('Feature Importance')
plt.tight_layout()
plt.savefig('model_evaluation.png')
plt.close()

print(f"\nAnalysis complete. Model explains {coefficient_of_determination:.1%} of grade variance.")
