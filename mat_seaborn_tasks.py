import pandas as pd 
import seaborn as sns
import numpy as np
import sys 
import matplotlib  
matplotlib.use("QtAgg")

import matplotlib.pyplot as plt

company_data = {
    'Name': ['Rahul', 'Pooja', 'Amit', 'Sneha', 'Vikram', 'Neha', 'Rohit', 'Anjali', 'Suresh', 'Kavita', 'Deepak ', 'Priya', 'Manish', 'Swati', 'Karan'],
    'Department': ['IT', 'HR', 'IT', 'Sales', 'IT', 'HR', 'Sales', 'IT', 'HR', 'Sales', 'IT', 'Sales', 'HR', 'IT ', 'Sales'],
    'Gender': ['Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male', 'Female', 'Male'],
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 4, 7, 9],
    'Salary': [25000, 32000, 42000, 48000, 62000, 65000, 72000, 85000, 88000, 95000, 115000, 120000, 52000, 79000, 91000],
    'Projects': [2, 3, 4, 5, 7, 6, 8, 9, 10, 11, 14, 13, 5, 8, 10],
    'Rating': [3.2, 3.5, 3.8, 4.0, 4.2, 4.1, 4.5, 4.7, 4.6, 4.8, 4.9, 4.8, 3.9, 4.4, 4.6]
}

df = pd.DataFrame(company_data)


#                                QUESTION 01: EXPERIENCE VS SALARY CAREER TRAJECTORY

#Task 1.1 Pandas/NumPy Prep Sort df by 'Experience' in ascending order. Verify zero NaN values exist.

sorting = df.sort_values(by='Experience', ascending=True)
print(sorting)
print("="*64)

print("Missing values in each column:")
print(df.isnull().sum())
print("="*64)

#                            -------------------------------------------------

#  Task 1.2 Core Plot Generate sns.lineplot(data=df, x='Experience', y='Salary').

# Task 1.3 Hue & Styling Add hue='Gender' with markers=True to compare Male vs Female trajectory lines.

# Task 1.4 Canvas & Layout Set sns.set_theme(style='whitegrid'), title='Task 01: Experience vs Salary Growth', ylabel='Salary (INR)'.


plt.figure(figsize=(7,4))
sns.set_theme(style="whitegrid")
sns.lineplot(data=df, x='Experience', y='Salary',hue="Gender",marker="s",markers=True,style="Gender")
plt.title(" 'Task 01: Experience vs Salary Growth', ylabel='Salary (INR)'. ")
plt.xlabel("Expirence",fontsize=14)
plt.ylabel("salary",fontsize=14)
plt.show()
plt.close()

#--------------------------------------------------------------------------------------------------------------------------------------------------------

#                           QUESTION 02: PERFORMANCE RATING VS EXPERIENCE MULTI-VARIABLE

# Task 2.1 Feature Engineering Use np.where(df['Rating'] >= 4.5, 'Eligible', 'Not Eligible') to create 'Bonus_Status' column

df['Bonus_Status'] = np.where(df['Rating'] >= 4.5, 'Eligible', 'Not Eligible')

print("\nBonus Status:")
print(df[['Name', 'Rating', 'Bonus_Status']])
print("="*64)

#                    --------------------------------------------------

# Task 2.2 Core Plot Generate sns.scatterplot(data=df, x='Experience', y='Rating'). 

# Task 2.3 4-D Visualization Map hue='Department' (palette='Set1') and size='Salary' with size range (40, 250).

# Task 2.4 Canvas & Legend Position legend outside plot bbox_to_anchor=(1.05, 1). Set y-limit to (3.0, 5.2).

plt.figure(figsize=(7,4))
sns.scatterplot(data=df, x='Experience', y='Rating',hue="Department", palette="Set1", size="Salary",sizes=(40,250))

plt.title('Task 02: Performance Rating vs Experience')
plt.xlabel('Experience (Years)')
plt.ylabel('Performance Rating')

plt.ylim(3.0, 5.2)

plt.legend(
    bbox_to_anchor=(1.05, 1),
    loc='upper left',
    title='Department / Salary'
)

plt.tight_layout()
plt.show()
plt.close()

#------------------------------------------------------------------------------------------------------------------------------

#                           QUESTION 03: COMPLETED PROJECTS VS SALARY PREDICTIVE TREND

# Task 3.1 Statistical Metric : Compute Pearson correlation coefficient df['Projects'].corr(df['Salary']) and print it.

correlation = df["Projects"].corr(df["Salary"])
print(f"the personal corellation : {correlation}")
print("="*64)

#                    -----------------------------------------------------

# Task 3.2  Core Plot   Render sns.regplot(data=df, x='Projects', y='Salary', ci=95).
# Task 3.3 Aesthetics  scatter points in 'navy' (alpha=0.7) and the fitted trendline in 'crimson' (lw=2).

sns.set_theme(style='whitegrid')
plt.figure(figsize=(7,4))
sns.regplot(data=df,x='Projects', y='Salary', ci=95, scatter_kws={'color': 'navy', 'alpha': 0.7},  line_kws={'color': 'crimson', 'lw': 2})


#                   ------------------------------------------------------------------

# Task 3.4   Grid & Labels  Add plt.grid(True, linestyle='--', alpha=0.5). Label axes clearly with units.

plt.grid(True, linestyle='--', alpha=0.5)
plt.title("Projects vs Salary")
plt.xlabel("Number of Completed Projects")
plt.ylabel("Salary (INR)")

plt.show()
plt.close()


#-----------------------------------------------------------------------------------------------------------------------------------

#                               QUESTION 04: DEPARTMENT-WISE AVERAGE SALARY BY GENDER

# Task 4.1 Pandas Aggregation Compute df.groupby(['Department', 'Gender'])['Salary'].mean() and print the summary table.

summary = df.groupby(['Department', 'Gender'])['Salary'].mean()

print("Department-wise Average Salary by Gender:")
print(summary)
print("="*64)

#                        -------------------------------------------------------------

# # Task 4.2 Core Plot Create sns.barplot(data=df, x='Department', y='Salary', hue='Gender').
# # Task 4.3 Styling & Cleanliness Apply palette='Set2' and pass errorbar=None to eliminate error whiskers for clean bars.


plt.figure(figsize=(9, 5))

ax = sns.barplot(
    data=df,
    x='Department',
    y='Salary',
    hue='Gender',
    palette='Set2',
    errorbar=None
)

#                 -----------------------------------------------------------------------------

# # Task 4.4 Value Annotations Add text labels on top of each bar showing the exact average salary rounded to 0 decimals.

for container in ax.containers:
    ax.bar_label(container, fmt='%.0f')


plt.title('Department-wise Average Salary by Gender')
plt.xlabel('Department')
plt.ylabel('Average Salary')
plt.legend(title='Gender')

plt.tight_layout()
plt.show()
plt.close()


#---------------------------------------------------------------------------------------------------------------------------------------------

#                           QUESTION 05: DEPARTMENT HEADCOUNT & DEMOGRAPHIC BREAKDOWN

# Task 5.1 Pandas Crosstab Generate pd.crosstab(df['Department'], df['Gender']) and print the absolute counts.

crosstab= pd.crosstab(df['Department'], df['Gender'])

print("Department-wise Employee Count:")
print(crosstab)
print("="*64)

#                 -----------------------------------------------------------


# #Task 5.2 Core Plot Build sns.countplot(data=df, x='Department', hue='Gender'). 
# # Task 5.3 Sorting & Theme Order bars by descending department frequency using order=df['Department'].value_counts().index.


plt.figure(figsize=(8, 5))

ax = sns.countplot(
    data=df,
    x='Department',
    hue='Gender',
    order=df['Department'].value_counts().index,
    palette='Set2'
)

#                      -------------------------------------------------------------------

# # Task 5.4 Axis Formatting Set y-axis label to 'Total Employee Headcount' and force integer y-ticks (1, 2, 3...).

plt.xlabel('Department')
plt.ylabel('Total Employee Headcount')
plt.title('Department Headcount by Gender')

plt.yticks([0, 1, 2, 3, 4, 5, 6])

plt.tight_layout()
plt.show()


#---------------------------------------------------------------------------------------------------------------------------------------

#                                 QUESTION 06: SALARY SPREAD & FREQUENCY DISTRIBUTION 

# Task 6.1 NumPy Percentiles Calculate np.percentile(df['Salary'], [25, 50, 75]) to find Q1, Median, and Q3.

percentiles = np.percentile(df['Salary'], [25, 50, 75])

print("Q1:", percentiles[0])
print("Median:", percentiles[1])
print("Q3:", percentiles[2])
print("="*64)

#                           -----------------------------------------------------------------

# # Task 6.2 Core Plot Construct sns.histplot(data=df, x='Salary', bins=6, kde=True, color='purple').
# # Task 6.3 Density Curve Ensure the smooth Kernel Density Estimation line overlays neatly above the frequency bars.

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x='Salary',
    bins=6,
    kde=True,
    color='purple'
)

#                             -------------------------------------------------------------------

# # Task 6.4: Mean Marker Line  Draw a vertical dashed red reference line at the mean salary using plt.axvline().
# 
# 
mean_salary = df['Salary'].mean()
plt.axvline(
    mean_salary,
    color='red',
    linestyle='--',
    label='Mean Salary'
)

plt.xlabel('Salary')
plt.ylabel('Frequency')
plt.title('Salary Distribution')
plt.legend()

plt.tight_layout()
plt.show()
plt.close()

#-----------------------------------------------------------------------------------------------------------------------------------------

#                                QUESTION 07: PERFORMANCE RATING PROBABILITY DENSITY 

# Task 7.1 Data Validation Confirm each department has sufficient observations for continuous density smoothing.

val_count=df['Department'].value_counts()
print(val_count)
print("="*64)

#                   -----------------------------------------------------------

# # Task 7.2 Core Plot Plot sns.kdeplot(data=df, x='Rating', hue='Department', fill=True, alpha=0.35). 
# # Task 7.3 Color Harmony Apply a curated palette (e.g., 'tab10' or 'crest') with linewidth=2. 
# # Task  7.4 Canvas Framing Set x-axis boundary to (2.5, 5.5) and label x='Performance Rating (1-5 Scale)'.


plt.figure(figsize=(10, 6))

sns.kdeplot(
    data=df,
    x='Rating',
    hue='Department',
    fill=True,
    alpha=0.35,
    palette='tab10',
    linewidth=2
)

plt.xlim(2.5, 5.5)
plt.xlabel('Performance Rating (1-5 Scale)')
plt.ylabel('Probability Density')
plt.title('Performance Rating Distribution by Department')

plt.show()
plt.close()

#---------------------------------------------------------------------------------------------------------------------------------------------

#                                  QUESTION 08: 5-NUMBER SUMMARY & SALARY OUTLIER DETECTION

# Task 8.1 IQR Computation For the IT department, calculate Q1, Q3, and IQR = Q3 - Q1 mathematically in Python.

# Select IT department
it_data = df[df['Department'].str.strip() == 'IT']

# Calculate Q1 and Q3
Q1 = it_data['Salary'].quantile(0.25)
Q3 = it_data['Salary'].quantile(0.75)

# Calculate IQR
IQR = Q3 - Q1

print("Q1:", Q1)
print("Q3:", Q3)
print("IQR:", IQR)
print("="*64)

#                      -----------------------------------------------------------------

# Task 8.2 Core Plot Create sns.boxplot(data=df, x='Department', y='Salary', hue='Department', legend=False). 
# Task 8.3 Whiskers & Palette Set palette='Pastel1' and set whis=1.5 to capture standard Tukey outlier fences. 
# Task 8.4 Mean Marker Enable showmeans=True to plot mean markers (triangles) alongside median bars.

plt.figure(figsize=(10, 6))

sns.boxplot(
    data=df,
    x='Department',
    y='Salary',
    hue='Department',
    legend=False,
    palette='Pastel1',
    whis=1.5,
    showmeans=True,
    meanprops={"marker": "^"}
)

plt.title('Salary Distribution by Department')
plt.xlabel('Department')
plt.ylabel('Salary')

plt.show()
plt.close()

#---------------------------------------------------------------------------------------------------------------------------------------

#                                     QUESTION 09: GENDER-WISE SALARY PROBABILITY & QUARTILES

# Task 9.1 NumPy Dispersion Calculate separate standard deviations np.std() of salaries for Males and Females.

male_salary = df[df['Gender'] == 'Male']['Salary']
female_salary = df[df['Gender'] == 'Female']['Salary']

print("Male Salary Standard Deviation:", np.std(male_salary))
print("Female Salary Standard Deviation:", np.std(female_salary))
print("="*64)

#                   ------------------------------------------------------------------------

# Task 9.2 Core Plot Plot sns.violinplot(data=df, x='Gender', y='Salary', inner='quartile'). 
# Task 9.3 Inner Quartiles Ensure 25%, 50% (median), and 75% quartile dashed lines are clearly visible inside the body. 
# Task 9.4 Palette & Aesthetic Use palette='muted' and adjust figure size to (7, 4.5) with tight_layout(). 

plt.figure(figsize=(7, 4.5))

sns.violinplot(
    data=df,
    x='Gender',
    y='Salary',
    inner='quartile',
    palette='muted'
)

plt.title('Gender-wise Salary Distribution')
plt.xlabel('Gender')
plt.ylabel('Salary')

plt.tight_layout()
plt.show()
plt.close()

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------

#                                    QUESTION 10: NUMERIC FEATURE CORRELATION MATRIX

# Task 10.1 Correlation Matrix Generate corr_matrix = df[['Experience', 'Salary', 'Projects', 'Rating']].corr().round(2).
# 
corr_matrix = df[['Experience', 'Salary', 'Projects', 'Rating']].corr().round(2)

print(corr_matrix)
print("="*64) 

#                     -----------------------------------------------------------------

# Task 10.2 Upper Triangle Mask Create mask = np.triu(np.ones_like(corr_matrix, dtype=bool)) using NumPy. 
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

#                        -------------------------------------------------------------------

# Task 10.3 Core Plot Render sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', vmin=-1, vmax=1). 
# Task 10.4 Grid & Borders Add linewidths=1.5 and linecolor='white' to give distinct tile separation.

plt.figure(figsize=(8, 6))

sns.heatmap(
    corr_matrix,
    mask=mask,
    annot=True,
    cmap='coolwarm',
    vmin=-1,
    vmax=1,
    linewidths=1.5,
    linecolor='white'
)

plt.title('Numeric Feature Correlation Matrix')
plt.tight_layout()
plt.show()
plt.close()
