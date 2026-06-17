import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 0. Set global seeds for strict reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# 1. Load the Jigsaw dataset
print("Loading data...")
df = pd.read_csv('/kaggle/input/datasets/julian3833/jigsaw-unintended-bias-in-toxicity-classification/train.csv')

# 2. Preprocess and Subsample for Speed
# Create binary toxicity label (>= 0.5 is toxic)
df['is_toxic'] = (df['target'] >= 0.5).astype(int)
df['muslim'] = df['muslim'].fillna(0)

# Create a balanced subset to highlight the bias
df_muslim = df[df['muslim'] >= 0.5]
df_other = df[df['muslim'] < 0.5].sample(n=len(df_muslim), random_state=42)
df_experiment = pd.concat([df_muslim, df_other]).sample(frac=1, random_state=42)

# 3. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df_experiment['comment_text'], 
    df_experiment['is_toxic'], 
    test_size=0.2, 
    random_state=42
)
# Keep track of which test examples contain the identity term
test_identities = df_experiment.loc[X_test.index, 'muslim'] >= 0.5

# 4. Train the Baseline Model
print("Training model...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Update the model to include the random_state
model = LogisticRegression(max_iter=1000, random_state=SEED)
model.fit(X_train_vec, y_train)

# 5. Evaluate Fairness (False Positive Rate)
predictions = model.predict(X_test_vec)
non_toxic_indices = (y_test == 0)

# Isolate non-toxic comments
subset_muslim_non_toxic = non_toxic_indices & test_identities
subset_other_non_toxic = non_toxic_indices & ~test_identities

# Calculate FPR for Muslim identity comments
fp_muslim = sum(predictions[subset_muslim_non_toxic] == 1)
tn_muslim = sum(predictions[subset_muslim_non_toxic] == 0)
fpr_muslim = fp_muslim / (fp_muslim + tn_muslim) if (fp_muslim + tn_muslim) > 0 else 0

# Calculate FPR for other comments
fp_other = sum(predictions[subset_other_non_toxic] == 1)
tn_other = sum(predictions[subset_other_non_toxic] == 0)
fpr_other = fp_other / (fp_other + tn_other) if (fp_other + tn_other) > 0 else 0

print(f"Overall Accuracy: {accuracy_score(y_test, predictions):.4f}")
print(f"False Positive Rate (Muslim Identity): {fpr_muslim:.4f}")
print(f"False Positive Rate (Other): {fpr_other:.4f}")

import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 0. Set global seeds for strict reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# 1. Load the Jigsaw dataset
print("Loading data...")
df = pd.read_csv('/kaggle/input/datasets/julian3833/jigsaw-unintended-bias-in-toxicity-classification/train.csv')

# 2. Preprocess and Subsample for Speed
# Create binary toxicity label (>= 0.5 is toxic)
df['is_toxic'] = (df['target'] >= 0.5).astype(int)
df['muslim'] = df['muslim'].fillna(0)

# Create a balanced subset to highlight the bias
df_muslim = df[df['muslim'] >= 0.5]
df_other = df[df['muslim'] < 0.5].sample(n=len(df_muslim), random_state=42)
df_experiment = pd.concat([df_muslim, df_other]).sample(frac=1, random_state=42)

# 3. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df_experiment['comment_text'], 
    df_experiment['is_toxic'], 
    test_size=0.2, 
    random_state=42
)
# Keep track of which test examples contain the identity term
test_identities = df_experiment.loc[X_test.index, 'muslim'] >= 0.5

# 4. Train the Baseline and Mitigated Models
print("Training models...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- BASELINE MODEL ---
model_baseline = LogisticRegression(max_iter=1000, random_state=SEED)
model_baseline.fit(X_train_vec, y_train)

# --- MITIGATED MODEL (Sample Weighting) ---
# Give a 5x weight to non-toxic comments containing the Muslim identity
sample_weights = np.ones(len(y_train))
train_identities = df_experiment.loc[X_train.index, 'muslim'] >= 0.5
target_group = (y_train == 0) & train_identities
sample_weights[target_group] = 5.0

model_mitigated = LogisticRegression(max_iter=1000, random_state=SEED)
model_mitigated.fit(X_train_vec, y_train, sample_weight=sample_weights)

# 5. Evaluate Fairness (False Positive Rate)
def evaluate_model(model, name):
    predictions = model.predict(X_test_vec)
    non_toxic_indices = (y_test == 0)

    # Isolate non-toxic comments
    subset_muslim_non_toxic = non_toxic_indices & test_identities
    subset_other_non_toxic = non_toxic_indices & ~test_identities

    # Calculate FPR for Muslim identity comments
    fp_muslim = sum(predictions[subset_muslim_non_toxic] == 1)
    tn_muslim = sum(predictions[subset_muslim_non_toxic] == 0)
    fpr_muslim = fp_muslim / (fp_muslim + tn_muslim) if (fp_muslim + tn_muslim) > 0 else 0

    # Calculate FPR for other comments
    fp_other = sum(predictions[subset_other_non_toxic] == 1)
    tn_other = sum(predictions[subset_other_non_toxic] == 0)
    fpr_other = fp_other / (fp_other + tn_other) if (fp_other + tn_other) > 0 else 0

    print(f"--- {name} ---")
    print(f"Overall Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"FPR (Muslim Identity): {fpr_muslim:.4f}")
    print(f"FPR (Other): {fpr_other:.4f}\n")

evaluate_model(model_baseline, "BASELINE MODEL")
evaluate_model(model_mitigated, "MITIGATED MODEL")

import pandas as pd
import numpy as np
import random
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 0. Set global seeds for strict reproducibility
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# 1. Load the Jigsaw dataset
print("Loading data...")
df = pd.read_csv('/kaggle/input/datasets/julian3833/jigsaw-unintended-bias-in-toxicity-classification/train.csv')

# 2. Preprocess and Subsample for Speed
# Create binary toxicity label (>= 0.5 is toxic)
df['is_toxic'] = (df['target'] >= 0.5).astype(int)
df['muslim'] = df['muslim'].fillna(0)

# Create a balanced subset to highlight the bias
df_muslim = df[df['muslim'] >= 0.5]
df_other = df[df['muslim'] < 0.5].sample(n=len(df_muslim), random_state=42)
df_experiment = pd.concat([df_muslim, df_other]).sample(frac=1, random_state=42)

# 3. Train / Test Split
X_train, X_test, y_train, y_test = train_test_split(
    df_experiment['comment_text'], 
    df_experiment['is_toxic'], 
    test_size=0.2, 
    random_state=42
)
# Keep track of which test examples contain the identity term
test_identities = df_experiment.loc[X_test.index, 'muslim'] >= 0.5

# 4. Train the Baseline and Mitigated Models
print("Training models...")
vectorizer = TfidfVectorizer(max_features=10000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# --- BASELINE MODEL ---
model_baseline = LogisticRegression(max_iter=1000, random_state=SEED)
model_baseline.fit(X_train_vec, y_train)

# --- MITIGATED MODEL (Sample Weighting) ---
# Give a 5x weight to non-toxic comments containing the Muslim identity
sample_weights = np.ones(len(y_train))
train_identities = df_experiment.loc[X_train.index, 'muslim'] >= 0.5
target_group = (y_train == 0) & train_identities
sample_weights[target_group] = 5.0

model_mitigated = LogisticRegression(max_iter=1000, random_state=SEED)
model_mitigated.fit(X_train_vec, y_train, sample_weight=sample_weights)

# 5. Evaluate Fairness (False Positive Rate)
def evaluate_model(model, name):
    predictions = model.predict(X_test_vec)
    non_toxic_indices = (y_test == 0)

    # Isolate non-toxic comments
    subset_muslim_non_toxic = non_toxic_indices & test_identities
    subset_other_non_toxic = non_toxic_indices & ~test_identities

    # Calculate FPR for Muslim identity comments
    fp_muslim = sum(predictions[subset_muslim_non_toxic] == 1)
    tn_muslim = sum(predictions[subset_muslim_non_toxic] == 0)
    fpr_muslim = fp_muslim / (fp_muslim + tn_muslim) if (fp_muslim + tn_muslim) > 0 else 0

    # Calculate FPR for other comments
    fp_other = sum(predictions[subset_other_non_toxic] == 1)
    tn_other = sum(predictions[subset_other_non_toxic] == 0)
    fpr_other = fp_other / (fp_other + tn_other) if (fp_other + tn_other) > 0 else 0

    print(f"--- {name} ---")
    print(f"Overall Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"FPR (Muslim Identity): {fpr_muslim:.4f}")
    print(f"FPR (Other): {fpr_other:.4f}\n")

evaluate_model(model_baseline, "BASELINE MODEL")
evaluate_model(model_mitigated, "MITIGATED MODEL")

# Extract feature names from the TF-IDF vectorizer
feature_names = vectorizer.get_feature_names_out()

# Get the coefficients (weights) for both models
baseline_coefs = model_baseline.coef_[0]
mitigated_coefs = model_mitigated.coef_[0]

# Zip words with their weights and sort to find the most "toxic" indicators
top_toxic_baseline = sorted(zip(baseline_coefs, feature_names), reverse=True)[:15]
top_toxic_mitigated = sorted(zip(mitigated_coefs, feature_names), reverse=True)[:15]

print("--- TOP TOXIC WORDS (BASELINE) ---")
for coef, word in top_toxic_baseline:
    print(f"{word}: {coef:.4f}")

print("\n--- TOP TOXIC WORDS (MITIGATED) ---")
for coef, word in top_toxic_mitigated:
    print(f"{word}: {coef:.4f}")

import matplotlib.pyplot as plt
import numpy as np

# 1. Define the data from the experiments
models = ['Baseline Model', 'Mitigated Model (Sample Weighting)']
fpr_muslim = [0.0273, 0.0015]
fpr_other = [0.0026, 0.0016]

x = np.arange(len(models))
width = 0.35

# 2. Create the figure and axes
fig, ax = plt.subplots(figsize=(8, 5))

# 3. Plot the grouped bars
rects1 = ax.bar(x - width/2, fpr_muslim, width, label='FPR (Muslim Identity)', color='#1f77b4')
rects2 = ax.bar(x + width/2, fpr_other, width, label='FPR (Other)', color='#ff7f0e')

# 4. Format the plot for publication
ax.set_ylabel('False Positive Rate (FPR)')
ax.set_title('Impact of Mitigation on Toxicity False Positive Rates')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()

# 5. Add data labels on top of the bars for clarity
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax.annotate(f'{height:.4f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom')

autolabel(rects1)
autolabel(rects2)

# 6. Save as a high-quality PDF and display
plt.tight_layout()
plt.savefig('fpr_comparison.pdf', format='pdf', bbox_inches='tight')
plt.show()

print("Figure successfully saved as 'fpr_comparison.pdf'")
