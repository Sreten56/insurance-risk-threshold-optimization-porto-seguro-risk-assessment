# Cost-Sensitive Machine Learning Framework for Auto Insurance Risk Assessment

An end-to-end Machine Learning and Business Intelligence framework developed to predict traffic accident probabilities and optimize financial decision-making under extreme class imbalance. This project was successfully defended as a final university master's project with the highest grade.

## 📊 Business Problem & Context
Traditional classification algorithms optimize for overall accuracy, making them "business-blind" in domains where the costs of errors are highly asymmetric. In auto insurance, a **False Negative (FN)**—missing a high-risk driver—is vastly more expensive than a **False Positive (FP)**—overpricing a safe driver. 

* **Dataset:** Porto Seguro's Safe Driver Prediction (Massive tabular data with an extreme class imbalance of only **~3.64%** positive instances).
* **Objective:** Minimize the overall operational cost by aligning machine learning probability outputs with real-world financial consequences rather than blindly chasing statistical accuracy.

---

## 🛠️ Tech Stack & Key Methodologies
* **Language & Core Libraries:** Python, Scikit-Learn, XGBoost, Imbalanced-Learn, Pandas, NumPy
* **Visualization:** Tableau, Matplotlib, Seaborn
* **Feature Engineering:** Structural noise removal (eliminating `_calc_` variables), high-missing-value filtering (>40%), and robust pipeline-based imputation/encoding to guarantee zero data leakage.
* **Optimization Techniques:** Custom hyperparameter tuning, manual class weighting arrays ($1:5$ to $1:40$), and post-hoc *Threshold Moving*.

---

## 🚀 Key Achievements & Results

### 1. The Cost-Sensitive Paradigm Shift
By moving away from standard automated balancing (`class_weight='balanced'`), a custom hyperparameter space search identified **1:30** as the optimal operational weight ratio for the Random Forest architecture. 

### 2. Decision Threshold Optimization
To mitigate the financial impact of over 62,000 false alarms generated at the default 0.5 threshold, a cost-optimization algorithm shifted the decision threshold to **0.6534**. This adjustment aggressively slashed False Positives, sifting out a highly refined risk group and resulting in a **direct financial saving of 618,000 units** compared to the baseline business model.

### 3. External Robustness & Generalization
The model was externally validated on the Kaggle platform to test its behavior on completely unseen infrastructure:
* **Kaggle Private Gini Score:** `0.25619`
* **Internal Validation Gini Score:** `0.25690`
* **Generalization Gap:** **`0.00071`** This microscopic gap in the fourth decimal place mathematically proves that the model successfully bypassed overfitting and is robust enough for production deployment.

---

## 🔮 Future Work & Extensions
* **In-Loop Optimization:** Integrating custom cost-sensitive loss functions directly into gradient boosting algorithms (e.g., CatBoost/LightGBM) rather than relying on post-hoc thresholding.
* **Dynamic Cost Matrices:** Transitioning from static penalisations to dynamic, vehicle-specific loss estimations based on individual car features and market values.
