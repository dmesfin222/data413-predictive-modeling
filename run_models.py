import json
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error

# Classification: Iris
iris = load_iris()
Xc, yc = iris.data, iris.target
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(Xc, yc, test_size=0.25, random_state=11, stratify=yc)
clf = Pipeline([('scaler', StandardScaler()), ('lr', LogisticRegression(max_iter=1000, multi_class='auto'))])
clf.fit(Xc_tr, yc_tr)
pc = clf.predict(Xc_te)
class_metrics = {'accuracy': float(accuracy_score(yc_te, pc)),
                 'weighted_f1': float(f1_score(yc_te, pc, average='weighted'))}

# Regression: Diabetes
dia = load_diabetes()
Xr, yr = dia.data, dia.target
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(Xr, yr, test_size=0.25, random_state=11)
reg = Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0))])
reg.fit(Xr_tr, yr_tr)
pr = reg.predict(Xr_te)
reg_metrics = {'r2': float(r2_score(yr_te, pr)), 'rmse': float(mean_squared_error(yr_te, pr) ** 0.5)}

with open('classification_metrics.json','w') as f: json.dump(class_metrics, f, indent=2)
with open('regression_metrics.json','w') as f: json.dump(reg_metrics, f, indent=2)
print('Saved classification_metrics.json and regression_metrics.json')
