from pathlib import Path
import json
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

base = Path(__file__).parent
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(iris.data, iris.target, test_size=.2, random_state=42, stratify=iris.target)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
model.fit(X_train, y_train)
pred = model.predict(X_test)
metrics = {'accuracy': float(accuracy_score(y_test,pred)), 'macro_f1': float(f1_score(y_test,pred,average='macro')), 'test_size': len(y_test)}
scale, classifier = model.steps[0][1], model.steps[1][1]
export = dict(classes=iris.target_names.tolist(), metrics=metrics,
              mean=scale.mean_.tolist(), scale=scale.scale_.tolist(),
              weights=classifier.coef_.tolist(), bias=classifier.intercept_.tolist())
(base / 'iris.json').write_text(json.dumps(export, indent=2)+'\n', encoding='utf-8')
print(metrics)
