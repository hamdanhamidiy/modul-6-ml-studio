from pathlib import Path
import joblib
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
joblib.dump({'model':model,'classes':iris.target_names.tolist(),'features':iris.feature_names,'metrics':metrics},base/'iris_model.joblib')
print(metrics)
