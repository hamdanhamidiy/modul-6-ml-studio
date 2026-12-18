from pathlib import Path
import math
import joblib
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'templates'),
    static_folder=str(BASE_DIR / 'static'),
)
path = BASE_DIR / 'iris_model.joblib'
artifact = joblib.load(path) if path.is_file() else None

@app.route('/', methods=['GET','POST'])
def index():
    values = [5.1,3.5,1.4,.2]
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            values = [float(request.form[f'x{i}']) for i in range(4)]
            if not all(math.isfinite(v) and 0 < v <= 20 for v in values):
                raise ValueError('Masukkan ukuran antara 0 dan 20 cm.')
            if artifact is None:
                raise ValueError('Jalankan train.py terlebih dahulu.')
            probabilities = artifact['model'].predict_proba([values])[0]
            prediction = list(zip(artifact['classes'], [float(p) for p in probabilities]))
            prediction.sort(key=lambda item:item[1], reverse=True)
        except (ValueError,KeyError) as exc:
            error = str(exc)
    return render_template('index.html', values=values, prediction=prediction, error=error, metrics=artifact['metrics'] if artifact else None, features=['Sepal length','Sepal width','Petal length','Petal width'])

if __name__ == '__main__':
    app.run(port=5000, debug=False)
