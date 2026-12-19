from pathlib import Path
if __package__:
    from . import iris
else:
    import iris
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
app = Flask(
    __name__,
    template_folder=str(BASE_DIR / 'templates'),
    static_folder=str(BASE_DIR / 'static'),
)
artifact = iris.load()

@app.route('/', methods=['GET','POST'])
def index():
    values = [5.1,3.5,1.4,.2]
    prediction = None
    error = None
    if request.method == 'POST':
        try:
            values = [float(request.form[f'x{i}']) for i in range(4)]
            prediction = list(iris.predict(values).items())
            prediction.sort(key=lambda item:item[1], reverse=True)
        except (ValueError,KeyError) as exc:
            error = str(exc)
    return render_template('index.html', values=values, prediction=prediction, error=error, metrics=artifact['metrics'] if artifact else None, features=['Sepal length','Sepal width','Petal length','Petal width'])

if __name__ == '__main__':
    app.run(port=5000, debug=False)
