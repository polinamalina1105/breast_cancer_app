from flask import Flask, render_template, request, flash
import pandas as pd
import joblib
import os

from flask_bootstrap import Bootstrap

app = Flask(__name__)
app.config["SECRET_KEY"] = "kddkfsdlfjslkdjfjlkdsfl"
Bootstrap(app)

# загрузка модели
model = joblib.load("model/model.pkl")

EXPECTED_COLUMNS = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness",
    "mean compactness",
    "mean concavity",
    "mean concave points",
    "mean symmetry",
    "mean fractal dimension",
    "radius error",
    "texture error",
    "perimeter error",
    "area error",
    "smoothness error",
    "compactness error",
    "concavity error",
    "concave points error",
    "symmetry error",
    "fractal dimension error",
    "worst radius",
    "worst texture",
    "worst perimeter",
    "worst area",
    "worst smoothness",
    "worst compactness",
    "worst concavity",
    "worst concave points",
    "worst symmetry",
    "worst fractal dimension",
]

@app.route("/", methods=["GET", "POST"])
def upload_file():
    if request.method == "POST":
        if "file" not in request.files:
            flash("Файл не загружен!", "error")
            return render_template("index.html")

        file = request.files["file"]
        if file.filename == "":
            flash("Не выбран файл!", "error")
            return render_template("index.html")

        if file and file.filename.endswith(".csv"):
            try:
                # Чтение CSV
                df = pd.read_csv(file)

                # Проверка колонок
                missing_cols = set(EXPECTED_COLUMNS) - set(df.columns)
                if missing_cols:
                    flash(f"Отсутствуют колонки: {missing_cols}", "error")
                    return render_template("index.html")

                # Предсказание
                predictions = model.predict(df[EXPECTED_COLUMNS])
                df["prediction"] = [
                    "Злокачественная" if p == 0 else "Доброкачественная"
                    for p in predictions
                ]

                # Преобразуем весь DataFrame в HTML
                results_html = df.to_html(classes="data table table-striped", index=False)

                return render_template(
                    "index.html",
                    tables=results_html,
                    show_results=True
                )

            except Exception as e:
                flash(f"Ошибка: {str(e)}", "error")
                return render_template("index.html")

    return render_template("index.html")

if __name__ == "__main__":
    os.makedirs("static", exist_ok=True)
    app.run(host="0.0.0.0", port=5000)