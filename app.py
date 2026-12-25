from flask import Flask,request,render_template
import numpy as np 
import pandas as pd

from sklearn.preprocessing import StandardScaler
from src.pipeline.predict_pipeline import CustomData,PredictPipeline


application=Flask(__name__)

app = application

# Route for home page

@app.route("/")
def index():
    return render_template('index.html')

@app.route('/predictdata',methods=['GET','POST'])
def predict_datapoint():
    if request.method == 'GET':
        return render_template('home.html')

    required_fields = (
        'gender',
        'race_ethnicity',
        'parental_level_of_education',
        'lunch',
        'test_preparation_course',
        'reading_score',
        'writing_score',
    )
    if any(not request.form.get(field) for field in required_fields):
        return render_template('home.html', error='Please complete all fields.'), 400

    try:
        reading_score = float(request.form['reading_score'])
        writing_score = float(request.form['writing_score'])
    except (TypeError, ValueError):
        return render_template('home.html', error='Enter valid numeric scores.'), 400

    if not 0 <= reading_score <= 100 or not 0 <= writing_score <= 100:
        return render_template('home.html', error='Scores must be between 0 and 100.'), 400

    data = CustomData(
        gender=request.form['gender'],
        race_ethnicity=request.form['race_ethnicity'],
        parental_level_of_education=request.form['parental_level_of_education'],
        lunch=request.form['lunch'],
        test_preparation_course=request.form['test_preparation_course'],
        reading_score=reading_score,
        writing_score=writing_score,
    )

    pred_df = data.get_data_as_data_frame()
    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)
    return render_template('home.html', results=results[0])

if __name__ == "__main__":
    app.run(host="0.0.0.0",port=5001,debug=True)
