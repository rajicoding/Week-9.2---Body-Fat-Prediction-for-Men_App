from flask import Flask,render_template, request
import pickle
import numpy as np
import pandas as pd

app=Flask(__name__)

#Load model
model=pickle.load(open("models/Bodyfat_model_svm.sav",'rb'))

#Load scaler
scaler=pickle.load(open("models/Bodyfat_scalar.pkl",'rb'))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    Density=float(request.form["Density"])
    Chest=float(request.form["Chest"])
    Abdomen=float(request.form["Abdomen"])

    data=pd.DataFrame(
        np.array([[Density,Chest,Abdomen]]),
        columns=["Density","Chest","Abdomen"]
    )

    scaled_data=scaler.transform(data)

    bodyfat_percentage=model.predict(scaled_data)[0]

    print("Input Data:")
    print(data)

    print("Scaled Data:")
    print(scaled_data)

    print("Model Prediction:")
    print(bodyfat_percentage)

    if bodyfat_percentage >= 22:
       result = "Overfat"
       health_status = "Not Healthy"

    elif bodyfat_percentage < 5:
        result = "Lean"
        health_status = "Not Healthy"

    else:
         result = "Ideal Weight"
         health_status = "Healthy"

    return render_template(
             "result.html",
             prediction=result,
             health_status=health_status,
             bodyfat=round(bodyfat_percentage, 2),
             bar_width=max(0, min(bodyfat_percentage, 100))
)

if __name__ == "__main__":
    app.run(debug=True)