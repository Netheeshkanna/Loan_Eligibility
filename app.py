from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))
scaler = pickle.load(open("model/scaler.pkl", "rb"))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    gender = 1 if request.form['gender'] == 'Male' else 0
    married = 1 if request.form['married'] == 'Yes' else 0
    income = float(request.form['income'])
    loan = float(request.form['loan'])
    credit = int(request.form['credit'])
    
    data = np.array([[gender, married, income, loan, credit]])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    result = "✅ Loan Approved" if prediction == 1 else "❌ Loan Denied"
    return render_template('index.html', prediction_text=result)

if __name__ == "__main__":
    app.run(debug=True)
