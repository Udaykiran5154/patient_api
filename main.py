from flask import Flask, request, jsonify
from flask_sqlalchemy import SQLAlchemy
from config import Config
import pickle
import os

app = Flask(__name__)
app.config.from_object(Config)

db = SQLAlchemy(app)

# ---------------- DATABASE MODEL ---------------- #
class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer, nullable=False)
    disease = db.Column(db.String(200), nullable=False)

# ---------------- LOAD ML MODEL ---------------- #
MODEL_PATH = "model.pkl"

if not os.path.exists(MODEL_PATH):
    raise Exception("Run model.py first to generate model.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# ---------------- INIT DATABASE ---------------- #
@app.before_first_request
def create_tables():
    if not os.path.exists("instance"):
        os.makedirs("instance")
    db.create_all()

# ---------------- CRUD APIs ---------------- #

# CREATE PATIENT
@app.route('/patients', methods=['POST'])
def create_patient():
    data = request.get_json()

    new_patient = Patient(
        name=data['name'],
        age=data['age'],
        disease=data['disease']
    )

    db.session.add(new_patient)
    db.session.commit()

    return jsonify({"message": "Patient created successfully"}), 201


# GET ALL PATIENTS
@app.route('/patients', methods=['GET'])
def get_all_patients():
    patients = Patient.query.all()

    output = []
    for p in patients:
        output.append({
            "id": p.id,
            "name": p.name,
            "age": p.age,
            "disease": p.disease
        })

    return jsonify(output)


# GET SINGLE PATIENT
@app.route('/patients/<int:id>', methods=['GET'])
def get_patient(id):
    patient = Patient.query.get_or_404(id)

    return jsonify({
        "id": patient.id,
        "name": patient.name,
        "age": patient.age,
        "disease": patient.disease
    })


# UPDATE PATIENT
@app.route('/patients/<int:id>', methods=['PUT'])
def update_patient(id):
    patient = Patient.query.get_or_404(id)
    data = request.get_json()

    patient.name = data['name']
    patient.age = data['age']
    patient.disease = data['disease']

    db.session.commit()

    return jsonify({"message": "Patient updated successfully"})


# DELETE PATIENT
@app.route('/patients/<int:id>', methods=['DELETE'])
def delete_patient(id):
    patient = Patient.query.get_or_404(id)

    db.session.delete(patient)
    db.session.commit()

    return jsonify({"message": "Patient deleted successfully"})


# ---------------- PREDICTION API ---------------- #

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    try:
        heart_rate = float(data['heart_rate'])
        bp = float(data['bp'])
        oxygen = float(data['oxygen'])

        prediction = model.predict([[heart_rate, bp, oxygen]])

        return jsonify({
            "prediction": prediction[0]
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ---------------- RUN SERVER ---------------- #
if __name__ == '__main__':
    app.run(debug=True)