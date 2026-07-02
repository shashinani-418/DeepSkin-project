from __future__ import division, print_function
# coding=utf-8

import os
import random
import sqlite3
import numpy as np
import cv2

from PIL import Image as im
from werkzeug.utils import secure_filename
# TensorFlow / Keras
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras import backend as K

# Flask
from flask import Flask, request, render_template, session, redirect

# ----------------------------------------------------
app = Flask(__name__)
app.secret_key = 'your_secret_key_here'

UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ----------------------------------------------------
# Custom metrics

def recall_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    return true_positives / (possible_positives + K.epsilon())

def precision_m(y_true, y_pred):
    true_positives = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    return true_positives / (predicted_positives + K.epsilon())

def f1_m(y_true, y_pred):
    precision = precision_m(y_true, y_pred)
    recall = recall_m(y_true, y_pred)
    return 2 * ((precision * recall) / (precision + recall + K.epsilon()))

# ----------------------------------------------------
# Load model

model = load_model(
    "model.h5",
    custom_objects={
        'f1_score': f1_m,
        'precision_score': precision_m,
        'recall_score': recall_m
    },
    compile=False
)

# ----------------------------------------------------

def model_predict(image_path, model):

    image = load_img(image_path, target_size=(224, 224))
    image = img_to_array(image)
    image = image / 255.0
    image = np.expand_dims(image, axis=0)

    result = np.argmax(model.predict(image))

    classes = [
        "Actinic keratosis",
        "Basal cell carcinoma",
        "Pigmented benign keratosis",
        "Dermatofibroma",
        "Melanoma",
        "Nevus",
        "Vascular lesion"
    ]

    return f"The Patient is Diagnosed with {classes[result]}"

# ----------------------------------------------------
# ROUTES

@app.route('/')
@app.route('/home')
def home():
    return render_template('home.html')


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/login')
def login():
    return render_template('signin.html')


@app.route('/logon')
def logon():
    return render_template('signup.html')


@app.route('/index')
def index():
    return render_template('index.html')

# ----------------------------------------------------
# REGISTER

@app.route('/signup', methods=['POST'])
def signup():

    username = request.form.get('user')
    name = request.form.get('name')
    email = request.form.get('email')
    mobile = request.form.get('mobile')
    age = request.form.get('age')
    gender = request.form.get('gender')
    address = request.form.get('address')
    medical_history = request.form.get('medical_history')
    affected_body_area = request.form.get('affected_body_area')
    password = request.form.get('password')

    con = sqlite3.connect('signup.db')
    cur = con.cursor()

    cur.execute(
        """INSERT INTO info
        (user, email, password, mobile, name, age, gender, address, medical_history, affected_body_area)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (username, email, password, mobile, name, age, gender, address, medical_history, affected_body_area)
    )

    con.commit()
    con.close()

    return render_template("signin.html")

# ----------------------------------------------------
# LOGIN

@app.route('/signin', methods=['GET', 'POST'])
def signin():

    if request.method == "POST":
        user = request.form.get('user')
        password = request.form.get('password')
    else:
        user = request.args.get('user')
        password = request.args.get('password')

    con = sqlite3.connect('signup.db')
    cur = con.cursor()

    cur.execute("SELECT * FROM info WHERE user=? AND password=?", (user, password))
    data = cur.fetchone()

    con.close()

    if data:
        session['user'] = user
        return render_template("index.html")

    return render_template("signin.html")

# ----------------------------------------------------
# PROFILE

@app.route('/profile')
def profile():

    if 'user' not in session:
        return render_template("signin.html")

    user = session['user']

    con = sqlite3.connect('signup.db')
    cur = con.cursor()

    cur.execute("SELECT * FROM info WHERE user=?", (user,))
    data = cur.fetchone()

    con.close()

    return render_template("profile.html", data=data)

# ----------------------------------------------------
# IMAGE PREDICTION + SAVE

@app.route('/predict2', methods=['POST'])
def predict2():

    file = request.files['file']

    filename = str(random.randint(1000,9999)) + "_" + secure_filename(file.filename)

    file_path = os.path.join(UPLOAD_FOLDER, filename)

    file.save(file_path)

    # relative path for HTML
    db_image_path = "uploads/" + filename

    patient_name = session.get('user', 'Anonymous')
    patient_age = "N/A"
    patient_gender = "N/A"

    image = cv2.imread(file_path)

    img = image[30:410, 30:560]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    kernel = cv2.getStructuringElement(1, (9, 9))

    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    blur = cv2.GaussianBlur(blackhat, (3, 3), cv2.BORDER_DEFAULT)

    _, mask = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)

    dst = cv2.inpaint(img, mask, 6, cv2.INPAINT_TELEA)

    cv2.imwrite("static/seg.png", dst)

    result = model_predict(file_path, model)

    con = sqlite3.connect("signup.db")
    cur = con.cursor()

    cur.execute(
        """INSERT INTO results
        (patient_name, patient_age, patient_gender, prediction, image_path, created_at)
        VALUES (?, ?, ?, ?, ?, datetime('now'))""",
        (patient_name, patient_age, patient_gender, result, db_image_path)
    )

    con.commit()
    con.close()

    return render_template("result.html", pred_output=result, img_src=db_image_path)

# ----------------------------------------------------
# HISTORY

@app.route('/history')
def history():

    if 'user' not in session:
        return render_template("signin.html")

    con = sqlite3.connect("signup.db")
    cur = con.cursor()

    user = session['user']
    cur.execute("SELECT * FROM results WHERE patient_name = ? ORDER BY created_at DESC", (user,))
    results = cur.fetchall()

    con.close()

    return render_template("history.html", results=results)

# ----------------------------------------------------
# DELETE HISTORY

@app.route('/delete/<int:result_id>')
def delete_result(result_id):

    con = sqlite3.connect("signup.db")
    cur = con.cursor()

    cur.execute("DELETE FROM results WHERE id=?", (result_id,))

    con.commit()
    con.close()

    return redirect('/history')

# ----------------------------------------------------
# VIEW RESULT DETAILS

@app.route('/result/<int:result_id>')
def view_result(result_id):

    con = sqlite3.connect("signup.db")
    cur = con.cursor()

    cur.execute("SELECT * FROM results WHERE id=?", (result_id,))
    result = cur.fetchone()

    con.close()

    if result:
        return render_template("result_detail.html", result=result)

    return "Result not found", 404

# ----------------------------------------------------

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5001, debug=True)