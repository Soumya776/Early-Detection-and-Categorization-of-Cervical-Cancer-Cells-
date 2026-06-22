from flask import Flask, render_template, request, redirect, session, url_for
import mysql.connector
import subprocess
import os
import shutil
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from keras.applications.efficientnet import preprocess_input
import base64

# ---------- MYSQL CONNECTION ----------
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="root",
    database="cervical_cancer"
)
cursor = db.cursor()

app = Flask(__name__)
app.secret_key = "123456789"

# UPLOAD_FOLDER = "uploads"
# os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- HOME ----------------
@app.route("/")
def home():
    return render_template("index.html")

# ---------------- MANAGER LOGIN ----------------
@app.route("/manager_login", methods=["GET", "POST"])
def manager_login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "manager" and password == "manager":
            session["role"] = "manager"
            return redirect(url_for("manager_home"))
        else:
            return "Invalid Manager Credentials"

    return render_template("manager_login.html")

@app.route("/manager_home")
def manager_home():
    return render_template("manager_home.html")

# ---------------- DEVELOPER LOGIN ----------------
@app.route("/developer_login", methods=["GET", "POST"])
def developer_login():
    if request.method == "POST":
        username = request.form.get("username")
        password = request.form.get("password")

        if username == "developer" and password == "developer":
            session["role"] = "developer"
            return redirect(url_for("developer_home"))
        else:
            return "Invalid Developer Credentials"

    return render_template("developer_login.html")

@app.route("/developer_home")
def developer_home():
    return render_template("developer_home.html")


# ---------- PATIENT REGISTER ----------
@app.route("/patient_register", methods=["GET", "POST"])
def patient_register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        cursor.execute(
            "INSERT INTO patient (username, password) VALUES (%s, %s)",
            (username, password)
        )
        db.commit()
        return redirect(url_for("patient_login"))

    return render_template("patient_register.html")

# ---------- PATIENT LOGIN ----------
@app.route("/patient_login", methods=["GET", "POST"])
def patient_login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        cursor.execute(
            "SELECT * FROM patient WHERE username=%s AND password=%s",
            (username, password)
        )
        user = cursor.fetchone()

        if user:
            session["role"] = "patient"
            session["username"] = username
            return redirect(url_for("patient_home"))
        else:
            return "Invalid Patient Credentials"

    return render_template("patient_login.html")

# ---------- PATIENT HOME ----------
@app.route("/patient_home")
def patient_home():
    return render_template("patient_home.html")

@app.route("/dataset_inspection")
def dataset_inspection():
    # Remove old images before running (prevents stale display)
    for img in ["pixel_distribution.png", "sample_images.png"]:
        img_path = os.path.join("static", img)
        if os.path.exists(img_path):
            os.remove(img_path)

    process = subprocess.Popen(
        ["python", "full_dataset_inspection.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=os.getcwd()
    )

    stdout, stderr = process.communicate()

    output = stdout
    if stderr:
        output += "\n\nERRORS:\n" + stderr

    # Images are generated only AFTER script finishes
    images_ready = True

    return render_template(
        "developer_upload.html",
        output=output,
        images_ready=images_ready
    )

@app.route("/preprocess")
def preprocess():
    import cv2
    import numpy as np
    from tensorflow.keras.utils import to_categorical

    # ✅ Ensure preprocess folder exists
    PREPROCESS_DIR = os.path.join("static", "preprocess")
    os.makedirs(PREPROCESS_DIR, exist_ok=True)

    BASE_PATH = "data/SingleCellPAP/Training"
    classes = sorted(os.listdir(BASE_PATH))
    num_classes = len(classes)

    # Take one sample image
    sample_class = classes[0]
    sample_img_path = os.path.join(
        BASE_PATH,
        sample_class,
        os.listdir(os.path.join(BASE_PATH, sample_class))[0]
    )

    # 1. Original Image
    img_bgr = cv2.imread(sample_img_path)
    original_shape = img_bgr.shape
    original_min, original_max = img_bgr.min(), img_bgr.max()
    cv2.imwrite(os.path.join(PREPROCESS_DIR, "original.png"), img_bgr)

    # 2. BGR -> RGB
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    cv2.imwrite(
        os.path.join(PREPROCESS_DIR, "rgb.png"),
        cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    )

    # 3. Resize
    img_resized = cv2.resize(img_rgb, (224, 224))
    cv2.imwrite(
        os.path.join(PREPROCESS_DIR, "resized.png"),
        cv2.cvtColor(img_resized, cv2.COLOR_RGB2BGR)
    )

    # 4. Normalize (stats only)
    img_normalized = img_resized / 255.0
    norm_min, norm_max = img_normalized.min(), img_normalized.max()

    # 5. One-hot encoding
    label_index = classes.index(sample_class)
    one_hot = to_categorical(label_index, num_classes=num_classes)

    return render_template(
        "developer_preprocess.html",
        original_shape=original_shape,
        original_min=original_min,
        original_max=original_max,
        resized_shape=img_resized.shape,
        norm_min=round(norm_min, 4),
        norm_max=round(norm_max, 4),
        label_index=label_index,
        one_hot=one_hot.tolist(),
        num_classes=num_classes
    )

import json 

@app.route("/train", methods=["GET", "POST"])
def train():
    RESULTS_DIR = "results"
    STATIC_RESULTS = os.path.join("static", "results")
    os.makedirs(STATIC_RESULTS, exist_ok=True)

    history_file = os.path.join(RESULTS_DIR, "training_history.json")
    trained = os.path.exists(history_file)

    output = ""
    report_text = ""

    # Image flags
    curves_ready = False
    cm_ready = False

    if request.method == "POST":
        action = request.form.get("action")

        if action in ["train", "train_again"]:
            process = subprocess.Popen(
                ["python", "train.py"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=os.getcwd()
            )
            stdout, stderr = process.communicate()

            output = stdout
            if stderr:
                output += "\n\nERRORS:\n" + stderr

            trained = os.path.exists(history_file)


    # Copy result images to static
    for img in ["training_curves.png", "confusion_matrix.png"]:
        src = os.path.join(RESULTS_DIR, img)
        dst = os.path.join(STATIC_RESULTS, img)
        if os.path.exists(src):
            shutil.copy(src, dst)

    # Check if images exist (for GET and POST)
    curves_ready = os.path.exists(os.path.join(STATIC_RESULTS, "training_curves.png"))
    cm_ready = os.path.exists(os.path.join(STATIC_RESULTS, "confusion_matrix.png"))

    # Read classification report
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            report_text = f.read()

    history_data = None

    if os.path.exists(history_file):
        with open(history_file, "r") as f:
            history_data = json.load(f)

    return render_template(
        "developer_train.html",
        trained=trained,
        output=output,
        report=report_text,
        curves_ready=curves_ready,
        cm_ready=cm_ready,
        history=history_data
    )

@app.route("/logout")
def logout():
    session.clear()   # clears any login data
    return redirect(url_for("home"))
@app.route("/predict", methods=["GET", "POST"])
def predict():
    if session.get("role") not in ["developer", "patient"]:
        return redirect(url_for("home"))

    MODEL_PATH = "results/efficientnet_cervical_cells_final"
    UPLOAD_DIR = os.path.join("static", "uploads")
    os.makedirs(UPLOAD_DIR, exist_ok=True)

    prediction = None
    confidence = None
    image_preview = None   # IMPORTANT

    if request.method == "POST":
        file = request.files.get("image")

        if file:
            filepath = os.path.join(UPLOAD_DIR, file.filename)
            file.save(filepath)

            # Read image as bytes (FIRST)
            with open(filepath, "rb") as f:
                image_bytes = f.read()

            # Convert image to Base64 for preview
            image_preview = base64.b64encode(image_bytes).decode("utf-8")

            # Load & preprocess image
            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)

            # Load model
            model = load_model(MODEL_PATH)

            # Predict
            preds = model.predict(img_array)
            class_index = np.argmax(preds)
            confidence = float(np.max(preds)) * 100

            # Class labels
            class_labels = list(sorted(os.listdir("data/SingleCellPAP/Training")))
            prediction = class_labels[class_index]

            # Save prediction to DB
            cursor.execute(
                """
                INSERT INTO prediction_history (username, cell_type, confidence, image)
                VALUES (%s, %s, %s, %s)
                """,
                (
                    session.get("username"),
                    prediction,
                    confidence,
                    image_bytes
                )
            )
            db.commit()

            # Remove file after saving to DB
            os.remove(filepath)

    return render_template(
        "patient_predict.html",
        prediction=prediction,
        confidence=confidence,
        image_preview=image_preview
    )


@app.route("/prediction_history")
def prediction_history():
    if session.get("role") not in ["developer", "patient"]:
        return redirect(url_for("home"))

    cursor.execute(
        """
        SELECT cell_type, confidence, image, created_at
        FROM prediction_history
        WHERE username=%s
        ORDER BY created_at DESC
        """,
        (session.get("username"),)
    )

    rows = cursor.fetchall()
    history = []

    for row in rows:
        cell_type, confidence, image_blob, created_at = row

        # Convert BLOB → Base64
        image_base64 = base64.b64encode(image_blob).decode("utf-8")

        history.append({
            "cell_type": cell_type,
            "confidence": confidence,
            "image": image_base64,
            "created_at": created_at
        })

    return render_template(
        "patient_history.html",
        history=history
    )

@app.route("/feedback", methods=["GET", "POST"])
def feedback():
    if session.get("role") != "patient":
        return redirect(url_for("home"))

    if request.method == "POST":
        rating = request.form.get("rating")
        note = request.form.get("note")

        cursor.execute(
            """
            INSERT INTO feedback (username, rating, note)
            VALUES (%s, %s, %s)
            """,
            (session.get("username"), rating, note)
        )
        db.commit()

        return redirect(url_for("patient_home"))

    return render_template("patient_feedback.html")

@app.route("/manager_feedback")
def manager_feedback():
    if session.get("role") != "manager":
        return redirect(url_for("home"))

    cursor.execute(
        "SELECT id, username, rating, note, status, created_at FROM feedback ORDER BY created_at DESC"
    )
    feedbacks = cursor.fetchall()

    return render_template(
        "manager_feedback.html",
        feedbacks=feedbacks
    )

@app.route("/verify_feedback/<int:fid>")
def verify_feedback(fid):
    if session.get("role") != "manager":
        return redirect(url_for("home"))

    cursor.execute(
        "UPDATE feedback SET status='Verified' WHERE id=%s",
        (fid,)
    )
    db.commit()

    return redirect(url_for("manager_feedback"))

@app.route("/my_feedbacks")
def my_feedbacks():
    if session.get("role") != "patient":
        return redirect(url_for("home"))

    cursor.execute(
        """
        SELECT rating, note, status, created_at
        FROM feedback
        WHERE username=%s
        ORDER BY created_at DESC
        """,
        (session.get("username"),)
    )
    feedbacks = cursor.fetchall()

    return render_template(
        "my_feedbacks.html",
        feedbacks=feedbacks
    )

@app.route("/model_stats")
def model_stats():
    if session.get("role") != "manager":
        return redirect(url_for("home"))

    RESULTS_DIR = "results"

    # Load training history
    history = None
    history_path = os.path.join(RESULTS_DIR, "training_history.json")
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            history = json.load(f)

    # Load classification report
    report = None
    report_path = os.path.join(RESULTS_DIR, "classification_report.txt")
    if os.path.exists(report_path):
        with open(report_path, "r") as f:
            report = f.read()

    # Count total predictions
    cursor.execute("SELECT COUNT(*) FROM prediction_history")
    total_predictions = cursor.fetchone()[0]

    return render_template(
        "manager_model_stats.html",
        history=history,
        report=report,
        total_predictions=total_predictions
    )

@app.route("/manage_users")
def manage_users():
    if session.get("role") != "manager":
        return redirect(url_for("home"))

    cursor.execute("SELECT id, username FROM patient ORDER BY id DESC")
    users = cursor.fetchall()

    return render_template(
        "manager_manage_users.html",
        users=users
    )

@app.route("/delete_user/<int:user_id>")
def delete_user(user_id):
    if session.get("role") != "manager":
        return redirect(url_for("home"))

    cursor.execute("DELETE FROM patient WHERE id=%s", (user_id,))
    db.commit()

    return redirect(url_for("manage_users"))


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
