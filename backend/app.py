from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import numpy as np
import cv2
import joblib
import io

from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load saved classical ML model files
model = joblib.load("models/lung_disease_rf_model.pkl")
label_encoder = joblib.load("models/lung_disease_label_encoder.pkl")
config = joblib.load("models/lung_disease_feature_config.pkl")

IMG_SIZE = config["img_size"]


def preprocess_image_from_bytes(image_bytes, img_size=IMG_SIZE):
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("L")  # grayscale
        image = image.resize((img_size, img_size))
        img = np.array(image)

        # histogram equalization
        img = cv2.equalizeHist(img)

        return img
    except Exception as e:
        raise ValueError(f"Error processing image: {e}")


def extract_features(img):
    features = []

    # 1. HOG features
    hog_features = hog(
        img,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False,
        feature_vector=True
    )
    features.extend(hog_features)

    # 2. LBP features
    radius = 1
    n_points = 8 * radius
    lbp = local_binary_pattern(img, n_points, radius, method="uniform")
    lbp_hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, n_points + 3),
        range=(0, n_points + 2)
    )
    lbp_hist = lbp_hist.astype("float32")
    lbp_hist /= (lbp_hist.sum() + 1e-6)
    features.extend(lbp_hist)

    # 3. GLCM features
    glcm = graycomatrix(
        img,
        distances=[1],
        angles=[0],
        levels=256,
        symmetric=True,
        normed=True
    )
    glcm_features = [
        graycoprops(glcm, "contrast")[0, 0],
        graycoprops(glcm, "dissimilarity")[0, 0],
        graycoprops(glcm, "homogeneity")[0, 0],
        graycoprops(glcm, "energy")[0, 0],
        graycoprops(glcm, "correlation")[0, 0],
        graycoprops(glcm, "ASM")[0, 0]
    ]
    features.extend(glcm_features)

    # 4. Intensity statistics
    intensity_stats = [
        np.mean(img),
        np.std(img),
        np.min(img),
        np.max(img),
        np.median(img)
    ]
    features.extend(intensity_stats)

    return np.array(features, dtype=np.float32)


@app.get("/")
def home():
    return {"message": "Lung Disease Detection API running"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        contents = await file.read()

        img = preprocess_image_from_bytes(contents)
        features = extract_features(img).reshape(1, -1)

        pred = model.predict(features)[0]
        predicted_class = label_encoder.inverse_transform([pred])[0]

        confidence = None
        probabilities = None

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(features)[0]
            confidence = float(np.max(probs))
            probabilities = {
                label_encoder.classes_[i]: float(probs[i])
                for i in range(len(probs))
            }

        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))