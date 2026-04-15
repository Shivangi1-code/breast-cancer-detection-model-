# breast-cancer-detection-model-
# here we use the Densenet121 with svm to detect breast cancer with tumor size and Grad-CAM. it gives accuracy 99.65% and test accuracy is 98.95 %
# code 
# ============================================================
# here import files for deep learning
# ============================================================

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.models import Model

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from sklearn.utils.class_weight import compute_class_weight


# 📁 PATHS

cancer_path = "/content/drive/MyDrive/Colab Notebooks/datset/Breast Cancer Dataset/originaldata/Original Dataset/Cancer"
non_cancer_path = "/content/drive/MyDrive/Colab Notebooks/datset/Breast Cancer Dataset/originaldata/Original Dataset/Non-Cancer"
mask_path = "/content/drive/MyDrive/Colab Notebooks/datset/Breast Cancer Dataset/originaldata/Original Dataset/Cancermask"

IMG_SIZE = 224

# ============================================================
# PREPROCESSING STEP with image size 224*224
# ============================================================
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img / 255.0


# ROI EXTRACTION

def extract_roi(img, mask):
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    if np.sum(mask) == 0:
        return img

    return cv2.bitwise_and(img, img, mask=mask)


# LOAD DATASET

X, y = [], []

def load_data(path, label):
    for file in os.listdir(path):
        img_path = os.path.join(path, file)
        img = cv2.imread(img_path)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Mask
        m_path = os.path.join(mask_path, file)
        if os.path.exists(m_path):
            mask = cv2.imread(m_path, 0)
            img = extract_roi(img, mask)

        img = preprocess(img)

        X.append(img)
        y.append(label)

load_data(cancer_path, 1)
load_data(non_cancer_path, 0)

X = np.array(X)
y = np.array(y)


# TEST(20%) AND TRAIN(80%) SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)


# CLASS WEIGHT 

class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)


# DENSENET121 for FEATURE EXTRACTOR

base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224,224,3))

x = base_model.output
x = GlobalAveragePooling2D()(x)

feature_model = Model(inputs=base_model.input, outputs=x)

#  FEATURE EXTRACTION

print("Extracting features...")

X_train_feat = feature_model.predict(X_train, batch_size=16, verbose=1)
X_test_feat = feature_model.predict(X_test, batch_size=16, verbose=1)


#  FEATURE SCALING

scaler = StandardScaler()
X_train_feat = scaler.fit_transform(X_train_feat)
X_test_feat = scaler.transform(X_test_feat)


#  SVM CLASSIFIER used for cancer and non-cancer detection

svm = SVC(kernel='rbf', probability=True, class_weight='balanced')
svm.fit(X_train_feat, y_train)



# 📊 EVALUATION (TRAIN + TEST ACCURACY)


# Train Accuracy
train_pred = svm.predict(X_train_feat)
train_acc = accuracy_score(y_train, train_pred)

# Test Accuracy
test_pred = svm.predict(X_test_feat)
test_acc = accuracy_score(y_test, test_pred)

print("\n===== FINAL RESULTS =====")
print(f"Train Accuracy: {train_acc:.4f}")
print(f"Test Accuracy: {test_acc:.4f}")

# Detailed Report
print("\n--- Classification Report (Test) ---")
print(classification_report(y_test, test_pred))
from sklearn.metrics import roc_auc_score

y_prob = svm.predict_proba(X_test_feat)[:, 1]
auc = roc_auc_score(y_test, y_prob)

print(f"AUC Score: {auc:.4f}")
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, test_pred)
print("\nConfusion Matrix:\n", cm)


#  GRAD-CAM 

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="conv5_block16_concat"):

    grad_model = tf.keras.models.Model(
        [model.inputs],
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = tf.reduce_mean(predictions)

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0,1,2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.reduce_max(heatmap)
    return heatmap.numpy()



# TUMOR SIZE FUNCTION 
def calculate_tumor_size(mask_path):

    mask = cv2.imread(mask_path, 0)

    if mask is None:
        return "No Mask"

    mask = cv2.resize(mask, (224,224))
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    tumor_pixels = np.sum(mask == 255)

    if tumor_pixels == 0:
        return "No Tumor"

    pixel_spacing_mm = 0.1  # adjust if dataset known

    area_mm2 = tumor_pixels * (pixel_spacing_mm ** 2)
    diameter_mm = 2 * np.sqrt(area_mm2 / np.pi)

    return round(diameter_mm / 10, 2)  # in cm

def get_tumor_box_and_size(mask_path):

    mask = cv2.imread(mask_path, 0)

    if mask is None:
        return None, None, None

    mask = cv2.resize(mask, (224,224))
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)


    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None, None, None

 
    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)

  
    pixel_spacing = 0.1  # mm per pixel (adjust if known)

    width_cm = (w * pixel_spacing) / 10
    height_cm = (h * pixel_spacing) / 10

    area_cm2 = (w * h * (pixel_spacing**2)) / 100

    return (x, y, w, h), round(width_cm,2), round(height_cm,2), round(area_cm2,2)
def show_result(img_path, mask_path=None):

    img = cv2.imread(img_path)
    img = cv2.resize(img, (224,224))

    roi = img.copy()

    if mask_path:
        mask = cv2.imread(mask_path, 0)
        if mask is not None:
            roi = extract_roi(img, mask)

    img_input = np.expand_dims(roi/255.0, axis=0)

  
    feat = feature_model.predict(img_input)
    feat = scaler.transform(feat)

    prob = svm.predict_proba(feat)[0][1]
    label = "Cancer" if prob > 0.4 else "Non-Cancer"

   
    #  TUMOR BOX + SIZE
  
    box, w_cm, h_cm, area = None, None, None, None

    if label == "Cancer" and mask_path is not None:
        result = get_tumor_box_and_size(mask_path)

        if result is not None and result[0] is not None:
            box, w_cm, h_cm, area = result

   
    #  TUMOR SIZE 
    
    tumor_size = "N/A"

    if label == "Cancer" and mask_path is not None:
        tumor_size = calculate_tumor_size(mask_path)

    print("Prediction:", label)
    print("Probability:", prob)
    print("Tumor Size (cm):", tumor_size)

   
    #  GRAD-CAM
 
    heatmap = make_gradcam_heatmap(img_input, base_model)
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = heatmap * 0.4 + roi

  
    #  DRAW BOX
 
    img_box = roi.copy()

    if box is not None:
        x, y, w, h = box
        cv2.rectangle(img_box, (x,y), (x+w, y+h), (0,255,0), 2)

        text = f"{w_cm}x{h_cm} cm"
        cv2.putText(img_box, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    plt.figure(figsize=(12,4))

    # Original
    plt.subplot(1,3,1)
    plt.title("Original")
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # ROI + Box
    plt.subplot(1,3,2)
    plt.title("Tumor ROI + Size")
    plt.imshow(cv2.cvtColor(img_box, cv2.COLOR_BGR2RGB))
    plt.axis('off')

    # Grad-CAM
    size_text = "No Tumor" if w_cm is None else f"{w_cm}x{h_cm} cm"

    plt.subplot(1,3,3)
    plt.title(f"{label} | {size_text}")
    plt.imshow(overlay.astype("uint8"))
    plt.axis('off')

    plt.tight_layout()
    plt.show()
output 
show_result(
    "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram Mastery A Robust Dataset/Breast Cancer Dataset/originaldata/Original Dataset/Cancer/IMG (100).jpg",
                    "/content/drive/MyDrive/Colab Notebooks/datset/Breast Cancer Dataset/originaldata/Original Dataset/Cancermask/IMG (100).jpg"
)
1/1 ━━━━━━━━━━━━━━━━━━━━ 0s 248ms/step
Prediction: Cancer
Probability: 0.99112228738952
Tumor Size (cm): 0.78
/usr/local/lib/python3.12/dist-packages/keras/src/models/functional.py:241: UserWarning: The structure of `inputs` doesn't match the expected structure.
Expected: [['keras_tensor']]
Received: inputs=Tensor(shape=(1, 224, 224, 3))
  warnings.warn(msg)
Prediction: Non-Cancer
Probability: 0.0008135980773918917
Tumor Size (cm): N/A
