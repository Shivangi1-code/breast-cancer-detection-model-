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

# ============================================================
# 📁 PATHS
# ============================================================
cancer_path = "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram images/Breast Cancer Dataset/originaldata/Original Dataset/Cancer"
non_cancer_path = "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram images/Breast Cancer Dataset/originaldata/Original Dataset/Non-Cancer"
mask_path = "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram images/Breast Cancer Dataset/originaldata/Original Dataset/Cancermask"

IMG_SIZE = 224

# ============================================================
# 🧼 PREPROCESS
# ============================================================
def preprocess(img):
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img / 255.0

# ============================================================
# 🎯 ROI EXTRACTION
# ============================================================
def extract_roi(img, mask):
    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE))
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    if np.sum(mask) == 0:
        return img

    return cv2.bitwise_and(img, img, mask=mask)

# ============================================================
# 📦 LOAD DATA
# ============================================================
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

# ============================================================
# 🔀 SPLIT
# ============================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y
)

# ============================================================
# ⚖️ CLASS WEIGHT (OPTIONAL FOR SVM)
# ============================================================
class_weights = compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)

# ============================================================
# 🧠 DENSENET121 FEATURE EXTRACTOR
# ============================================================
base_model = DenseNet121(weights='imagenet', include_top=False, input_shape=(224,224,3))

x = base_model.output
x = GlobalAveragePooling2D()(x)

feature_model = Model(inputs=base_model.input, outputs=x)

# ============================================================
# 🔥 FEATURE EXTRACTION
# ============================================================
print("Extracting features...")

X_train_feat = feature_model.predict(X_train, batch_size=16, verbose=1)
X_test_feat = feature_model.predict(X_test, batch_size=16, verbose=1)

# ============================================================
# 📏 FEATURE SCALING
# ============================================================
scaler = StandardScaler()
X_train_feat = scaler.fit_transform(X_train_feat)
X_test_feat = scaler.transform(X_test_feat)

# ============================================================
# 🤖 SVM CLASSIFIER
# ============================================================
svm = SVC(kernel='rbf', probability=True, class_weight='balanced')
svm.fit(X_train_feat, y_train)

# ============================================================
# 📊 EVALUATION
# ============================================================
# ============================================================
# 📊 EVALUATION (TRAIN + TEST ACCURACY)
# ============================================================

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

# ============================================================
# 🔥 GRAD-CAM (USES CNN ONLY)
# ============================================================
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

# ============================================================
# 🎯 FULL VISUALIZATION
# ============================================================
# ============================================================
# 📏 TUMOR SIZE FUNCTION (ADD HERE)
# ============================================================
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
    # ============================================================
# 📦 TUMOR BOUNDING BOX + SIZE (RECTANGLE)
# ============================================================
def get_tumor_box_and_size(mask_path):

    mask = cv2.imread(mask_path, 0)

    if mask is None:
        return None, None, None

    mask = cv2.resize(mask, (224,224))
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if len(contours) == 0:
        return None, None, None

    # Largest tumor
    c = max(contours, key=cv2.contourArea)

    x, y, w, h = cv2.boundingRect(c)

    # Pixel → mm conversion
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

    # =========================
    # 🔥 PREDICTION (SVM)
    # =========================
    feat = feature_model.predict(img_input)
    feat = scaler.transform(feat)

    prob = svm.predict_proba(feat)[0][1]
    label = "Cancer" if prob > 0.4 else "Non-Cancer"

    # =========================
    # 📦 TUMOR BOX + SIZE
    # =========================
    box, w_cm, h_cm, area = None, None, None, None

    if label == "Cancer" and mask_path is not None:
        result = get_tumor_box_and_size(mask_path)

        if result is not None and result[0] is not None:
            box, w_cm, h_cm, area = result

    # =========================
    # 📏 TUMOR SIZE (CIRCLE)
    # =========================
    tumor_size = "N/A"

    if label == "Cancer" and mask_path is not None:
        tumor_size = calculate_tumor_size(mask_path)

    print("Prediction:", label)
    print("Probability:", prob)
    print("Tumor Size (cm):", tumor_size)

    # =========================
    # 🔥 GRAD-CAM
    # =========================
    heatmap = make_gradcam_heatmap(img_input, base_model)
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = heatmap * 0.4 + roi

    # =========================
    # 🟥 DRAW BOX
    # =========================
    img_box = roi.copy()

    if box is not None:
        x, y, w, h = box
        cv2.rectangle(img_box, (x,y), (x+w, y+h), (0,255,0), 2)

        text = f"{w_cm}x{h_cm} cm"
        cv2.putText(img_box, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)

    # =========================
    # 🎯 FINAL VISUALIZATION
    # =========================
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
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

cm = np.array([[115,6],
               [1,22]])

plt.figure(figsize=(7,6))

sns.heatmap(cm,
            annot=True,
            fmt='d',
            square=True,
            cmap='Blues',
            cbar=True,
            linewidths=1,
            linecolor='black',
            annot_kws={"size":16})

plt.xlabel('Predicted Label', fontsize=14)
plt.ylabel('True Label', fontsize=14)
plt.xticks([0.5,1.5], ['Non-Cancer','Cancer'], fontsize=12)
plt.yticks([0.5,1.5], ['Non-Cancer','Cancer'], fontsize=12)

plt.title('Confusion Matrix of DenseNet121-SVM',
          fontsize=16)

plt.tight_layout()

plt.savefig("IEEE_Confusion_Matrix.tif",
            dpi=300)

plt.show()
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_prob = svm.predict_proba(X_test_feat)[:,1]

fpr, tpr, thresholds = roc_curve(y_test, y_prob)
auc_score = roc_auc_score(y_test, y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, linewidth=2,
         label=f'AUC = {auc_score:.4f}')
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.savefig("ROC_Curve.png", dpi=300, bbox_inches='tight')
plt.show()
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import numpy as np

kf = StratifiedKFold(n_splits=5,
                     shuffle=True,
                     random_state=42)

fold_accuracies = []

for fold, (train_idx, test_idx) in enumerate(kf.split(X, y), 1):

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # DenseNet Features
    X_train_feat = feature_model.predict(X_train, verbose=0)
    X_test_feat = feature_model.predict(X_test, verbose=0)

    # Scaling
    scaler = StandardScaler()
    X_train_feat = scaler.fit_transform(X_train_feat)
    X_test_feat = scaler.transform(X_test_feat)

    # SVM
    svm = SVC(kernel='rbf',
              probability=True,
              class_weight='balanced')

    svm.fit(X_train_feat, y_train)

    pred = svm.predict(X_test_feat)

    acc = accuracy_score(y_test, pred)

    fold_accuracies.append(acc)

    print(f"Fold {fold}: {acc:.4f}")

print("\nCross Validation Results")
print(f"Mean Accuracy: {np.mean(fold_accuracies):.4f}")
print(f"Std Deviation: {np.std(fold_accuracies):.4f}")
show_result(
    "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram Mastery A Robust Dataset for Breast Cancer Detection and Medical Education/Breast Cancer Dataset/originaldata/Original Dataset/Cancer/IMG (100).jpg",
                    "/content/drive/MyDrive/Colab Notebooks/datset/Mammogram images/Breast Cancer Dataset/originaldata/Original Dataset/Cancermask/IMG (100).jpg"
)
