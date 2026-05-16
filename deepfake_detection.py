# =========================
# DEEPFAKE DETECTION PROJECT
# Feature-based machine learning approach using Random Forest
# =========================

# os is used to work with folders and file paths.
# In this project, it helps us open the "dataset/real" and "dataset/fake" folders.
import os

# cv2 is OpenCV.
# It is used for image processing, such as reading images, resizing images,
# detecting edges, and calculating blur.
import cv2

# numpy is used for numerical calculations.
# It helps calculate statistics such as mean and standard deviation.
import numpy as np

# pandas is used to create a readable table of example predictions.
import pandas as pd

# matplotlib is used to create and save graphs.
import matplotlib

# TkAgg sets the backend used by matplotlib.
# This helps matplotlib work properly when running locally in some environments.
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

# RandomForestClassifier is the machine learning model used in this project.
# It is a supervised classification model that learns patterns from labelled data.
from sklearn.ensemble import RandomForestClassifier

# train_test_split is used to divide the dataset into training and testing data.
from sklearn.model_selection import train_test_split

# These metrics are used to evaluate model performance.
# accuracy_score gives the overall percentage of correct predictions.
# confusion_matrix shows correct and incorrect predictions for each class.
# classification_report gives precision, recall, and F1-score.
# ConfusionMatrixDisplay is used to create a visual confusion matrix.
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)


# =========================
# 1. FEATURE EXTRACTION
# =========================

def extract_features(image_path):
    """
    This function takes one image path as input and extracts four numerical features.

    These features are:
    1. Mean intensity
    2. Standard deviation of intensity
    3. Edge density
    4. Blur score

    The purpose is to convert each image into numbers that a machine learning model
    can understand.
    """

    # Read the image in grayscale.
    # Grayscale means the image is converted into black-and-white intensity values.
    # This reduces complexity because the model only analyses brightness patterns,
    # not colour channels.
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # Resize every image to the same size: 128 by 128 pixels.
    # Machine learning models need consistent input sizes.
    image = cv2.resize(image, (128, 128))

    # Calculate the average brightness of the image.
    # Fake and real images may have slightly different lighting or pixel intensity patterns.
    mean_intensity = np.mean(image)

    # Calculate how much the pixel brightness values vary.
    # A higher standard deviation means there is more contrast in the image.
    std_intensity = np.std(image)

    # Detect edges using the Canny edge detection algorithm.
    # Edges are areas where pixel intensity changes sharply.
    # This may help detect inconsistencies in facial boundaries, textures, or artefacts.
    edges = cv2.Canny(image, 100, 200)

    # Calculate edge density.
    # This measures the percentage of pixels that are detected as edges.
    # edges > 0 means we count only the pixels that are part of an edge.
    edge_density = np.sum(edges > 0) / edges.size

    # Calculate blur score using the variance of the Laplacian.
    # The Laplacian highlights rapid changes in the image.
    # A low value usually means the image is blurry.
    # A high value usually means the image is sharper.
    blur_score = cv2.Laplacian(image, cv2.CV_64F).var()

    # Return the four features as a list.
    # This list becomes one row in the machine learning dataset.
    return [mean_intensity, std_intensity, edge_density, blur_score]


# =========================
# 2. LOAD DATASET
# =========================

# X stores the input features for every image.
# Each row in X will contain:
# [mean intensity, standard deviation, edge density, blur score]
X = []

# y stores the label for every image.
# 0 means real.
# 1 means fake.
y = []

# This loop goes through two folders:
# dataset/real and dataset/fake.
#
# label_name is the folder name.
# label_value is the numerical class label used by the model.
for label_name, label_value in [("real", 0), ("fake", 1)]:

    # Build the folder path.
    # Example: dataset/real
    # Example: dataset/fake
    folder_path = os.path.join("dataset", label_name)

    # Go through every file inside the current folder.
    for filename in os.listdir(folder_path):

        # Only process image files.
        # This prevents errors if there are non-image files in the folder.
        if filename.lower().endswith((".png", ".jpg", ".jpeg")):

            # Create the full path to the image.
            image_path = os.path.join(folder_path, filename)

            # Extract the four numerical features from the image.
            features = extract_features(image_path)

            # Add the extracted features to X.
            X.append(features)

            # Add the correct label to y.
            # Real images get label 0.
            # Fake images get label 1.
            y.append(label_value)

# Convert X and y from Python lists into NumPy arrays.
# NumPy arrays are the format expected by scikit-learn models.
X = np.array(X)
y = np.array(y)

# Print basic dataset information.
# This is useful for checking that the dataset loaded correctly.
print("Dataset loaded")
print("Total images:", len(X))
print("Real images:", np.sum(y == 0))
print("Fake images:", np.sum(y == 1))


# =========================
# 3. TRAIN / TEST SPLIT
# =========================

# Split the dataset into training and testing sets.
#
# X_train and y_train are used to train the model.
# X_test and y_test are used to evaluate the model on unseen data.
#
# test_size=0.2 means 20% of the data is used for testing.
# random_state=42 makes the split reproducible.
# stratify=y keeps the same real/fake class balance in both train and test sets.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 4. TRAIN RANDOM FOREST MODEL
# =========================

# Create the Random Forest model.
#
# Random Forest is an ensemble model.
# It builds many decision trees and combines their predictions.
#
# n_estimators=100 means the model creates 100 decision trees.
# random_state=42 makes the training reproducible.
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model using the training features and labels.
# The model learns patterns that separate real and fake images.
model.fit(X_train, y_train)


# =========================
# 5. MAKE EXAMPLE PREDICTIONS
# =========================

# Use the trained model to predict labels for the test data.
# The model has not seen this test data during training.
y_pred = model.predict(X_test)

# Create a table showing the first 10 test examples.
# This helps demonstrate how the model makes predictions based on extracted features.
examples = pd.DataFrame({
    "Mean Intensity": X_test[:10, 0],
    "Standard Deviation": X_test[:10, 1],
    "Edge Density": X_test[:10, 2],
    "Blur Score": X_test[:10, 3],
    "Actual": y_test[:10],
    "Predicted": y_pred[:10]
})

# Convert numeric labels into readable labels.
# 0 becomes Real.
# 1 becomes Fake.
label_map = {0: "Real", 1: "Fake"}

examples["Actual"] = examples["Actual"].map(label_map)
examples["Predicted"] = examples["Predicted"].map(label_map)

# Print the example predictions table.
print("\n=== Example Predictions ===")
print(examples)


# =========================
# 6. FINAL MODEL RESULTS
# =========================

print("\n=== Final Results ===")

# Accuracy measures how many predictions were correct overall.
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# The confusion matrix shows:
# - Real images correctly predicted as real
# - Real images incorrectly predicted as fake
# - Fake images incorrectly predicted as real
# - Fake images correctly predicted as fake
print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# The classification report gives more detailed evaluation metrics:
#
# Precision:
# Out of everything predicted as a class, how many were correct?
#
# Recall:
# Out of all true examples of a class, how many did the model find?
#
# F1-score:
# A balance between precision and recall.
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))


# =========================
# 7. CONFUSION MATRIX PLOT
# =========================

# Create a visual confusion matrix.
# This makes the model results easier to understand in the report/demo.
ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["Real", "Fake"]
)

# Add a title to the graph.
plt.title("Feature-Based Deepfake Detection Confusion Matrix")

# Save the confusion matrix as an image file.
plt.savefig("confusion_matrix.png")

# Close the plot so it does not stay open in memory.
plt.close()


# =========================
# 8. FEATURE IMPORTANCE PLOT
# =========================

# These are the names of the four features extracted from each image.
feature_names = [
    "Mean Intensity",
    "Standard Deviation",
    "Edge Density",
    "Blur Score"
]

# Random Forest can show how important each feature was for prediction.
# Higher importance means the feature contributed more to the model's decisions.
importances = model.feature_importances_

# Create a new figure for the feature importance graph.
plt.figure()

# Create a bar chart showing each feature and its importance score.
plt.bar(feature_names, importances)

# Add graph title and axis labels.
plt.title("Feature Importance for Deepfake Detection")
plt.xlabel("Image Features")
plt.ylabel("Importance Score")

# Rotate feature names slightly so they are easier to read.
plt.xticks(rotation=30)

# Automatically adjust spacing so labels do not get cut off.
plt.tight_layout()

# Save the feature importance graph as an image file.
plt.savefig("feature_importance.png")

# Close the plot.
plt.close()

# Final confirmation message.
print("Graphs saved: confusion_matrix.png and feature_importance.png")