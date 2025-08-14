# Svm-breast-cancer-classification
Support Vector Machines (SVMs) are powerful work by finding the optimal hyperplane that separates different classes in both linear and non-linear datasets. Using Python libraries like scikit-learn for implementation, along with NumPy for data manipulation and Matplotlib for visualization, SVMs effectively analyze complex datasets and solve easily.

 Code for Support Vector Machines (SVM) :

 # Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

def main():
    print("\nSVM for Breast Cancer Classification (Linear & RBF Kernels)\n")

    # 1. Load and prepare dataset
    print("Loading breast cancer dataset...")
    data = datasets.load_breast_cancer()
    X = data.data[:, :2]  # Use first two features for visualization
    y = data.target
    
    # Standardize features
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    # 2. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    # 3. Train SVM models
    print("\nTraining models...")
    
    # Linear kernel
    svm_linear = SVC(kernel='linear', C=1.0, random_state=42)
    svm_linear.fit(X_train, y_train)
    
    # RBF kernel
    svm_rbf = SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)
    svm_rbf.fit(X_train, y_train)

    # 4. Model evaluation
    def evaluate_model(model, X_test, y_test):
        y_pred = model.predict(X_test)
        print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
    
    print("\nLinear Kernel Performance:")
    evaluate_model(svm_linear, X_test, y_test)
    
    print("\nRBF Kernel Performance:")
    evaluate_model(svm_rbf, X_test, y_test)

    # 5. Visualization
    def plot_decision_boundary(model, X, y, title):
        plt.figure(figsize=(10, 6))
        
        # Create mesh
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, 500),
            np.linspace(y_min, y_max, 500)
        )
        
        # Predictions
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        
        # Plot
        plt.contourf(xx, yy, Z, alpha=0.3)
        plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', s=50)
        plt.title(title, pad=20)
        plt.xlabel("Mean Radius (standardized)")
        plt.ylabel("Mean Texture (standardized)")
        plt.colorbar()
        plt.show()

    print("\nPlotting decision boundaries...")
    plot_decision_boundary(svm_linear, X_train, y_train, "SVM with Linear Kernel")
    plot_decision_boundary(svm_rbf, X_train, y_train, "SVM with RBF Kernel")

    # 6. Hyperparameter tuning
    print("\nPerforming hyperparameter tuning...")
    param_grid = {
        'C': [0.01, 0.1, 1, 10, 100],
        'gamma': [0.0001, 0.001, 0.01, 0.1, 1, 'scale', 'auto']
    }
    
    grid = GridSearchCV(
        SVC(kernel='rbf', random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy'
    )
    grid.fit(X_train, y_train)
    
    print("\nBest parameters:", grid.best_params_)
    print("Best CV score: {:.4f}".format(grid.best_score_))
    
    # Evaluate best model
    best_model = grid.best_estimator_
    print("\nBest Model Performance:")
    evaluate_model(best_model, X_test, y_test)

if __name__ == "__main__":
    main()

Explanation of the Code:

 => Loading the Dataset: The breast cancer dataset is loaded from sklearn.datasets.

 => Data Preparation: The dataset is split into training and testing sets, and only the first two features are used for visualization.

 => Training SVMs: Two SVM models are trained: one with a linear kernel and another with an RBF kernel.

 => Visualization: A function is defined to visualize the decision boundaries of the trained SVMs.

 => Hyperparameter Tuning: GridSearchCV is used to find the best hyperparameters for the RBF kernel SVM.

 => Evaluation: The best model is evaluated on the test set, and a classification report and confusion matrix are printed.

Dataset Overview :

     Purpose: The breast cancer dataset is designed to assist in classifying tumors into two categories: malignant (cancerous) and benign (non-cancerous).

Features:

Radius: Mean distance from the center to points on the perimeter.

Texture: Standard deviation of gray-scale values.

Perimeter: Length of the boundary of the tumor.

Area: Size of the tumor.

Smoothness: Local variation in radius lengths.

Compactness: (Perimeter² / Area) - 1.0.

Concavity: Severity of concave portions of the contour.

Symmetry: Measure of how similar the two sides of the tumor are.

Fractal Dimension: Complexity of the tumor shape.

Importance for SVM :

  => Training: The dataset is essential for training SVM models, allowing them to learn the distinguishing features between malignant and benign tumors.

  => Evaluation: It provides a benchmark for evaluating the performance of different machine learning algorithms, particularly in terms of accuracy, precision, and recall.
