# Ensemble Learning Methods in Python

-----

## Project Overview

This Python script provides a comprehensive demonstration of various ensemble learning techniques for classification. It explores how combining multiple machine learning models can lead to improved performance and more robust predictions compared to individual models.

The script includes a from-scratch implementation of a `MajorityVoteClassifier` and utilizes Scikit-learn's powerful ensemble methods like Bagging and AdaBoost. It uses the classic Iris and Wine datasets to train, evaluate, and visualize the performance of these techniques.

-----

## Techniques Covered

This project implements and compares the following ensemble methods:

  * **Majority Vote Classifier**: A custom, from-scratch implementation of a hard and soft voting ensemble classifier.
  * **Bagging (Bootstrap Aggregating)**: Using Scikit-learn's `BaggingClassifier` to reduce variance, demonstrated with a comparison to a single decision tree.
  * **Boosting (AdaBoost)**: Using Scikit-learn's `AdaBoostClassifier` to build a strong classifier from a sequence of weak learners.
  * **Voting Classifier**: A final comparison using Scikit-learn's `VotingClassifier` alongside other individual and ensemble models.
  * **Performance Evaluation**: Models are evaluated using 10-fold cross-validation, accuracy scores, and ROC AUC metrics.
  * **Hyperparameter Tuning**: `GridSearchCV` is used to find the optimal parameters for the Bagging and AdaBoost models.
  * **Visualization**: Includes plots for decision boundaries and AdaBoost error convergence to provide an intuitive understanding of model behavior.

-----

## Technology Stack

The project is built using standard Python data science libraries:

  * **Scikit-learn**: For machine learning models, pipelines, and evaluation metrics.
  * **NumPy**: For numerical operations.
  * **Pandas**: For data manipulation and loading the Wine dataset.
  * **Matplotlib**: For creating visualizations of decision boundaries and error plots.
  * **six**: A utility library for Python 2 and 3 compatibility, used in the custom classifier.

-----

## Setup and Usage

To run this script on your local machine, follow these steps.

### 1\. Prerequisites

  * Python 3.8 or higher
  * pip package manager

### 2\. Installation

Clone the repository and install the required dependencies. It is recommended to use a virtual environment.

```bash
# Clone the repository
git clone https://github.com/Sanele4848/Ensemble-Learning-Combining-Models-for-Improved-Performance.git
cd Ensemble-Learning-Combining-Models-for-Improved-Performance
# cd ...

# Install dependencies
pip install numpy pandas scikit-learn matplotlib six
```

### 3\. Execution

Run the script from your terminal. It will execute all demonstrations, print the evaluation results to the console, and display the Matplotlib plots.

```bash
python your_script_name.py
```

-----

## Code Highlights

  * **`MajorityVoteClassifier` Class**: A custom estimator built from scratch to demonstrate the inner workings of a voting ensemble. It is compatible with the Scikit-learn API, allowing it to be used in pipelines and grid searches.
  * **Bagging vs. Single Tree Visualization**: The script generates a side-by-side plot comparing the decision boundary of a single, unpruned decision tree with that of a Bagging classifier. This visually demonstrates how bagging smooths the decision boundary and reduces overfitting.
  * **AdaBoost Error Convergence Plot**: A plot is generated to show how the training and test error for the AdaBoost model changes with each boosting iteration, providing insight into the model's learning process.
  * **Comprehensive Model Showdown**: A final comparison table is printed, ranking various individual and ensemble classifiers by their cross-validated accuracy on the Iris dataset, offering a clear summary of their relative performance.
