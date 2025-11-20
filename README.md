# Spam Detection with Logistic Regression

A from-scratch implementation of logistic regression for email spam detection, including synthetic dataset generation, model training, and visualizations.

## Overview

This project demonstrates binary classification using logistic regression implemented from scratch (without scikit-learn). The model learns to classify emails as spam or non-spam based on two features:
- **spam_keywords**: Number of spam-related keywords in the email
- **num_links**: Number of links in the email

## Features

- Synthetic dataset generation with configurable distributions
- Custom logistic regression implementation with gradient descent
- Binary cross-entropy loss function
- Early stopping and convergence detection
- 3D decision boundary visualization
- Training curve visualization

## Project Structure

```
lesson18/
├── venv/                                      # Virtual environment
├── generate_dataset.py                        # Dataset generation module
├── logistic_regression.py                     # Logistic regression implementation
├── visualize.py                               # Visualization module
├── main.py                                    # Main execution script
├── requirements.txt                           # Python dependencies
├── README.md                                  # This file
├── PRD.md                                     # Product requirements document
├── spam_dataset.csv                           # Generated dataset
└── outputs/
    ├── spam_dataset_with_predictions.csv      # Dataset with predictions
    ├── decision_boundary_3d.png               # 3D visualization
    └── training_curve.png                     # Training curve
```

## Requirements

- Python 3.8+
- numpy >= 1.21.0
- pandas >= 1.3.0
- matplotlib >= 3.4.0

## Installation

1. Clone or navigate to the project directory:
```bash
cd lesson18
```

2. Create a virtual environment:
```bash
python3 -m venv venv
```

3. Activate the virtual environment:
```bash
# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

4. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Running the Complete Workflow

Execute the main script to run the entire pipeline (dataset generation, training, and visualization):

```bash
python main.py
```

Or with the venv python directly:

```bash
venv/bin/python3 main.py
```

### Running Individual Modules

**Generate Dataset Only:**
```bash
python generate_dataset.py
```

**Train Model Only:**
```bash
python logistic_regression.py
```

## Dataset Specifications

The synthetic dataset contains 2,000 email observations with the following distributions:

### Spam Emails (label = 1)
- **spam_keywords**: μ = 10, σ² = 4.5 (clipped to non-negative values)
- **num_links**: μ = 5, σ² = 2 (clipped to non-negative values)
- **Count**: 1,000 samples

### Non-Spam Emails (label = 0)
- **spam_keywords**: μ = 5, σ² = 2 (clipped to non-negative values)
- **num_links**: μ = 2, σ² = 0.5 (clipped to non-negative values)
- **Count**: 1,000 samples

## Model Implementation

### Algorithm

The logistic regression model implements the following steps:

1. **Initialize Parameters**: β₀, β₁, β₂ = 0
2. **Compute Predictions**:
   - Linear combination: z = β₀ + β₁X₁ + β₂X₂
   - Sigmoid activation: ŷ = 1 / (1 + e⁻ᶻ)
3. **Calculate Loss**: Binary cross-entropy: L = -Σ[y log(ŷ) + (1-y) log(1-ŷ)]
4. **Optimize Parameters**: Gradient descent: βⱼ := βⱼ - α · ∂L/∂βⱼ
5. **Convergence Criteria**:
   - Cost change < 0.001
   - Maximum 500 iterations
   - Early stopping after 10 iterations with no improvement

### Hyperparameters

- **Learning Rate**: 0.1
- **Max Iterations**: 500
- **Convergence Threshold**: 0.001
- **Early Stopping Rounds**: 10

## Results

### Model Performance

After training, the model achieves the following performance:

- **Total Iterations**: 120
- **Final Cost**: 0.434008
- **Initial Cost**: 0.693147
- **Cost Reduction**: 0.259139

### Trained Parameters

- **β₀ (intercept)**: -1.456497
- **β₁ (spam_keywords coefficient)**: 0.082718
- **β₂ (num_links coefficient)**: 0.379806

## Visualizations

### 3D Decision Boundary

The 3D visualization shows the decision surface of the logistic regression model in the feature space:

![3D Decision Boundary](outputs/decision_boundary_3d.png)

**Interpretation**:
- **Red points (circles)**: Spam emails
- **Blue points (triangles)**: Non-spam emails
- **Surface**: Predicted probability values (0 to 1)
- **Decision boundary**: Where the surface crosses 0.5 probability

The sigmoid surface smoothly transitions from 0 (non-spam) to 1 (spam) based on the number of spam keywords and links in the email.

### Training Curve

The training curve shows how the cost function (binary cross-entropy loss) decreased during gradient descent optimization:

![Training Curve](outputs/training_curve.png)

**Interpretation**:
- **X-axis**: Training iteration number
- **Y-axis**: Cost (loss) value
- **Trend**: Rapid initial decrease, then gradual convergence
- **Convergence**: Model converged at iteration 120 when cost change fell below the threshold

The smooth decreasing curve indicates successful gradient descent optimization without overfitting or oscillations.

## Implementation Details

### Numerical Stability

The implementation includes several numerical stability features:

- **Sigmoid overflow prevention**: Clipping z values to [-500, 500]
- **Log(0) prevention**: Adding epsilon (1e-15) to predictions
- **Gradient clipping**: Implicit through cost function calculation

### Data Processing

- Normal distribution sampling for feature generation
- Negative value clipping to ensure realistic feature values
- Dataset shuffling for randomization
- CSV export with pandas for easy data manipulation

## Future Enhancements

Potential improvements to the project:

- Additional features (email length, capital letter ratio, etc.)
- Regularization (L1/L2) to prevent overfitting
- Cross-validation for robust performance evaluation
- ROC curve and AUC metrics
- Confusion matrix visualization
- Support for real email datasets
- Multi-class classification
- Alternative optimization algorithms (Adam, RMSprop)

## License

This project is created for educational purposes.

## Author

Generated as part of a machine learning fundamentals course.

## Acknowledgments

- Implementation based on logistic regression theory
- Gradient descent optimization principles
- Binary classification best practices
