# Product Requirements Document (PRD)
## Spam Detection with Logistic Regression

**Version:** 1.0
**Date:** 2025-11-20
**Author:** AI Assistant
**Status:** Draft

---

## 1. Executive Summary

This project aims to build a spam detection system using logistic regression implemented from scratch. The system will generate a synthetic dataset representing email characteristics, train a custom logistic regression model, and provide visualizations to demonstrate model performance and decision boundaries.

### 1.1 Objectives
- Generate a realistic synthetic dataset for spam detection
- Implement logistic regression algorithm without using ML libraries
- Train and optimize the model using gradient descent
- Visualize the decision boundary and training process
- Demonstrate understanding of core machine learning concepts

---

## 2. Product Overview

### 2.1 Problem Statement
Spam emails are a persistent problem in email communication. This project creates a simplified spam detection system to classify emails based on two key features: number of spam keywords and number of links.

### 2.2 Solution
A from-scratch implementation of logistic regression that:
- Uses synthetic data to simulate real-world spam vs. non-spam email patterns
- Trains a binary classifier to distinguish between spam and legitimate emails
- Provides visual insights into the model's decision-making process

### 2.3 Target Users
- Students learning machine learning fundamentals
- Data scientists understanding logistic regression internals
- Educators teaching binary classification concepts

---

## 3. Functional Requirements

### 3.1 Dataset Generation Module

#### 3.1.1 Dataset Specifications
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| DS-001 | Generate exactly 2,000 observations | Must Have |
| DS-002 | Create two features: `spam_keywords` and `num_links` | Must Have |
| DS-003 | Generate 1,000 spam samples (label=1) | Must Have |
| DS-004 | Generate 1,000 non-spam samples (label=0) | Must Have |
| DS-005 | Use normal distribution for feature generation | Must Have |
| DS-006 | Clip all negative values to 0 | Must Have |
| DS-007 | Shuffle the combined dataset randomly | Must Have |
| DS-008 | Export to CSV format | Must Have |

#### 3.1.2 Feature Distribution Parameters

**Spam Emails (label = 1):**
- `spam_keywords`: μ = 10, σ² = 4.5
- `num_links`: μ = 5, σ² = 2

**Non-Spam Emails (label = 0):**
- `spam_keywords`: μ = 5, σ² = 2
- `num_links`: μ = 2, σ² = 0.5

#### 3.1.3 Output Format
- **File format:** CSV
- **Columns:** `spam_keywords`, `num_links`, `label`
- **File name:** `spam_dataset.csv`

---

### 3.2 Logistic Regression Module

#### 3.2.1 Algorithm Implementation
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| LR-001 | Initialize parameters β₀, β₁, β₂ | Must Have |
| LR-002 | Implement linear combination: z = β₀ + β₁X₁ + β₂X₂ | Must Have |
| LR-003 | Implement sigmoid function: σ(z) = 1/(1 + e⁻ᶻ) | Must Have |
| LR-004 | Calculate binary cross-entropy loss | Must Have |
| LR-005 | Implement gradient computation | Must Have |
| LR-006 | Implement gradient descent optimizer | Must Have |
| LR-007 | Support configurable learning rate | Must Have |
| LR-008 | Track cost function per iteration | Must Have |

#### 3.2.2 Training Configuration
- **Maximum iterations:** 500
- **Convergence threshold:** Cost change < 0.001
- **Early stopping:** No improvement for 10 consecutive iterations
- **Learning rate:** To be determined during implementation (suggested: 0.01 - 0.1)

#### 3.2.3 Mathematical Formulation

**Forward Pass:**
```
z = β₀ + β₁ * spam_keywords + β₂ * num_links
ŷ = 1 / (1 + exp(-z))
```

**Loss Function:**
```
L = -Σ[y * log(ŷ) + (1-y) * log(1-ŷ)]
```

**Gradient Descent Update:**
```
βⱼ := βⱼ - α * ∂L/∂βⱼ
```

#### 3.2.4 Output Requirements
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| LR-009 | Add `sigmoid` column to CSV with predicted probabilities | Must Have |
| LR-010 | Save updated CSV with predictions | Must Have |
| LR-011 | Print final parameters (β₀, β₁, β₂) | Must Have |
| LR-012 | Report final cost and iteration count | Must Have |

---

### 3.3 Visualization Module

#### 3.3.1 3D Visualization
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| VIZ-001 | Create 3D scatter plot with axes: spam_keywords, num_links, probability | Must Have |
| VIZ-002 | Color-code points by actual label (spam vs. non-spam) | Must Have |
| VIZ-003 | Overlay sigmoid surface showing decision boundary | Must Have |
| VIZ-004 | Add axis labels and title | Must Have |
| VIZ-005 | Include legend for spam/non-spam classes | Must Have |
| VIZ-006 | Save as image file | Nice to Have |

#### 3.3.2 2D Training Curve
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| VIZ-007 | Plot cost function vs. iteration number | Must Have |
| VIZ-008 | Label x-axis as "Iteration" | Must Have |
| VIZ-009 | Label y-axis as "Cost" | Must Have |
| VIZ-010 | Add title "Training Curve" | Must Have |
| VIZ-011 | Save as image file | Nice to Have |

---

## 4. Non-Functional Requirements

### 4.1 Technical Requirements
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| NFR-001 | Implement in Python 3.8+ | Must Have |
| NFR-002 | Use virtual environment for dependency isolation | Must Have |
| NFR-003 | Use numpy for numerical computations | Must Have |
| NFR-004 | Use pandas for data manipulation | Must Have |
| NFR-005 | Use matplotlib for visualizations | Must Have |
| NFR-006 | Use mpl_toolkits.mplot3d for 3D plotting | Must Have |
| NFR-007 | No scikit-learn or other ML libraries for model implementation | Must Have |

### 4.2 Performance Requirements
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| NFR-008 | Training should complete within 60 seconds | Should Have |
| NFR-009 | Memory usage should not exceed 500MB | Should Have |
| NFR-010 | Code should handle 2,000 samples efficiently | Must Have |

### 4.3 Code Quality Requirements
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| NFR-011 | Functions should be modular and reusable | Should Have |
| NFR-012 | Include docstrings for all functions | Should Have |
| NFR-013 | Use meaningful variable names | Must Have |
| NFR-014 | Include comments for complex logic | Should Have |

### 4.4 Documentation Requirements
| Requirement ID | Description | Priority |
|---------------|-------------|----------|
| NFR-015 | Include README with setup instructions | Must Have |
| NFR-016 | Document dependencies in requirements.txt | Must Have |
| NFR-017 | Include usage examples | Should Have |
| NFR-018 | Include output visualization graphs in README.md | Must Have |

---

## 5. Project Deliverables

### 5.1 Code Files
- `generate_dataset.py` - Dataset generation script
- `logistic_regression.py` - Logistic regression implementation
- `visualize.py` - Visualization generation
- `main.py` - Main execution script (optional)

### 5.2 Data Files
- `spam_dataset.csv` - Original generated dataset
- `spam_dataset_with_predictions.csv` - Dataset with sigmoid predictions

### 5.3 Visualization Files
- `decision_boundary_3d.png` - 3D visualization of decision boundary
- `training_curve.png` - 2D plot of cost reduction

### 5.4 Documentation
- `README.md` - Setup and usage instructions (must include embedded visualization graphs)
- `requirements.txt` - Python dependencies
- `PRD.md` - This document

---

## 6. Technical Specifications

### 6.1 Environment Setup
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 6.2 Dependencies
```
numpy>=1.21.0
pandas>=1.3.0
matplotlib>=3.4.0
```

### 6.3 Project Structure
```
lesson18/
├── venv/
├── generate_dataset.py
├── logistic_regression.py
├── visualize.py
├── main.py
├── requirements.txt
├── README.md
├── PRD.md
├── spam_dataset.csv
└── outputs/
    ├── spam_dataset_with_predictions.csv
    ├── decision_boundary_3d.png
    └── training_curve.png
```

---

## 7. Success Criteria

### 7.1 Dataset Quality
- Dataset contains exactly 2,000 rows
- Features show expected statistical properties (mean, variance)
- Clear separation between spam and non-spam distributions
- No negative values present

### 7.2 Model Performance
- Model converges within 500 iterations
- Final cost is significantly lower than initial cost
- Predicted probabilities align with actual labels
- Decision boundary visually separates the two classes

### 7.3 Visualization Quality
- 3D plot clearly shows decision surface
- Training curve shows decreasing trend
- All plots are properly labeled and readable
- Both visualization graphs are embedded in README.md for easy viewing

---

## 8. Assumptions and Constraints

### 8.1 Assumptions
- Normal distribution adequately represents feature distributions
- Two features are sufficient for spam detection demonstration
- Synthetic data patterns simulate real-world scenarios
- Linear decision boundary is appropriate for this dataset

### 8.2 Constraints
- Must not use pre-built ML model libraries
- Limited to 2,000 samples for computational efficiency
- Binary classification only (spam vs. non-spam)
- No hyperparameter tuning required

---

## 9. Risks and Mitigations

| Risk | Impact | Probability | Mitigation |
|------|--------|-------------|------------|
| Model fails to converge | High | Low | Implement proper learning rate and early stopping |
| Numerical instability in sigmoid | Medium | Medium | Use stable sigmoid implementation with overflow handling |
| Poor class separation | Medium | Low | Validate distribution parameters create separable data |
| Memory issues with visualization | Low | Low | Use appropriate plot resolution and sampling |

---

## 10. Future Enhancements

### 10.1 Potential Features
- Support for additional features (e.g., email length, capital letter ratio)
- Multi-class classification
- Regularization (L1/L2)
- Cross-validation
- ROC curve and AUC metrics
- Confusion matrix visualization
- Real email dataset integration

### 10.2 Scalability Improvements
- Batch gradient descent
- Mini-batch support
- Stochastic gradient descent option
- Support for larger datasets

---

## 11. Approval

| Role | Name | Signature | Date |
|------|------|-----------|------|
| Project Owner | TBD | | |
| Technical Lead | TBD | | |
| Stakeholder | TBD | | |

---

## 12. Revision History

| Version | Date | Author | Description |
|---------|------|--------|-------------|
| 1.0 | 2025-11-20 | AI Assistant | Initial PRD creation |

---

## Appendix A: Glossary

- **Logistic Regression:** A statistical model for binary classification
- **Sigmoid Function:** S-shaped function mapping real numbers to (0,1)
- **Gradient Descent:** Optimization algorithm for minimizing loss function
- **Binary Cross-Entropy:** Loss function for binary classification
- **Early Stopping:** Technique to prevent overfitting by stopping training early
- **Decision Boundary:** Surface separating different classes in feature space

---

## Appendix B: References

- Binary Classification Theory
- Gradient Descent Optimization
- Logistic Regression Mathematics
- Data Visualization Best Practices
