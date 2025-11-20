"""
Logistic Regression Implementation from Scratch
Implements binary classification using gradient descent optimization.
"""

import numpy as np
import pandas as pd


class LogisticRegression:
    """
    Logistic Regression classifier implemented from scratch.
    """

    def __init__(self, learning_rate=0.01, max_iterations=500,
                 convergence_threshold=0.001, early_stopping_rounds=10):
        """
        Initialize Logistic Regression model.

        Parameters:
        -----------
        learning_rate : float
            Step size for gradient descent
        max_iterations : int
            Maximum number of training iterations
        convergence_threshold : float
            Minimum change in cost to consider convergence
        early_stopping_rounds : int
            Stop if no improvement for this many iterations
        """
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.early_stopping_rounds = early_stopping_rounds

        # Model parameters
        self.beta_0 = 0  # Intercept
        self.beta_1 = 0  # Coefficient for feature 1
        self.beta_2 = 0  # Coefficient for feature 2

        # Training history
        self.cost_history = []
        self.iterations_run = 0

    def sigmoid(self, z):
        """
        Sigmoid activation function with numerical stability.

        Parameters:
        -----------
        z : numpy.ndarray
            Linear combination of features

        Returns:
        --------
        numpy.ndarray
            Sigmoid activation values
        """
        # Clip z to prevent overflow
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def compute_predictions(self, X1, X2):
        """
        Compute predictions for given features.

        Parameters:
        -----------
        X1 : numpy.ndarray
            First feature (spam_keywords)
        X2 : numpy.ndarray
            Second feature (num_links)

        Returns:
        --------
        numpy.ndarray
            Predicted probabilities
        """
        z = self.beta_0 + self.beta_1 * X1 + self.beta_2 * X2
        return self.sigmoid(z)

    def compute_cost(self, y_true, y_pred):
        """
        Calculate binary cross-entropy loss.

        Parameters:
        -----------
        y_true : numpy.ndarray
            True labels
        y_pred : numpy.ndarray
            Predicted probabilities

        Returns:
        --------
        float
            Binary cross-entropy loss
        """
        m = len(y_true)

        # Add small epsilon to prevent log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

        # Binary cross-entropy
        cost = -np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred)) / m
        return cost

    def compute_gradients(self, X1, X2, y_true, y_pred):
        """
        Compute gradients for all parameters.

        Parameters:
        -----------
        X1 : numpy.ndarray
            First feature
        X2 : numpy.ndarray
            Second feature
        y_true : numpy.ndarray
            True labels
        y_pred : numpy.ndarray
            Predicted probabilities

        Returns:
        --------
        tuple
            Gradients for (beta_0, beta_1, beta_2)
        """
        m = len(y_true)
        error = y_pred - y_true

        grad_beta_0 = np.sum(error) / m
        grad_beta_1 = np.sum(error * X1) / m
        grad_beta_2 = np.sum(error * X2) / m

        return grad_beta_0, grad_beta_1, grad_beta_2

    def fit(self, X1, X2, y):
        """
        Train the logistic regression model using gradient descent.

        Parameters:
        -----------
        X1 : numpy.ndarray
            First feature (spam_keywords)
        X2 : numpy.ndarray
            Second feature (num_links)
        y : numpy.ndarray
            True labels

        Returns:
        --------
        self
        """
        # Initialize parameters
        self.beta_0 = 0
        self.beta_1 = 0
        self.beta_2 = 0

        self.cost_history = []
        best_cost = float('inf')
        no_improvement_count = 0

        print("Starting training...")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Max iterations: {self.max_iterations}")
        print(f"Convergence threshold: {self.convergence_threshold}")
        print(f"Early stopping rounds: {self.early_stopping_rounds}\n")

        for iteration in range(self.max_iterations):
            # Forward pass: compute predictions
            y_pred = self.compute_predictions(X1, X2)

            # Calculate cost
            cost = self.compute_cost(y, y_pred)
            self.cost_history.append(cost)

            # Compute gradients
            grad_beta_0, grad_beta_1, grad_beta_2 = self.compute_gradients(X1, X2, y, y_pred)

            # Update parameters using gradient descent
            self.beta_0 -= self.learning_rate * grad_beta_0
            self.beta_1 -= self.learning_rate * grad_beta_1
            self.beta_2 -= self.learning_rate * grad_beta_2

            # Check for convergence
            if iteration > 0:
                cost_change = abs(self.cost_history[-2] - self.cost_history[-1])

                # Check if cost improved
                if cost < best_cost:
                    best_cost = cost
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1

                # Print progress every 50 iterations
                if (iteration + 1) % 50 == 0:
                    print(f"Iteration {iteration + 1}: Cost = {cost:.6f}, Cost change = {cost_change:.6f}")

                # Check convergence threshold
                if cost_change < self.convergence_threshold:
                    print(f"\nConverged at iteration {iteration + 1}")
                    print(f"Cost change ({cost_change:.6f}) < threshold ({self.convergence_threshold})")
                    self.iterations_run = iteration + 1
                    break

                # Check early stopping
                if no_improvement_count >= self.early_stopping_rounds:
                    print(f"\nEarly stopping at iteration {iteration + 1}")
                    print(f"No improvement for {self.early_stopping_rounds} consecutive iterations")
                    self.iterations_run = iteration + 1
                    break
        else:
            self.iterations_run = self.max_iterations
            print(f"\nReached maximum iterations ({self.max_iterations})")

        print(f"\nTraining completed!")
        print(f"Final cost: {self.cost_history[-1]:.6f}")
        print(f"Total iterations: {self.iterations_run}")

        return self

    def predict_proba(self, X1, X2):
        """
        Predict probabilities for given features.

        Parameters:
        -----------
        X1 : numpy.ndarray
            First feature
        X2 : numpy.ndarray
            Second feature

        Returns:
        --------
        numpy.ndarray
            Predicted probabilities
        """
        return self.compute_predictions(X1, X2)

    def predict(self, X1, X2, threshold=0.5):
        """
        Predict binary labels for given features.

        Parameters:
        -----------
        X1 : numpy.ndarray
            First feature
        X2 : numpy.ndarray
            Second feature
        threshold : float
            Classification threshold

        Returns:
        --------
        numpy.ndarray
            Predicted binary labels
        """
        probabilities = self.predict_proba(X1, X2)
        return (probabilities >= threshold).astype(int)

    def get_parameters(self):
        """
        Get model parameters.

        Returns:
        --------
        dict
            Dictionary containing beta_0, beta_1, beta_2
        """
        return {
            'beta_0': self.beta_0,
            'beta_1': self.beta_1,
            'beta_2': self.beta_2
        }


def train_and_save_model(dataset_path='spam_dataset.csv', output_path='spam_dataset_with_predictions.csv'):
    """
    Train logistic regression model and save predictions.

    Parameters:
    -----------
    dataset_path : str
        Path to input CSV file
    output_path : str
        Path to output CSV file with predictions
    """
    # Load dataset
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)

    # Extract features and labels
    X1 = df['spam_keywords'].values
    X2 = df['num_links'].values
    y = df['label'].values

    print(f"Dataset loaded: {len(df)} samples\n")

    # Create and train model
    model = LogisticRegression(
        learning_rate=0.1,
        max_iterations=500,
        convergence_threshold=0.001,
        early_stopping_rounds=10
    )

    model.fit(X1, X2, y)

    # Get final parameters
    params = model.get_parameters()
    print(f"\nFinal Model Parameters:")
    print(f"β₀ (intercept): {params['beta_0']:.6f}")
    print(f"β₁ (spam_keywords): {params['beta_1']:.6f}")
    print(f"β₂ (num_links): {params['beta_2']:.6f}")

    # Add predictions to dataset
    df['sigmoid'] = model.predict_proba(X1, X2)

    # Save updated dataset
    df.to_csv(output_path, index=False)
    print(f"\nDataset with predictions saved to {output_path}")

    return model, df


if __name__ == "__main__":
    model, df = train_and_save_model()
