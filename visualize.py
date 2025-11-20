"""
Visualization Module for Spam Detection
Creates 3D decision boundary plot and 2D training curve visualization.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def plot_decision_boundary_3d(df, model, output_path='decision_boundary_3d.png'):
    """
    Create 3D visualization of decision boundary.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset with features and labels
    model : LogisticRegression
        Trained logistic regression model
    output_path : str
        Path to save the plot
    """
    print("Creating 3D decision boundary plot...")

    # Create figure
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')

    # Separate spam and non-spam data
    spam_data = df[df['label'] == 1]
    non_spam_data = df[df['label'] == 0]

    # Plot spam data points (red)
    ax.scatter(spam_data['spam_keywords'],
               spam_data['num_links'],
               spam_data['sigmoid'],
               c='red', marker='o', alpha=0.6, s=20, label='Spam')

    # Plot non-spam data points (blue)
    ax.scatter(non_spam_data['spam_keywords'],
               non_spam_data['num_links'],
               non_spam_data['sigmoid'],
               c='blue', marker='^', alpha=0.6, s=20, label='Non-Spam')

    # Create mesh grid for decision surface
    x1_min, x1_max = df['spam_keywords'].min() - 1, df['spam_keywords'].max() + 1
    x2_min, x2_max = df['num_links'].min() - 1, df['num_links'].max() + 1

    x1_range = np.linspace(x1_min, x1_max, 50)
    x2_range = np.linspace(x2_min, x2_max, 50)
    X1_mesh, X2_mesh = np.meshgrid(x1_range, x2_range)

    # Compute sigmoid surface
    Z = model.predict_proba(X1_mesh.ravel(), X2_mesh.ravel())
    Z = Z.reshape(X1_mesh.shape)

    # Plot decision surface
    surf = ax.plot_surface(X1_mesh, X2_mesh, Z,
                           alpha=0.3, cmap='viridis',
                           linewidth=0, antialiased=True)

    # Add colorbar
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5, label='Predicted Probability')

    # Labels and title
    ax.set_xlabel('Spam Keywords', fontsize=10, labelpad=10)
    ax.set_ylabel('Number of Links', fontsize=10, labelpad=10)
    ax.set_zlabel('Predicted Probability', fontsize=10, labelpad=10)
    ax.set_title('3D Decision Boundary - Spam Detection', fontsize=14, pad=20)

    # Legend
    ax.legend(loc='upper left', fontsize=10)

    # Set viewing angle
    ax.view_init(elev=20, azim=45)

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"3D plot saved to {output_path}")

    plt.close()


def plot_training_curve(model, output_path='training_curve.png'):
    """
    Create 2D plot of cost function over iterations.

    Parameters:
    -----------
    model : LogisticRegression
        Trained logistic regression model with cost history
    output_path : str
        Path to save the plot
    """
    print("Creating training curve plot...")

    # Create figure
    plt.figure(figsize=(10, 6))

    # Plot cost history
    iterations = range(1, len(model.cost_history) + 1)
    plt.plot(iterations, model.cost_history, 'b-', linewidth=2)

    # Labels and title
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Cost', fontsize=12)
    plt.title('Training Curve - Cost Function Reduction', fontsize=14, pad=15)

    # Grid
    plt.grid(True, alpha=0.3, linestyle='--')

    # Add annotations
    initial_cost = model.cost_history[0]
    final_cost = model.cost_history[-1]
    plt.annotate(f'Initial: {initial_cost:.4f}',
                xy=(1, initial_cost),
                xytext=(10, initial_cost),
                fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.5))
    plt.annotate(f'Final: {final_cost:.4f}',
                xy=(len(model.cost_history), final_cost),
                xytext=(len(model.cost_history) - 50, final_cost + 0.05),
                fontsize=10,
                bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.5),
                arrowprops=dict(arrowstyle='->', color='black', lw=1))

    # Save plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Training curve saved to {output_path}")

    plt.close()


def create_all_visualizations(dataset_path='spam_dataset_with_predictions.csv',
                              model=None,
                              output_dir='outputs'):
    """
    Create all visualizations for the project.

    Parameters:
    -----------
    dataset_path : str
        Path to dataset with predictions
    model : LogisticRegression
        Trained model
    output_dir : str
        Directory to save output files
    """
    import os

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Load dataset
    print(f"Loading dataset from {dataset_path}...")
    df = pd.read_csv(dataset_path)

    # Create visualizations
    plot_decision_boundary_3d(df, model, f'{output_dir}/decision_boundary_3d.png')
    plot_training_curve(model, f'{output_dir}/training_curve.png')

    print("\nAll visualizations created successfully!")


if __name__ == "__main__":
    # This script is designed to be imported and used with a trained model
    # For standalone use, you would need to train the model first
    print("This module should be imported and used with a trained model.")
    print("Run main.py to execute the complete workflow.")
