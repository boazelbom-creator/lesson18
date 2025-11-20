"""
Main Execution Script for Spam Detection Project
Orchestrates the complete workflow: dataset generation, model training, and visualization.
"""

import os
from generate_dataset import generate_spam_dataset, save_dataset
from logistic_regression import LogisticRegression
import pandas as pd
from visualize import create_all_visualizations


def main():
    """
    Execute the complete spam detection workflow.
    """
    print("=" * 70)
    print("SPAM DETECTION WITH LOGISTIC REGRESSION")
    print("=" * 70)
    print()

    # Step 1: Generate Dataset
    print("STEP 1: Generating Dataset")
    print("-" * 70)
    df = generate_spam_dataset(
        n_samples=2000,
        spam_params={'spam_keywords': (10, 4.5), 'num_links': (5, 2)},
        non_spam_params={'spam_keywords': (5, 2), 'num_links': (2, 0.5)},
        random_seed=42
    )

    print("\nDataset Statistics:")
    print(df.groupby('label').agg({
        'spam_keywords': ['mean', 'var'],
        'num_links': ['mean', 'var']
    }))

    save_dataset(df, 'spam_dataset.csv')
    print()

    # Step 2: Train Logistic Regression Model
    print("=" * 70)
    print("STEP 2: Training Logistic Regression Model")
    print("-" * 70)

    # Extract features and labels
    X1 = df['spam_keywords'].values
    X2 = df['num_links'].values
    y = df['label'].values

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
    print(f"β₁ (spam_keywords coefficient): {params['beta_1']:.6f}")
    print(f"β₂ (num_links coefficient): {params['beta_2']:.6f}")

    # Add predictions to dataset
    df['sigmoid'] = model.predict_proba(X1, X2)

    # Save dataset with predictions
    output_dir = 'outputs'
    os.makedirs(output_dir, exist_ok=True)

    output_csv = f'{output_dir}/spam_dataset_with_predictions.csv'
    df.to_csv(output_csv, index=False)
    print(f"\nDataset with predictions saved to {output_csv}")
    print()

    # Step 3: Create Visualizations
    print("=" * 70)
    print("STEP 3: Creating Visualizations")
    print("-" * 70)

    create_all_visualizations(
        dataset_path=output_csv,
        model=model,
        output_dir=output_dir
    )
    print()

    # Final Summary
    print("=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print("\nGenerated Files:")
    print(f"  1. spam_dataset.csv - Original dataset")
    print(f"  2. {output_csv} - Dataset with predictions")
    print(f"  3. {output_dir}/decision_boundary_3d.png - 3D decision boundary plot")
    print(f"  4. {output_dir}/training_curve.png - Training curve plot")
    print()
    print("Model Performance Summary:")
    print(f"  - Total iterations: {model.iterations_run}")
    print(f"  - Final cost: {model.cost_history[-1]:.6f}")
    print(f"  - Initial cost: {model.cost_history[0]:.6f}")
    print(f"  - Cost reduction: {model.cost_history[0] - model.cost_history[-1]:.6f}")
    print()


if __name__ == "__main__":
    main()
