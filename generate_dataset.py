"""
Dataset Generation Module for Spam Detection
Generates synthetic dataset with spam and non-spam emails based on normal distributions.
"""

import numpy as np
import pandas as pd


def generate_spam_dataset(
    n_samples=2000,
    spam_params={'spam_keywords': (10, 9), 'num_links': (5, 4)},
    non_spam_params={'spam_keywords': (5, 4), 'num_links': (2, 1)},
    random_seed=42
):
    """
    Generate synthetic spam detection dataset.

    Parameters:
    -----------
    n_samples : int
        Total number of samples (split equally between spam and non-spam)
    spam_params : dict
        Dictionary with feature names as keys and (mean, variance) tuples as values for spam emails
    non_spam_params : dict
        Dictionary with feature names as keys and (mean, variance) tuples as values for non-spam emails
    random_seed : int
        Random seed for reproducibility

    Returns:
    --------
    pandas.DataFrame
        Dataset with columns: spam_keywords, num_links, label
    """
    np.random.seed(random_seed)

    # Calculate samples per class
    samples_per_class = n_samples // 2

    # Generate spam emails (label = 1)
    spam_keywords_spam = np.random.normal(
        spam_params['spam_keywords'][0],  # mean
        np.sqrt(spam_params['spam_keywords'][1]),  # std (sqrt of variance)
        samples_per_class
    )
    num_links_spam = np.random.normal(
        spam_params['num_links'][0],
        np.sqrt(spam_params['num_links'][1]),
        samples_per_class
    )

    # Generate non-spam emails (label = 0)
    spam_keywords_non_spam = np.random.normal(
        non_spam_params['spam_keywords'][0],
        np.sqrt(non_spam_params['spam_keywords'][1]),
        samples_per_class
    )
    num_links_non_spam = np.random.normal(
        non_spam_params['num_links'][0],
        np.sqrt(non_spam_params['num_links'][1]),
        samples_per_class
    )

    # Clip negative values to 0
    spam_keywords_spam = np.clip(spam_keywords_spam, 0, None)
    num_links_spam = np.clip(num_links_spam, 0, None)
    spam_keywords_non_spam = np.clip(spam_keywords_non_spam, 0, None)
    num_links_non_spam = np.clip(num_links_non_spam, 0, None)

    # Create labels
    labels_spam = np.ones(samples_per_class)
    labels_non_spam = np.zeros(samples_per_class)

    # Combine spam and non-spam data
    spam_keywords = np.concatenate([spam_keywords_spam, spam_keywords_non_spam])
    num_links = np.concatenate([num_links_spam, num_links_non_spam])
    labels = np.concatenate([labels_spam, labels_non_spam])

    # Create DataFrame
    df = pd.DataFrame({
        'spam_keywords': spam_keywords,
        'num_links': num_links,
        'label': labels
    })

    # Shuffle the dataset
    df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)

    return df


def save_dataset(df, filename='spam_dataset.csv'):
    """
    Save dataset to CSV file.

    Parameters:
    -----------
    df : pandas.DataFrame
        Dataset to save
    filename : str
        Output filename
    """
    df.to_csv(filename, index=False)
    print(f"Dataset saved to {filename}")
    print(f"Total samples: {len(df)}")
    print(f"Spam samples: {(df['label'] == 1).sum()}")
    print(f"Non-spam samples: {(df['label'] == 0).sum()}")


if __name__ == "__main__":
    # Generate dataset with specified parameters
    print("Generating spam detection dataset...")
    df = generate_spam_dataset(
        n_samples=2000,
        spam_params={'spam_keywords': (10, 4.5), 'num_links': (5, 2)},
        non_spam_params={'spam_keywords': (5, 2), 'num_links': (2, 0.5)},
        random_seed=42
    )

    # Display statistics
    print("\nDataset Statistics:")
    print(df.groupby('label').agg({
        'spam_keywords': ['mean', 'var'],
        'num_links': ['mean', 'var']
    }))

    # Save to CSV
    save_dataset(df, 'spam_dataset.csv')
