#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multinomial Logistic Regression for Compiler Pass Optimization

This script trains a multinomial logistic regression model to predict
which compiler optimization pass to apply based on IR (Intermediate Representation) features.
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from dataset_loader import DatasetLoader


def train_multinomial_logistic_regression(
    data_path: str,
    num_actions: int = 4,
    test_size: float = 0.2,
    random_state: int = 42,
    max_iter: int = 1000,
    C: float = 1.0,
    solver: str = 'lbfgs'
):
    """
    Train a multinomial logistic regression model on IR features.
    
    Args:
        data_path: Path to the CSV file with IR samples and labels
        num_actions: Number of classes (compiler optimization passes)
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        max_iter: Maximum number of iterations for optimization
        C: Inverse of regularization strength (smaller = stronger regularization)
        solver: Algorithm to use for optimization ('lbfgs', 'sag', 'saga', 'newton-cg')
    """
    print(f"Loading dataset from {data_path}...")
    loader = DatasetLoader(data_path, num_actions=num_actions)
    data = loader.get_data()
    
    if not data:
        raise ValueError("No data loaded from the dataset file!")
    
    print(f"Loaded {len(data)} samples")
    print(f"Feature dimension: {len(data[0][0])}")
    print(f"Number of classes: {num_actions}")
    
    # Extract features and labels
    X = np.array([features for features, _ in data])
    # Convert one-hot labels to class indices
    y = np.array([np.argmax(label) for _, label in data])
    
    print(f"\nClass distribution:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  Class {cls}: {count} samples ({100*count/len(y):.1f}%)")
    
    # Split into train and test sets
    # Use stratify only if we have enough samples per class for stratified splitting
    # Need at least 2 samples per class (1 for train, 1 for test minimum)
    min_samples_per_class = min(np.bincount(y))
    # Calculate minimum test samples needed (at least 1 per class)
    min_test_samples = int(np.ceil(test_size * len(y)))
    use_stratify = min_samples_per_class >= 2 and min_test_samples >= num_actions
    
    if use_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
    else:
        print(f"  Note: Using non-stratified split (small dataset - min {min_samples_per_class} samples/class)")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
    
    print(f"\nTrain set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")
    
    # Train multinomial logistic regression
    print(f"\nTraining multinomial logistic regression...")
    print(f"  Solver: {solver}")
    print(f"  C (regularization): {C}")
    print(f"  Max iterations: {max_iter}")
    
    model = LogisticRegression(
        solver=solver,
        max_iter=max_iter,
        C=C,
        random_state=random_state,
        n_jobs=-1  # Use all available cores
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate on training set
    y_train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"\nTraining accuracy: {train_accuracy:.4f}")
    
    # Evaluate on test set
    y_test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Test accuracy: {test_accuracy:.4f}")
    
    # Detailed classification report with formatted table
    print(f"\n{'='*70}")
    print("Classification Report (Test Set):")
    print(f"{'='*70}")
    
    # Get metrics for all classes
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_test_pred, 
        labels=list(range(num_actions)),
        zero_division=0
    )
    
    # Create a formatted table
    report_data = []
    for i in range(num_actions):
        class_name = f'class_{i}'
        report_data.append({
            '': class_name,
            'precision': f'{precision[i]:.2f}',
            'recall': f'{recall[i]:.2f}',
            'f1-score': f'{f1[i]:.2f}',
            'support': int(support[i])
        })
    
    # Add accuracy row
    report_data.append({
        '': 'accuracy',
        'precision': '',
        'recall': '',
        'f1-score': f'{test_accuracy:.2f}',
        'support': len(y_test)
    })
    
    # Add macro avg
    macro_precision = np.mean(precision)
    macro_recall = np.mean(recall)
    macro_f1 = np.mean(f1)
    report_data.append({
        '': 'macro avg',
        'precision': f'{macro_precision:.2f}',
        'recall': f'{macro_recall:.2f}',
        'f1-score': f'{macro_f1:.2f}',
        'support': len(y_test)
    })
    
    # Add weighted avg
    weighted_precision = np.average(precision, weights=support)
    weighted_recall = np.average(recall, weights=support)
    weighted_f1 = np.average(f1, weights=support)
    report_data.append({
        '': 'weighted avg',
        'precision': f'{weighted_precision:.2f}',
        'recall': f'{weighted_recall:.2f}',
        'f1-score': f'{weighted_f1:.2f}',
        'support': len(y_test)
    })
    
    # Create DataFrame and display
    df = pd.DataFrame(report_data)
    print(df.to_string(index=False))
    print(f"{'='*70}")
    
    # Confusion matrix
    print(f"\n{'='*60}")
    print("Confusion Matrix (Test Set):")
    print(f"{'='*60}")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    # Feature importance (coefficients)
    print(f"\n{'='*60}")
    print("Model coefficients shape:", model.coef_.shape)
    print(f"  - Number of features: {model.coef_.shape[1]}")
    print(f"  - Number of classes: {model.coef_.shape[0]}")
    
    # Show most important features for each class
    feature_names = loader.get_feature_header()
    if feature_names:
        print(f"\n{'='*60}")
        print("Top 10 most important features per class (by absolute coefficient):")
        print(f"{'='*60}")
        # Get the actual classes present in the model
        classes_in_model = model.classes_
        for class_idx in classes_in_model:
            # Find the index of this class in the model's coefficient array
            coef_idx = np.where(classes_in_model == class_idx)[0][0]
            coefs = model.coef_[coef_idx]
            top_indices = np.argsort(np.abs(coefs))[-10:][::-1]
            print(f"\nClass {class_idx}:")
            for idx in top_indices:
                print(f"  {feature_names[idx]:30s}: {coefs[idx]:8.4f}")
    
    return model, test_accuracy


def main():
    parser = argparse.ArgumentParser(
        description='Train multinomial logistic regression for compiler pass optimization'
    )
    parser.add_argument(
        '--data',
        type=str,
        default='opt-driver/tmp.csv',
        help='Path to the dataset CSV file (default: opt-driver/tmp.csv)'
    )
    parser.add_argument(
        '--num_actions',
        type=int,
        default=4,
        help='Number of classes/actions (default: 4)'
    )
    parser.add_argument(
        '--test_size',
        type=float,
        default=0.2,
        help='Proportion of data for testing (default: 0.2)'
    )
    parser.add_argument(
        '--random_state',
        type=int,
        default=42,
        help='Random seed for reproducibility (default: 42)'
    )
    parser.add_argument(
        '--max_iter',
        type=int,
        default=1000,
        help='Maximum iterations for optimization (default: 1000)'
    )
    parser.add_argument(
        '--C',
        type=float,
        default=1.0,
        help='Inverse regularization strength (default: 1.0, smaller = stronger regularization)'
    )
    parser.add_argument(
        '--solver',
        type=str,
        default='lbfgs',
        choices=['lbfgs', 'sag', 'saga', 'newton-cg'],
        help='Optimization solver (default: lbfgs)'
    )
    parser.add_argument(
        '--save',
        type=str,
        default=None,
        help='Path to save the trained model (optional)'
    )
    
    args = parser.parse_args()
    
    # Train the model
    model, test_accuracy = train_multinomial_logistic_regression(
        data_path=args.data,
        num_actions=args.num_actions,
        test_size=args.test_size,
        random_state=args.random_state,
        max_iter=args.max_iter,
        C=args.C,
        solver=args.solver
    )
    
    # Save model if requested
    if args.save:
        import pickle
        with open(args.save, 'wb') as f:
            pickle.dump(model, f)
        print(f"\nModel saved to {args.save}")
    
    print(f"\n{'='*60}")
    print(f"Training completed! Final test accuracy: {test_accuracy:.4f}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()

