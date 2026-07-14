from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


# Project folder location
BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "water_quality.csv"
MODEL_PATH = BASE_DIR / "water_quality_model.pkl"
METRICS_PATH = BASE_DIR / "model_metrics.json"
IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"

RANDOM_STATE = 42
rng = np.random.default_rng(RANDOM_STATE)


# Input columns used by the machine-learning model
FEATURES = [
    "pH",
    "Turbidity_NTU",
    "TDS_mg_L",
    "Temperature_C",
    "Dissolved_Oxygen_mg_L",
    "Conductivity_uS_cm",
    "Nitrate_mg_L",
    "Hardness_mg_L",
    "Coliform_CFU_100mL",
]


def create_safe_samples(number_of_samples: int) -> pd.DataFrame:
    """
    Generate water samples whose parameter values are mostly
    within acceptable drinking-water ranges.
    """

    data = pd.DataFrame(
        {
            "pH": np.clip(
                rng.normal(7.2, 0.40, number_of_samples),
                6.5,
                8.5,
            ),
            "Turbidity_NTU": np.clip(
                rng.normal(2.0, 0.90, number_of_samples),
                0.1,
                4.9,
            ),
            "TDS_mg_L": np.clip(
                rng.normal(260, 90, number_of_samples),
                50,
                499,
            ),
            "Temperature_C": np.clip(
                rng.normal(25, 4, number_of_samples),
                10,
                35,
            ),
            "Dissolved_Oxygen_mg_L": np.clip(
                rng.normal(7.2, 1.0, number_of_samples),
                5.0,
                12.0,
            ),
            "Conductivity_uS_cm": np.clip(
                rng.normal(520, 180, number_of_samples),
                100,
                999,
            ),
            "Nitrate_mg_L": np.clip(
                rng.normal(16, 9, number_of_samples),
                0,
                44,
            ),
            "Hardness_mg_L": np.clip(
                rng.normal(180, 55, number_of_samples),
                60,
                300,
            ),
            "Coliform_CFU_100mL": np.zeros(
                number_of_samples,
                dtype=int,
            ),
        }
    )

    data["Water_Quality"] = "Safe"
    return data


def create_contaminated_samples(number_of_samples: int) -> pd.DataFrame:
    """
    Start with normal samples and introduce one or more
    contamination-related abnormalities.
    """

    data = create_safe_samples(number_of_samples)
    data["Water_Quality"] = "Contaminated"

    for row_index in range(number_of_samples):

        # Each contaminated sample receives 1 to 4 abnormal parameters
        number_of_violations = int(rng.integers(1, 5))

        selected_violations = rng.choice(
            9,
            size=number_of_violations,
            replace=False,
        )

        for violation in selected_violations:

            # Abnormal pH
            if violation == 0:
                if rng.random() < 0.5:
                    data.at[row_index, "pH"] = rng.uniform(4.0, 6.4)
                else:
                    data.at[row_index, "pH"] = rng.uniform(8.6, 10.5)

            # High turbidity
            elif violation == 1:
                data.at[row_index, "Turbidity_NTU"] = rng.uniform(5.1, 25)

            # High total dissolved solids
            elif violation == 2:
                data.at[row_index, "TDS_mg_L"] = rng.uniform(501, 1500)

            # Abnormal temperature
            elif violation == 3:
                if rng.random() < 0.5:
                    data.at[row_index, "Temperature_C"] = rng.uniform(3, 9)
                else:
                    data.at[row_index, "Temperature_C"] = rng.uniform(36, 48)

            # Low dissolved oxygen
            elif violation == 4:
                data.at[row_index, "Dissolved_Oxygen_mg_L"] = rng.uniform(
                    0.5,
                    4.9,
                )

            # High conductivity
            elif violation == 5:
                data.at[row_index, "Conductivity_uS_cm"] = rng.uniform(
                    1001,
                    3000,
                )

            # High nitrate
            elif violation == 6:
                data.at[row_index, "Nitrate_mg_L"] = rng.uniform(45.1, 120)

            # Abnormal hardness
            elif violation == 7:
                if rng.random() < 0.5:
                    data.at[row_index, "Hardness_mg_L"] = rng.uniform(10, 59)
                else:
                    data.at[row_index, "Hardness_mg_L"] = rng.uniform(301, 700)

            # Presence of coliform bacteria
            elif violation == 8:
                data.at[row_index, "Coliform_CFU_100mL"] = int(
                    rng.integers(1, 501)
                )

    return data


def create_dataset() -> pd.DataFrame:
    """Create and save a balanced educational dataset."""

    safe_data = create_safe_samples(1500)
    contaminated_data = create_contaminated_samples(1500)

    dataset = pd.concat(
        [safe_data, contaminated_data],
        ignore_index=True,
    )

    # Add a small amount of label noise to make the dataset more realistic
    noisy_rows = rng.choice(
        dataset.index,
        size=int(len(dataset) * 0.03),
        replace=False,
    )

    dataset.loc[noisy_rows, "Water_Quality"] = dataset.loc[
        noisy_rows,
        "Water_Quality",
    ].map(
        {
            "Safe": "Contaminated",
            "Contaminated": "Safe",
        }
    )

    dataset = dataset.sample(
        frac=1,
        random_state=RANDOM_STATE,
    ).reset_index(drop=True)

    # Round numerical values
    dataset = dataset.round(
        {
            "pH": 2,
            "Turbidity_NTU": 2,
            "TDS_mg_L": 2,
            "Temperature_C": 2,
            "Dissolved_Oxygen_mg_L": 2,
            "Conductivity_uS_cm": 2,
            "Nitrate_mg_L": 2,
            "Hardness_mg_L": 2,
        }
    )

    dataset.to_csv(DATASET_PATH, index=False)

    return dataset


def train_model() -> None:
    """Create the dataset, train the model and save the results."""

    print("Creating water-quality dataset...")

    dataset = create_dataset()

    print(f"Dataset created successfully: {DATASET_PATH}")
    print(f"Total samples: {len(dataset)}")
    print()

    # Separate inputs and output
    X = dataset[FEATURES]
    y = dataset["Water_Quality"]

    # Divide the dataset into training and testing portions
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print()

    # Random Forest classification model
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    print("Training Random Forest model...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=["Safe", "Contaminated"],
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0,
    )

    print()
    print("Model training completed.")
    print(f"Model accuracy: {accuracy * 100:.2f}%")
    print()
    print("Confusion Matrix:")
    print(matrix)
    print()
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0,
        )
    )

    # Save the model and feature names
    model_information = {
        "model": model,
        "features": FEATURES,
        "classes": list(model.classes_),
    }

    joblib.dump(model_information, MODEL_PATH)

    # Save evaluation results
    metrics = {
        "accuracy": round(float(accuracy), 4),
        "training_samples": int(len(X_train)),
        "testing_samples": int(len(X_test)),
        "total_samples": int(len(dataset)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    # Save feature importance values
    feature_importance = pd.DataFrame(
        {
            "Feature": FEATURES,
            "Importance": model.feature_importances_,
        }
    ).sort_values(
        by="Importance",
        ascending=False,
    )

    feature_importance.to_csv(
        IMPORTANCE_PATH,
        index=False,
    )

    print(f"Model saved as: {MODEL_PATH.name}")
    print(f"Metrics saved as: {METRICS_PATH.name}")
    print(f"Feature importance saved as: {IMPORTANCE_PATH.name}")
    print()
    print("All files were created successfully.")


if __name__ == "__main__":
    train_model()