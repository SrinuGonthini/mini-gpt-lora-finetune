from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = ROOT / "data/loans_clean.csv"  # cleaned file from the loan-default project

TARGET = "Default"
SEED = 42


def load_split():

    df = pd.read_csv(CSV_PATH)
    # Row-wise features use only information known when the loan is issued, and each row is
    # computed from itself alone, so creating them before the split does not leak anything.
    df["LoanToIncome"] = df["LoanAmount"] / df["Income"]
    df["AnnualInterestCost"] = (
        df["LoanAmount"] * df["InterestRate"] / 100 / df["Income"]
    )

    base_rate = df[TARGET].mean()
    print(df.shape)
    print(df["Default"].value_counts(normalize=True))
    print(
        f"Default rate: {base_rate:.3f} | accuracy of always predicting 'no default': {1 - base_rate:.3f}"
    )

    X = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True).astype("float32")
    y = df[TARGET].astype("float32")

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED
    )

    # Fit the scaler on TRAIN only, then apply it to val and test. Fitting on all rows would let
    # validation/test statistics (their mean and std) influence the training features: that is data
    # leakage, and it makes the final evaluation look better than real-world performance.
    # (Leakage is not the same thing as overfitting, which is a model memorising its training data.)

    scaler = StandardScaler()
    scaler.fit(X_train)

    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    assert abs(X_train_s.mean()) < 1e-4, "train features should be centred"
    assert not abs(X_val_s.mean()) < 1e-12, (
        "value must not be exactly centred: scaler saw only train"
    )
    assert not pd.DataFrame(X_train).isna().any().any()

    return X_train_s, X_test_s, X_val_s, y_train, y_val, y_test


if __name__ == "__main__":
    d = load_split()
