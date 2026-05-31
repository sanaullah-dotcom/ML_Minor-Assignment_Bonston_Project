from sklearn.kernel_ridge import KernelRidge
from model import load_data, split_data, evaluate

def main():
    # Load dataset
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    # Train Kernel Ridge model
    model = KernelRidge()
    model.fit(X_train, y_train)

    # Predict and evaluate
    preds = model.predict(X_test)
    mse = evaluate(y_test, preds)

    print("Kernel Ridge MSE:", mse)

if __name__ == "__main__":
    main()