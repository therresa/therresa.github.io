import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def read_data(file_path, prediction_idx):
    data = pd.read_csv(file_path, sep=r'\s+')
    training_data = data.iloc[:100,2].values
    testing_data = data.iloc[100:,2].values

    train_sum = np.sum(training_data, axis=0)
    training_data = training_data / train_sum

    Y_train = data.iloc[:100, prediction_idx].values
    return Y_train, training_data

def build_phi(data, n, prediction_idx):
    K = data.shape[0]
    columns = [np.ones(K)]
    for j in range(1, n+1):
        columns.append(data ** j)
    Phi = np.stack(columns).T # K x (1 + num_features*n)
    return Phi

def main():
    polynomial_degree = 8
    K_fold = 10
    lambda_val = [0, 0.01, 0.1, 1, 10, 100, 1000]
    prediction_idx = 13
    Y_train, train_data = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn2\\housing.data', prediction_idx)

    avg_validation_err = []

    for i in range(len(lambda_val)):
        rms_validation_err = []
        for j in range(K_fold):
            start = j * train_data.shape[0] // K_fold
            end = (j + 1) * train_data.shape[0] // K_fold

            training_set = train_data[start:end]
            Y_set = Y_train[start:end]

            validation_set = np.concatenate((train_data[:start], train_data[end:]), axis=0)
            Y_validation = np.concatenate((Y_train[:start], Y_train[end:]), axis=0)

            Phi_train = build_phi(training_set, polynomial_degree, prediction_idx)
            w = np.linalg.inv(Phi_train.T @ Phi_train + lambda_val[i] * np.eye(Phi_train.shape[1])) @ Phi_train.T @ Y_set

            Phi_val = build_phi(validation_set, polynomial_degree, prediction_idx)
            Y_validation_pred = Phi_val @ w
            rms_validation_err.append(np.sqrt(np.mean((Y_validation - Y_validation_pred) ** 2)))

        avg_validation_err.append(np.mean(rms_validation_err))

    plt.semilogx(lambda_val, avg_validation_err, marker='o', label=f'λ')
    for (i, error) in enumerate(avg_validation_err):
        plt.annotate(f'{error:.3f}', xy=(lambda_val[i], error), textcoords='offset points', xytext=(0,10), ha='center')
    plt.xlabel('Lambda Value')
    plt.ylabel('Mean Squared Error')
    plt.title('L2-Regularization Lambda Value vs Mean Squared Error (10-Fold Cross-Validation)')
    plt.legend()
    plt.show()
        # test_error.append(np.sqrt(np.mean((Y_test - Y_pred_test) ** 2)))

if __name__ == "__main__":
    main()