import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

CHAS_IDX = 3 # This feature only has values 1 or 0 - no need to normalize

def read_data(file_path, prediction_idx):
    data = pd.read_csv(file_path, sep=r'\s+')
    training_data = np.delete(data.iloc[0:100].values, prediction_idx, axis=1)
    testing_data = np.delete(data.iloc[100:].values, prediction_idx, axis=1)

    # Added normalization step
    for i in range(training_data.shape[1]):
        if i == CHAS_IDX:
            continue
        train_sum = np.sum(training_data[:, i], axis=0)
        training_data[:, i] = training_data[:, i] / train_sum
        testing_data[:, i] = testing_data[:, i] / train_sum

    Y_train = data.iloc[:100, prediction_idx].values
    Y_test = data.iloc[100:, prediction_idx].values
    return Y_test, Y_train, training_data, testing_data

def build_gaussian_phi(data, centers):
    a = -1.0
    K = data.shape[0]
    columns = [np.ones(K)]
    # Distance from each data point to each center
    for center in centers:
        distance = np.linalg.norm(data - center, axis=1)
        # Apply basis formula
        columns.append(np.exp(a * (distance ** 2)))
    Phi = np.stack(columns).T # K x (1 + num_features*n)
    return Phi

def main():
    prediction_idx = 13
    lambda_val = [0, 0.01, 0.1, 1, 10, 100, 1000]
    k_fold = 10
    basis_num = 90
    Y_test, Y_train, train_data, test_data = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn2\\housing.data', prediction_idx)

    # train_error = []
    # test_error = []
    train_indices = np.random.permutation(100)
    avg_validation_err = []

    center_idx = train_indices[:basis_num]
    centers = train_data[center_idx]

    for i in range(len(lambda_val)):
        rms_validation_err = []
        for j in range(k_fold):
            start = j * train_data.shape[0] // k_fold
            end = (j + 1) * train_data.shape[0] // k_fold

            training_set = train_data[start:end]
            Y_set = Y_train[start:end]

            validation_set = np.concatenate((train_data[:start], train_data[end:]), axis=0)
            Y_validation = np.concatenate((Y_train[:start], Y_train[end:]), axis=0)

            Phi_train = build_gaussian_phi(training_set, centers)
            w = np.linalg.inv(Phi_train.T @ Phi_train + lambda_val[i] * np.eye(Phi_train.shape[1])) @ Phi_train.T @ Y_set

            Phi_val = build_gaussian_phi(validation_set, centers)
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

if __name__ == "__main__":
    main()