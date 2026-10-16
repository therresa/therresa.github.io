import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def read_data(file_path, prediction_idx):
    data = pd.read_csv(file_path, sep=r'\s+')
    training_data = np.delete(data.iloc[0:100].values, prediction_idx, axis=1)
    testing_data = np.delete(data.iloc[100:].values, prediction_idx, axis=1)
    Y_train = data.iloc[:100, prediction_idx].values
    Y_test = data.iloc[100:, prediction_idx].values
    return Y_test, Y_train, training_data, testing_data

def build_phi(data, n, prediction_idx):
    K = data.shape[0]
    M = data.shape[1]
    columns = [np.ones(K)]
    for i in range(0, M):
        for j in range(1, n+1):
            columns.append(data[:, i] ** j)
    Phi = np.stack(columns).T # K x (1 + num_features*n)
    return Phi

def main():
    polynomial_degree = 7
    prediction_idx = 13
    Y_test, Y_train, train_data, test_data = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn2\\housing.data', prediction_idx)

    train_error = []
    test_error = []

    for i in range(1,polynomial_degree + 1):
        Phi_train = build_phi(train_data, i, prediction_idx)
        w = np.linalg.pinv(Phi_train) @ Y_train
        Y_pred_train = Phi_train @ w
        train_error.append(np.sqrt(np.mean((Y_train - Y_pred_train) ** 2)))

        Phi_test = build_phi(test_data, i, prediction_idx)
        Y_pred_test = Phi_test @ w
        test_error.append(np.sqrt(np.mean((Y_test - Y_pred_test) ** 2)))

    plt.plot(range(1, polynomial_degree + 1), train_error, linestyle='--', marker='o', color='b', label='Train Error')
    plt.plot(range(1, polynomial_degree + 1), test_error, linestyle='--', marker='s', color='r', label='Test Error')

    for i in range(1, polynomial_degree + 1):
        plt.annotate(f'{train_error[i-1]:.2f}', xy=(i, train_error[i-1]), textcoords='offset points', xytext=(0,10), ha='center')
        plt.annotate(f'{test_error[i-1]:.2f}', xy=(i, test_error[i-1]), textcoords='offset points', xytext=(0,-15), ha='center')
        
    plt.xlabel('Polynomial Degree')
    plt.ylabel('Root Mean Square Error')
    plt.yscale('log')
    plt.legend()
    plt.title('Train and Test Error vs Polynomial Degree')
    plt.show()

if __name__ == "__main__":
    main()