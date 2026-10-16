import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def read_data(file_path, prediction_idx):
    data = pd.read_csv(file_path, sep=r'\s+')
    training_data = data.iloc[:100,2].values
    testing_data = data.iloc[100:,2].values

    # Added normalization step
    train_sum = np.sum(training_data, axis=0)
    training_data = training_data / train_sum
    testing_data = testing_data / train_sum 

    Y_train = data.iloc[:100, prediction_idx].values
    Y_test = data.iloc[100:, prediction_idx].values
    return Y_test, Y_train, training_data, testing_data

def build_phi(data, n, prediction_idx):
    K = data.shape[0]
    # M = data.shape[1]
    columns = [np.ones(K)]
    # for i in range(0, M):
    for j in range(1, n+1):
        columns.append(data ** j)
    Phi = np.stack(columns).T # K x (1 + num_features*n)
    return Phi

def main():
    polynomial_degree = 10
    prediction_idx = 13
    Y_test, Y_train, train_data, test_data = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn2\\housing.data', prediction_idx)

    train_error = []
    test_error = []

    for i in range(1,polynomial_degree + 1):
        Phi_train = build_phi(train_data, i, prediction_idx)
        w = np.linalg.pinv(Phi_train) @ Y_train

        Y_pred_train = Phi_train @ w
        # train_error.append(np.sqrt(np.mean((Y_train - Y_pred_train) ** 2)))

        Phi_test = build_phi(test_data, i, prediction_idx)
        Y_pred_test = Phi_test @ w
        # test_error.append(np.sqrt(np.mean((Y_test - Y_pred_test) ** 2)))

    plt.plot(range(0, Y_pred_train.shape[0]), Y_pred_train, linestyle='--', marker='o', color='b', label='Housing Predictions (Training)')
    plt.plot(range(0, Y_train.shape[0]), Y_train, linestyle='--', marker='o', color='g', label='Actual Housing Values (Training)')

    # for i in range(1, polynomial_degree + 1):
    #     plt.annotate(f'{train_error[i-1]:.2f}', xy=(i, train_error[i-1]), textcoords='offset points', xytext=(0,10), ha='center')
    #     plt.annotate(f'{test_error[i-1]:.2f}', xy=(i, test_error[i-1]), textcoords='offset points', xytext=(0,-15), ha='center')
        
    plt.xlabel('House Data Point')
    plt.ylabel('Median House Value (Normalized)')
    plt.legend()
    plt.title('Training Data Predictions vs Actual Values')
    plt.show()

    plt.plot(range(0, Y_pred_test.shape[0]), Y_pred_test, linestyle='--', marker='o', color='g', label='Housing Predictions (Testing)')
    plt.plot(range(1, Y_test.shape[0] + 1), Y_test, linestyle='--', marker='s', color='r', label='Actual Housing Values (Testing)')
    plt.xlabel('House Data Point')
    plt.ylabel('Median House Value (Normalized)')
    plt.legend()
    plt.title('Testing Data Predictions vs Actual Values')
    plt.show()

if __name__ == "__main__":
    main()