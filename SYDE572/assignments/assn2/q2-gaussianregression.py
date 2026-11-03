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
            print(training_data[:, i])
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
    basis_funcs = list(range(5, 100, 10))
    Y_test, Y_train, train_data, test_data = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn2\\housing.data', prediction_idx)

    train_error = []
    test_error = []
    train_indices = np.random.permutation(100)

    for i in basis_funcs:
        center_idx = train_indices[:i]
        centers = train_data[center_idx]

        Phi_train = build_gaussian_phi(train_data, centers)
        w = np.linalg.pinv(Phi_train) @ Y_train

        Y_pred_train = Phi_train @ w
        train_error.append(np.sqrt(np.mean((Y_train - Y_pred_train) ** 2)))

        Phi_test = build_gaussian_phi(test_data, centers)
        Y_pred_test = Phi_test @ w
        test_error.append(np.sqrt(np.mean((Y_test - Y_pred_test) ** 2)))

    plt.plot(basis_funcs, train_error, linestyle='--', marker='o', color='b', label='Train Error')
    plt.plot(basis_funcs, test_error, linestyle='--', marker='s', color='r', label='Test Error')

    for i in range(len(basis_funcs)):
        plt.annotate(f'{train_error[i]:.2f}', xy=(basis_funcs[i], train_error[i]), textcoords='offset points', xytext=(0,10), ha='center')
        plt.annotate(f'{test_error[i]:.2f}', xy=(basis_funcs[i], test_error[i]), textcoords='offset points', xytext=(0,-15), ha='center')
            
    plt.xlabel('Number of Basis Functions (Centers)')
    plt.ylabel('Root Mean Square Error')
    plt.yscale('log')
    plt.legend()
    plt.title('Train and Test Error vs Number of Basis Functions')
    plt.show()

if __name__ == "__main__":
    main()