import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA

CLASS_IDX = 4

def read_data(file_path):
    feature_names = [
        "Sepal Length",
        "Sepal Width",
        "Petal Length",
        "Petal Width",
        "Class"
    ]
    data = pd.read_csv(file_path, header=None)
    class_data = data.iloc[:, CLASS_IDX].astype("category")
    classes = class_data.cat.categories
    class_data = class_data.cat.codes

    feature_data = data.iloc[:, :CLASS_IDX]
    print(feature_data) 
    return feature_data, class_data, feature_names, classes

def pca(components, data, class_data, classes):
    pca = PCA(n_components=components)
    pca.fit(data)

    axes = pca.components_.T
    print(axes)

    if (components < 3):
        projected_data = pca.transform(data)
        scatter = plt.scatter(projected_data[:, 0], projected_data[:, 1] if components > 1 else np.zeros_like(projected_data[:, 0]), alpha=0.3, c=class_data, cmap='viridis')
        plt.xlabel(f'Principal Component 1')
        plt.ylabel(f'Principal Component 2' if components > 1 else None)

    else: 
        projected_data = pca.transform(data)
        fig = plt.figure()
        ax = plt.axes(111, projection='3d')
        scatter = ax.scatter(projected_data[:, 0], projected_data[:, 1], projected_data[:, 2], alpha=0.7, c=class_data, cmap='viridis')
        ax.set_xlabel(f'Principal Component 1')
        ax.set_ylabel(f'Principal Component 2')
        ax.set_zlabel(f'Principal Component 3')

    # find the total explained variance via numpy
    eigenvalues = pca.explained_variance_
    total_pca_variance = np.sum(eigenvalues)
    total_data_variance = np.sum(np.trace(np.cov(data, rowvar=False)))
    variance_explained = total_pca_variance / total_data_variance if total_data_variance != 0 else 0
    print(f"manual: {variance_explained:.4f}")

    # then, use the scikit-learn built-in attribute to find it instead
    explained_variance_ratio = pca.explained_variance_ratio_
    print(explained_variance_ratio)

    plt.title(f'PCA with {components} Component(s)')
    plt.legend(handles=scatter.legend_elements()[0], labels=classes)
    plt.show()

def main():
    data, class_data, feature_names, classes = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn3\\iris\\iris.data')

    # set any combination of 1, 2, or 3 features to visualize the marginalized data
    components = 1
    pca(components, data, class_data, classes)

    components = 2
    pca(components, data, class_data, classes)

    components = 3
    pca(components, data, class_data, classes)

if __name__ == "__main__":
    main()