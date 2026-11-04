import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.manifold import Isomap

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

def isomap(components, data, class_data, classes):
    iso = Isomap(n_neighbors=3, n_components=components)
    transformed_data = iso.fit_transform(data)

    if (components < 3):
        scatter = plt.scatter(transformed_data[:, 0], transformed_data[:, 1] if components > 1 else np.zeros_like(transformed_data[:, 0]), alpha=0.3, c=class_data, cmap='viridis')
        plt.xlabel(f'Manifold Coordinate 1')
        plt.ylabel(f'Manifold Coordinate 2' if components > 1 else None)

    else: 
        fig = plt.figure()
        ax = plt.axes(111, projection='3d')
        scatter = ax.scatter(transformed_data[:, 0], transformed_data[:, 1], transformed_data[:, 2], alpha=0.7, c=class_data, cmap='viridis')
        ax.set_xlabel(f'Manifold Coordinate 1')
        ax.set_ylabel(f'Manifold Coordinate 2')
        ax.set_zlabel(f'Manifold Coordinate 3')

    plt.title(f'ISOMAP with {components} Coordinate(s)')
    plt.legend(handles=scatter.legend_elements()[0], labels=classes)
    plt.show()

def main():
    data, class_data, feature_names, classes = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn3\\iris\\iris.data')

    isomap(1, data, class_data, classes)
    isomap(2, data, class_data, classes)
    isomap(3, data, class_data, classes)

if __name__ == "__main__":
    main()