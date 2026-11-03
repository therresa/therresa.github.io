import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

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
    feature_data = data.iloc[:, :CLASS_IDX]
    class_data = data.iloc[:, CLASS_IDX].astype("category")
    classes = class_data.cat.categories
    class_data = class_data.cat.codes

    print(data)

    return feature_data, class_data, feature_names, classes

def marginalize(axes, data, feature_names, class_data, classes):
    if len(axes) == 1:
        scatter =plt.scatter(data.iloc[:, axes[0]], np.zeros_like(data.iloc[:, axes[0]]), alpha=0.3, c=class_data, cmap='viridis')
        plt.yticks([])
        plt.xlabel(f'{feature_names[axes[0]]}')
        plt.title(f'1-D Marginalization of {feature_names[axes[0]]}')

    elif len(axes) == 2:
        scatter = plt.scatter(data.iloc[:, axes[0]], data.iloc[:, axes[1]], alpha=0.3, c=class_data, cmap='viridis')
        plt.xlabel(f'{feature_names[axes[0]]}')
        plt.ylabel(f'{feature_names[axes[1]]}')
        plt.title(f'2-D Marginalization of {feature_names[axes[0]]} and {feature_names[axes[1]]}')

    elif len(axes) == 3:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        scatter = ax.scatter(data.iloc[:, axes[0]], data.iloc[:, axes[1]], data.iloc[:, axes[2]], alpha=0.7, c=class_data, cmap='viridis')
        ax.set_xlabel(f'{feature_names[axes[0]]}')
        ax.set_ylabel(f'{feature_names[axes[1]]}')
        ax.set_zlabel(f'{feature_names[axes[2]]}')
        ax.set_title(f'3-D Marginalization of {feature_names[axes[0]]}, {feature_names[axes[1]]}, and {feature_names[axes[2]]}')
    plt.legend(handles=scatter.legend_elements()[0], labels=classes)
    plt.show()

def main():
    data, class_data, feature_names, classes = read_data('C:\\develop\\therresa\\therresa.github.io\\SYDE572\\assignments\\assn3\\iris\\iris.data')

    # set any combination of 1, 2, or 3 features to visualize the marginalized data
    axes = [1]
    marginalize(axes, data, feature_names, class_data, classes)

    axes = [2,3]
    marginalize(axes, data, feature_names, class_data, classes)

    axes = [1,2,3]
    marginalize(axes, data, feature_names, class_data, classes)

if __name__ == "__main__":
    main()