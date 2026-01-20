import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
# Background (concept): GeeksforGeeks (n.d.),
# URL:https://www.geeksforgeeks.org/machine-learning/parametric-vs-non-parametric-models-in-machine-learning/

# Function to generate regression data.
def generate_regression_data(f, x_min, x_max, n, noise_std=0.5, seed=42):
    """
    Generate regression data using a given lambda function.
    -f: lambda function for generating target values.
    -x_min/x_max: lower/upper bounds of the input domain.
    -n: number of data points to generate.
    -noise_std: standard deviation of the noise added to the targets.
    -seed: random seed for reproducibility.
    -return: x_out, y_out
    """
    rng = np.random.default_rng(seed)
    # Generate input and target values.
    x_out = np.linspace(x_min, x_max, n).reshape(-1, 1)
    # Using lambda function f, generate target values y = f(x) + noise.
    y_clean = np.array(f(x_out)).ravel()
    y_out= y_clean + rng.normal(0, noise_std, size=n)
    return x_out, y_out

# Function to plot the generated data and the regression curves.
def plot_data_compare_figure(x_train_plt, y_train_plt, x_test_plt, y_test_plt,
                             x_pred_plt, y_pred_knn_plt, y_pred_lr_plt):
    """
    -x_train_plt:       training data x
    -y_train_plt:       training data y
    -x_test_plt:        test data x
    -y_test_plt:        test data y
    -x_pred_plt:        prediction x
    -y_pred_knn_plt:    knn regression prediction of y
    -y_pred_lr_plt:     linear regression prediction of y
    -return: Non
    """

    # Plot the training data and test data.
    plt.scatter(x_train_plt, y_train_plt, s=10,
                color="tab:blue", label="Training data")
    plt.scatter(x_test_plt, y_test_plt, s=10,
                color="tab:orange", label="Test data")
    # Plot the regression curves for both KNN and linear regression.
    plt.plot(x_pred_plt, y_pred_knn_plt,
             color="tab:green", label="KNN regression")
    plt.plot(x_pred_plt, y_pred_lr_plt,
             color="tab:red", label="Linear regression")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.show()

# Function to perform KNN regression and linear regression.
def knn_regression(x_train_knn, y_train_knn, x_test_knn, x_pred_knn):
    """
    -x_train_knn: knn training data x
    -y_train_knn: knn training data y
    -x_test_knn:  knn test data x
    -x_pred_knn:  knn prediction data x
    -return: knn test prediction result y, knn prediction result y
    """

    # Perform KNN regression.
    knn = KNeighborsRegressor(n_neighbors=5)
    # Fit the model on the training data and make predictions on the test data.
    knn.fit(x_train_knn, y_train_knn)
    # Predict on the test and prediction data.
    y_test_knn_t = knn.predict(x_test_knn)
    y_pred_knn_t = knn.predict(x_pred_knn)
    return y_test_knn_t, y_pred_knn_t

# Function to perform linear regression.
def linear_regression(x_train_lr, y_train_lr, x_test_lr, x_pred_lr):
    """
    -x_train_lr: Linear Regression training data x
    -y_train_lr: Linear Regression training data y
    -x_test_lr:  Linear Regression test data x
    -x_pred_lr:  Linear Regression prediction data x
    -return: Linear Regression test prediction result y, Linear Regression prediction result y
    """
    lr = LinearRegression()
    lr.fit(x_train_lr, y_train_lr)
    y_test_lr_t = lr.predict(x_test_lr)
    y_pred_lr_t = lr.predict(x_pred_lr)
    return y_test_lr_t, y_pred_lr_t

# Function to compare KNN regression and linear regression, by plotting the results.
def compare_linear_regression_knn_regression(f, x_min=-1, x_max=1, n=150, noise_std=0.2, seed=42):
    # Generate regression data.
    x, y = generate_regression_data(f, x_min, x_max, n, noise_std, seed)
    # Split the data into training and testing sets.
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=seed)
    # Perform KNN regression and linear regression.
    x_pred = np.linspace(x_min, x_max, n).reshape(-1, 1)
    y_test_knn, y_pred_knn = knn_regression(x_train, y_train, x_test, x_pred)
    y_test_lr, y_pred_lr = linear_regression(x_train, y_train, x_test, x_pred)
    plot_data_compare_figure(x_train, y_train, x_test, y_test, x_pred, y_pred_knn, y_pred_lr)


# Linear function to compare KNN and linear regression.
compare_linear_regression_knn_regression(f = lambda x_in: x_in * 3 + 10, noise_std=0.8)
# Square Wave function to compare KNN and linear regression.
compare_linear_regression_knn_regression(
    f=lambda x_in: np.cos(2*np.pi*x_in),
    x_min=-1, x_max=1, n=300, noise_std=0.08, seed=42
)







