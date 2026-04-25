"""

This function builds an optimized function by fitting a smooth f(x) in the range [a, b]

Key Parts:
Set Parameters for Fitting
Generate Function Fits (fitting_func)
Select the Best Fit
Create the Final Interpolated Function (spline_fit)

"""


import time
import numpy as np
from assignment1 import spline_evaluation

########################################################################################################################
def solve_matrix(matrix, solutions):

    matrix_transpose = matrix.T
    matrix_transpose_matrix = np.dot(matrix_transpose, matrix)
    matrix_transpose_solutions = np.dot(matrix_transpose, solutions)


    matrix_transpose_matrix_inverse = matrix_inverse(matrix_transpose_matrix)
    param = np.dot(matrix_transpose_matrix_inverse, matrix_transpose_solutions)
    return param
########################################################################################################################
def matrix_inverse(matrix):

    n = len(matrix)
    matrix_inv = np.array(matrix)
    I = np.eye(n)

    for i in range(n):

        if matrix_inv[i][i] == 0:
            return

        diagonal_element = matrix_inv[i][i]
        matrix_inv[i] /= diagonal_element
        I[i] /= diagonal_element


        for j in range(n):

            if i != j:

                factor = matrix_inv[j][i]
                matrix_inv[j] -= factor * matrix_inv[i]
                I[j] -= factor * I[i]

    return I
########################################################################################################################
def least_squares(x_array, y_array, degree):

    vander_matrix = np.vander(x_array, degree, increasing=True)

    coefficients = solve_matrix(vander_matrix, y_array)

    return coefficients
########################################################################################################################
def check_if_there_is_no_time_left(start_time, max_time, tolerance):
    time_elapsed = time.time() - start_time
    return time_elapsed >= (max_time - tolerance)
########################################################################################################################
def fitting_recursion(f, a, b, max_d, start_time, max_time, iteration = 10, number_of_segments = 20):

    if iteration == 0 or check_if_there_is_no_time_left(start_time, max_time, tolerance=0.3):
        return f


    y1, y2 = f(a), f(b)
    slope = (y2 - y1) / (b - a)
    simple_linear = lambda x: slope * (x - a) + y1

    x_array = np.linspace(a, b, number_of_segments)

    segments = []

    def segment_fitting(x_value):

        if np.isscalar(x_value):
            for start, end, param in segments:
                if start <= x_value <= end:
                    return sum(s * x_value ** o for o , s in enumerate(param))
            return simple_linear(x_value)

        answers = np.zeros_like(x_value, dtype=float)
        for i, x in enumerate(x_value):
            for start, end, param in segments:
                if start <= x <= end:
                    answers[i] = sum(s * x ** o for o, s in enumerate(param))
                    break
            else:

                answers[i] = simple_linear(x)
        return answers

    for t in range(number_of_segments - 1):

        start_x , end_x = x_array[t], x_array[t + 1]


        x_segment_array = np.linspace(start_x, end_x, 20)
        y_segment_array = np.zeros(len(x_segment_array))

        for k in range(len(x_segment_array)):
            if check_if_there_is_no_time_left(start_time, max_time, tolerance=0.3):
                return segment_fitting
            y_segment_array[k] = f(x_segment_array[k])

        parameter = least_squares(x_segment_array, y_segment_array, 3)
        segments.append((start_x, end_x, parameter))


    if check_if_there_is_no_time_left(start_time, max_time, tolerance = 0.3):
        return segment_fitting

    return fitting_recursion(segment_fitting, a, b, max_d, start_time, max_time, iteration - 1, number_of_segments - 1)
########################################################################################################################
def average_fit(f, a, b, d, start_time, max_time, iterations=5, num_fits=5):

    fitting_function = []

    for i in range (num_fits):
        if check_if_there_is_no_time_left(start_time, max_time, 0.25):
            break
        number_of_segments = np.random.randint(10, 50)
        fits = fitting_recursion(f, a, b, d, start_time, max_time, iterations,number_of_segments)
        fitting_function.append(fits)

    def average(x_value):
        if len(fitting_function) == 0:
            return 0
        return np.mean([fit(x_value) for fit in fitting_function])

    return average
########################################################################################################################
def fitting_func(f, a, b, d,number, max_time, iterations=5, num_fits=5):
    start_time = time.time()

    x_array = np.linspace(a, b, number)
    y_array = None
    count = 0

    for i in range(num_fits):
        if check_if_there_is_no_time_left(start_time, max_time, tolerance=0.30):
            break

        split_function = average_fit(f, a, b, d, start_time, max_time, iterations, max(1, int(max_time // 2)))

        if check_if_there_is_no_time_left(start_time, max_time, tolerance=0.15):
            y_array = np.array([split_function(x) for x in x_array])

        split_func = average_fit(split_function, a, b, d, start_time, max_time, iterations, max(1, int(max_time // 2)))
        y_arr = np.array([split_func(x) for x in x_array])
        if y_array is None:
            y_array = y_arr
        else:
            y_array = (y_array * count + y_arr) / (count + 1)
        count += 1

    dx = x_array[1] - x_array[0]
    first_derivative = np.gradient(y_array, dx)
    second_derivative = np.gradient(first_derivative, dx)
    segment_len_array = np.diff(x_array)

    return x_array, y_array, first_derivative, second_derivative, segment_len_array
########################################################################################################################
########################################################################################################################
class Assignment4:
    def __init__(self):

        pass

    def fit(self, f: callable, a: float, b: float, d:int, maxtime: float) -> callable:

        numbers = [10, 50, 100, 250, 500]
        my_max_time = np.round(maxtime / 10 * 7)
        time_per_fit = np.round(my_max_time / 5)

        if time_per_fit < 1:
            time_per_fit = 1
            numbers = [100]

        x_arrays = []
        y_arrays = []
        first_derivatives = []
        second_derivatives = []
        segment_len_arrays = []

        for number in numbers:
            x_array, y_array, first_derivative, second_derivative, segment_len_array = fitting_func(f, a, b, d, number, time_per_fit)
            x_arrays.append(x_array)
            y_arrays.append(y_array)
            first_derivatives.append(first_derivative)
            second_derivatives.append(second_derivative)
            segment_len_arrays.append(segment_len_array)

        best_index = np.argmin([np.std(y_arr) for y_arr in y_arrays])

        x_array = x_arrays[best_index]
        y_array = y_arrays[best_index]
        first_derivative = first_derivatives[best_index]
        second_derivative = second_derivatives[best_index]
        segment_len_array = segment_len_arrays[best_index]

        def spline_fit(x_value):
            return spline_evaluation(x_value, x_array, y_array, first_derivative, second_derivative, segment_len_array)


        return spline_fit

########################################################################################################################
########################################################################################################################
########################################################################################################################
