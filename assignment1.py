
"""

This code is about adaptive interpolation. It chooses points smartly and picks the best interpolation method for a function

Key Parts:
Choosing Points
adding Important Points
interpolation Methods:
linear, quadratic, and cubic interpolation
spline interpolation
hermite interpolation
selecting the best method

Summary

This code selects points and chooses the best interpolation method to the function.

"""

import numpy as np
import random
random.seed(20)

########################################################################################################################
########################################################################################################################
def find_good_points(f, a, b, n):


    points_array = np.full((n, 6), np.nan, dtype=np.float64)
    points_array[:, 5] = 0

    if n <= 10:
        x_array = np.linspace(a, b, n)

        try:
            y_array = np.zeros(len(x_array), dtype=np.float64)
            for i in range(len(x_array)):
                y_array[i] = f(x_array[i])

        except Exception as e:
            raise RuntimeError(f"Error in evaluating function f: {e}")


        if not isinstance(y_array, np.ndarray):
            if np.isscalar(y_array):
                y_array = np.full_like(x_array, y_array)

        first_derivative = np.gradient(y_array, x_array)
        second_derivative = np.gradient(first_derivative, x_array)
        segment_len_array = np.diff(x_array)
        return x_array, y_array, first_derivative, second_derivative, segment_len_array


    initial_x = initial_points_x(a, b, n)

    #add point to main array
    initial_y = np.zeros(len(initial_x), dtype=np.float64)
    for i in range(len(initial_x)):
        initial_y[i] = f(initial_x[i])


    points_array[:len(initial_x), 0] = initial_x
    initial_y = np.nan_to_num(initial_y, nan=0.0, posinf=1e10, neginf=-1e10)

    points_array[:len(initial_x), 1] = initial_y


    points_array = update_derivatives_and_scores(points_array)

    remaining_points_number = n - len(initial_x)
    current_size = len(initial_x)


    points_array = add_important_points(points_array, f, current_size, a, b, n, remaining_points_number,  atol_value = 1e-4)

    points_array = no_nan(f, a, b, n, points_array)

    stored_points = sort_points_by_index(points_array, 0)
    x_array = stored_points[:, 0]
    y_array = stored_points[:, 1]
    first_derivative_array = np.gradient(y_array, x_array)
    second_derivative_array = np.gradient(first_derivative_array, x_array)
    segment_len_array = np.diff(x_array)

    first_derivative_array = np.nan_to_num(first_derivative_array, nan=0.0, posinf=0.0,neginf=0.0)
    second_derivative_array = np.nan_to_num(second_derivative_array, nan=0.0, posinf=0.0,neginf=0.0)

    return x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array
########################################################################################################################
def add_important_points(points_array, f, current_size, a, b, n, remaining_points_number,  atol_value = 1e-4, boolean = True):

    count = remaining_points_number
    for i in range(remaining_points_number):

        if count == 0:
            break

        points_to_add = min(remaining_points_number, n - current_size)

        if points_to_add <= 0:
            break

        active_points = filter_active_points(points_array)

        if boolean:
            unprocessed_points = active_points[active_points[:, 5] == 0]
        else:
            unprocessed_points = active_points
        scores = unprocessed_points[:, 4]
        sorted_index = np.argsort(scores)[::-1]
        important_points = unprocessed_points[sorted_index[:remaining_points_number]]

        max_point_counter = 0

        for point in important_points:

            if current_size >= points_array.shape[0]:
                break

            if max_point_counter == remaining_points_number:
                break

            x = point[0]

            if boolean:
                if point[5] == 1:
                    continue


            jump = compute_jump(point, points_array, a, b)

            new_points = [np.float64(x - jump), np.float64(x + jump)]


            points_array = update_derivatives_and_scores(points_array)


            for new_point_x in new_points:

                if new_point_x < a or new_point_x > b: #outside the limits
                    continue


                if np.any(np.isclose(points_array[:, 0], new_point_x, atol=atol_value)): #uniqueness text
                    continue

                if count == 0:
                    break

                new_point_y = f(new_point_x)
                count -= 1
                new_point_first_derivative = np.gradient([point[1], new_point_y], [point[0], new_point_x])[1]
                new_point_second_derivative = np.gradient([point[2], new_point_first_derivative], [point[0], new_point_x])[1]
                new_point_score = (np.abs(new_point_first_derivative) + 10 * np.abs(new_point_second_derivative))
                new_point = [new_point_x, new_point_y, new_point_first_derivative, new_point_second_derivative, new_point_score, 0]
                points_array = add_new_point(points_array, current_size, new_point)
                current_size += 1
                max_point_counter += 1


            point_index = np.where(points_array[:, 0] == point[0])[0][0]
            points_array[point_index, 5] = 1

        points_array = update_derivatives_and_scores(points_array)
    return points_array
########################################################################################################################
def initial_points_x (a, b, n):
    # initial points number
    initial_points_number = round(n * 0.2)
    # random
    x_initial_random = a + (b - a) * np.random.random(initial_points_number // 2)  # change
    # line_space
    initial_x_line_space = np.linspace(a, b, initial_points_number, dtype=np.float64)

    # chebyshev
    x_initial_chebyshev = np.array(a + (b - a) * 0.5 * (1 - np.cos(np.pi * (2 * np.arange(1, initial_points_number + 1) - 1) / (2 * initial_points_number))), dtype=np.float64)
    # create a unique array
    all_points_unique = np.concatenate((initial_x_line_space, x_initial_chebyshev, x_initial_random), dtype=np.float64)
    return np.unique(all_points_unique)
########################################################################################################################
def no_nan(f, a, b, n, points_array, atol_factor = 10):


    active_points = filter_active_points(points_array)

    current_size = len(active_points)
    points_to_add = n - current_size

    if points_to_add <= 0:
        return points_array

    atol_value = min(atol_factor * (b - a) / n, 1e-6)



    updated_points_array = add_important_points(points_array, f, current_size, a, b, n, points_to_add, atol_value=atol_value, boolean=False)
    return updated_points_array
########################################################################################################################
def sort_points_by_index(points, index):
    return points[np.argsort(points[:, index])]
########################################################################################################################
def add_new_point(points_array, current_size, new_point):

    if current_size >= points_array.shape[0]:
        return points_array
    points_array[current_size] = new_point
    return points_array
########################################################################################################################
def filter_active_points(points_array):
    return points_array[~np.isnan(points_array[:, 0])]
########################################################################################################################
def update_derivatives_and_scores(points_array, weight1 = 1, weight2 = 10):

    active_points = filter_active_points(points_array)

    if len(active_points) < 2:
        return points_array

    x_values = active_points[:, 0]
    y_values = active_points[:, 1]

    x_values = np.nan_to_num(x_values, nan=0.0, posinf=1e10, neginf=-1e10)
    y_values = np.nan_to_num(y_values, nan=0.0, posinf=1e10, neginf=-1e10)

    first_derivative = np.gradient(y_values.astype(np.float64), x_values.astype(np.float64))
    second_derivative = np.gradient(first_derivative.astype(np.float64), x_values.astype(np.float64))

    first_derivative = np.nan_to_num(first_derivative, nan=0.0, posinf=1e10, neginf=-1e10)
    second_derivative = np.nan_to_num(second_derivative, nan=0.0, posinf=1e10, neginf=-1e10)


    points_array[:len(active_points), 2] = first_derivative
    points_array[:len(active_points), 3] = second_derivative

    # score = weight1 * np.abs(first_derivative) + weight2 * np.abs(second_derivative)
    score = weight1 * np.abs(first_derivative) + weight2 * np.abs(second_derivative) #change
    points_array[:len(active_points), 4] = score


    return points_array
########################################################################################################################
def compute_jump(point, points_array, a, b):

    x = point[0]
    active_points = filter_active_points(points_array)
    x_values = active_points[:, 0]

    left_gap = x - max(x_values[x_values < x], default = a)
    right_gap = min(x_values[x_values > x], default = b) - x


    jump = min(left_gap, right_gap) / (1 + np.abs(point[3]) * 10) #change

    return np.float64(max(jump, 1e-4))
########################################################################################################################
def matrix_solver(matrix, answers):
    matrix = np.array(matrix, dtype=float)
    answers = np.array(answers, dtype=float)
    n = len(matrix)


    for i in range(n):

        max_row = i + np.argmax(abs(matrix[i:, i]))
        if i != max_row:
            matrix[[i, max_row]] = matrix[[max_row, i]]
            answers[[i, max_row]] = answers[[max_row, i]]


        pivot = matrix[i, i]
        if abs(pivot) < 1e-12:
            return np.zeros(n)

        # Normalize pivot row
        matrix[i, i:] /= pivot
        answers[i] /= pivot

        # Eliminate rows below
        for k in range(i + 1, n):
            factor = matrix[k, i]
            matrix[k, i:] -= factor * matrix[i, i:]
            answers[k] -= factor * answers[i]

    # Back substitution
    solutions = np.zeros(n)
    for i in range(n - 1, -1, -1):
        solutions[i] = answers[i] - np.dot(matrix[i, i + 1:], solutions[i + 1:])

    return solutions
########################################################################################################################
def round_if_close(number, tolerance = 1e-3):
    rounded_value = round(number)
    if abs(number - rounded_value) <= tolerance:
        return rounded_value
    return number
########################################################################################################################
def linear_interpolation_random(x_value, x_array, y_array):
    indices = np.random.choice(len(x_array), 2, replace=False)
    x_random = x_array[indices]
    y_random = y_array[indices]

    sorted_indices = np.argsort(x_random)
    x0, x1 = x_random[sorted_indices]
    y0, y1 = y_random[sorted_indices]

    slope = (y1 - y0) / (x1 - x0)
    return y0 + slope * (x_value - x0)
########################################################################################################################
def quadratic_interpolation_random(x_value, x_array, y_array):

    indices = random.sample(range(len(x_array)), 3)
    x_random = [x_array[i] for i in indices]
    y_random = [y_array[i] for i in indices]

    matrix = np.array([[x_random[i] ** 2, x_random[i], 1] for i in range(3)])
    answers = y_random
    a, b, c = matrix_solver(matrix, answers)
    a, b, c = round_if_close(a), round_if_close(b), round_if_close(c)

    return a * x_value ** 2 + b * x_value + c
########################################################################################################################
def cubic_interpolation_random(x_value, x_array, y_array):

    indices = random.sample(range(len(x_array)), 4)
    x_random = [x_array[i] for i in indices]
    y_random = [y_array[i] for i in indices]


    matrix = np.array([[x_random[i] ** 3, x_random[i] ** 2, x_random[i], 1] for i in range(4)])
    answers = y_random
    a, b, c, d = matrix_solver(matrix, answers)
    a, b, c, d = round_if_close(a), round_if_close(b), round_if_close(c), round_if_close(d)

    return a * x_value ** 3 + b * x_value ** 2 + c * x_value + d
########################################################################################################################
def spline_evaluation(x_val_to_evaluate, x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array):
    number_of_segments = len(x_array) - 1


    for index in range(number_of_segments):

        if x_array[index] <= x_val_to_evaluate <= x_array[index + 1]:
            distance = np.float64(np.float64(x_val_to_evaluate) - np.float64(x_array[index]))

            result = (y_array[index] + first_derivative_array[index] * distance + second_derivative_array[index] * distance ** 2 + segment_len_array[index] * distance ** 3)

            return result
    return 0
########################################################################################################################
def hermite_interpolation(x_value, x_array, y_array, first_derivative_array):
    try:
        n = len(x_array)

        for i in range(n - 1):
            if x_array[i] <= x_value <= x_array[i + 1]:
                h = x_array[i + 1] - x_array[i]
                t = (x_value - x_array[i]) / h

                h_00 = (1 + 2 * t) * (1 - t) ** 2
                h_10 = t * (1 - t) ** 2
                h_01 = t ** 2 * (3 - 2 * t)
                h_11 = t ** 2 * (t - 1)

                result = (h_00 * y_array[i] + h_10 * h * first_derivative_array[i] + h_01 * y_array[i + 1] + h_11 * h * first_derivative_array[i + 1])
                return result
        return 0
    except Exception:
        return 0
    #----------------------------------------------------------------------------------------------
########################################################################################################################
def is_polynomial_extended(x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array, tolerance=0.1):


    n = len(x_array)
    if n < 2:
        return "unknown"

    methods = {
        "linear": (2, linear_interpolation_random),
        "quadratic": (3, quadratic_interpolation_random),
        "cubic": (4, cubic_interpolation_random),
        "spline": (len(x_array), lambda x, x_arr, y_arr: spline_evaluation(x, x_arr, y_arr, first_derivative_array, second_derivative_array, segment_len_array)),
        "hermite": (len(x_array), lambda x, x_arr, y_arr: hermite_interpolation(x, x_arr, y_arr, first_derivative_array))
    }

    index = list(range(n))
    random.shuffle(index)

    test_size = int(0.2 * n)
    mid_start = int(n * 0.2)
    mid_end = int(n * 0.8)

    test_index = np.linspace(mid_start, mid_end, test_size, dtype=int)
    train_index = [i for i in range(n) if i not in test_index]

    x_train, y_train = x_array[train_index], y_array[train_index]
    x_test, y_test = x_array[test_index], y_array[test_index]

    min_error = float('inf')
    best_method = "unknown"
    residuals = []

    for method_name, (num_points, interp_func) in methods.items():
        if n < num_points:
            continue

        total_error = 0
        for i in range(test_size):
            try:
                x_true, y_true = x_test[i], y_test[i]

                interpolated_value = interp_func(x_true, x_train, y_train)
                total_error += abs(interpolated_value - y_true)
            except Exception:
                total_error += np.inf

            if total_error == 0:
                return method_name

        mean_error = total_error / (n // 2)

        if len(residuals) == 0:
            residual_std = float('inf')
        else:
            residual_std = np.std(residuals)

        if residual_std < 1e-2 and mean_error < 1e-2:
            return method_name

        if mean_error < min_error:
            min_error = mean_error
            best_method = method_name

    if best_method == "unknown":
        return "spline"

    if len(residuals) == 0:
        residual_std = float('inf')
    else:
        residual_std = np.std(residuals)

    if residual_std > tolerance * 10:
        return "hermite"

    max_second_derivative_change = max(abs(np.diff(second_derivative_array)))
    if max_second_derivative_change > tolerance * 10:
        return "hermite"

    return best_method
########################################################################################################################
def choose_method_of_interpolation(x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array):

    polynomial = is_polynomial_extended(x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array)


    if polynomial == "linear":
        return "linear"
    elif polynomial == "quadratic":
        return "quadratic"
    elif polynomial == "cubic":
        return "cubic"
    elif polynomial == "spline":
        return "spline"
    elif polynomial == "hermite":
        return "hermite"
    else:
        return "spline"
########################################################################################################################
########################################################################################################################
########################################################################################################################

class Assignment1:
    def __init__(self):

        pass

    def interpolate(self, f: callable, a: float, b: float, n: int) -> callable:

        x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array = find_good_points(f, a, b, n)



        def linear(x_value):
            if np.isscalar(x_value):
                return linear_interpolation_random(x_value, x_array, y_array)
            else:
                np.array([linear_interpolation_random(x, x_array, y_array) for x in x_value])

        def quadratic(x_value):
            if np.isscalar(x_value):
                return quadratic_interpolation_random(x_value, x_array, y_array)
            else:
                return np.array([quadratic_interpolation_random(x, x_array, y_array) for x in x_value])

        def cubic(x_value):
            if np.isscalar(x_value):
                return cubic_interpolation_random(x_value, x_array, y_array)
            else:
                return np.array([cubic_interpolation_random(x, x_array, y_array) for x in x_value])


        def spline(x_value):
            if np.isscalar(x_value):
                return spline_evaluation(x_value, x_array, y_array, first_derivative_array,second_derivative_array, segment_len_array)
            else:
                return np.array([spline_evaluation(x, x_array, y_array, first_derivative_array,second_derivative_array, segment_len_array) for x in x_value])

        def hermite(x_value):
            if np.isscalar(x_value):
                return hermite_interpolation(x_value, x_array, y_array, first_derivative_array)
            else:
                return np.array([hermite_interpolation(x, x_array, y_array, first_derivative_array) for x in x_value])


        interpolation_methods = {"linear" : linear, "quadratic": quadratic, "cubic": cubic, "spline": spline, "hermite": hermite}

        interpolation = choose_method_of_interpolation(x_array, y_array, first_derivative_array, second_derivative_array, segment_len_array)
        interpolation = interpolation_methods[interpolation]

        return interpolation


########################################################################################################################
########################################################################################################################
########################################################################################################################
