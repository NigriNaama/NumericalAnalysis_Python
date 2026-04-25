
"""
This function selects the best numerical integration to the given function.

Key Parts:

interpolation (Assignment1.interpolate)
find the ideal number of points
find the function type and select the integration method
test errors and return the final integration

"""
import numpy as np
import random
import assignment1 as a1
import assignment2 as a2
from assignment1 import matrix_solver



########################################################################################################################
########################################################################################################################
def solve_polynomial(x_values, y_values, degree):
    n = degree + 1
    matrix = [[x_values[i] ** j for j in range(n)] for i in range(len(x_values))]
    results = matrix_solver(matrix, y_values)
    return results
########################################################################################################################
def evaluate_polynomial(results, x):
    return sum(results[i] * (x ** i) for i in range(len(results)))
########################################################################################################################
def simpson(x_values, y_values, n):

    if len(x_values) < 2 or len(y_values) < 2:
        return 0.0
    n = max(3, n)

    if n % 2 == 1:
        h = (x_values[-1] - x_values[0]) / (n - 1)
        integral = y_values[0] + y_values[-1]
        integral += 4 * np.sum(y_values[1:-1:2])
        integral += 2 * np.sum(y_values[2:-2:2])
        integral *= h / 3
        return integral
    else:
        h = (x_values[-2] - x_values[0]) / (n - 2)
        integral_simpson = y_values[0] + y_values[-2]
        integral_simpson += 4 * np.sum(y_values[1:-2:2])
        integral_simpson += 2 * np.sum(y_values[2:-3:2])
        integral_simpson *= h / 3


        h_trap = x_values[-1] - x_values[-2]
        integral_trapezoidal = 0.5 * h_trap * (y_values[-2] + y_values[-1])

        return integral_simpson + integral_trapezoidal
########################################################################################################################
def trapezoidal (x_values, y_values):
    if len(x_values) < 2 or len(y_values) < 2:
        raise ValueError("error x_values and y_values must contain two elements.")

    x_values = np.nan_to_num(x_values)
    y_values = np.nan_to_num(y_values)

    if not np.all(np.diff(x_values) > 0):
        raise ValueError("error x_values must be increasing.")

    h = x_values[1:] - x_values[:-1]
    integral = 0.5 * np.sum(h * (y_values[:-1] + y_values[1:]))
    return integral
########################################################################################################################
def midpoint(x_values, y_values, n):
    x_values = np.nan_to_num(x_values)
    y_values = np.nan_to_num(y_values)
    integral = 0
    for i in range(n - 1):
        h = (x_values[i + 1] - x_values[i])

        mid_y = (y_values[i] + y_values[i + 1]) / 2
        integral += h * mid_y
    return integral
########################################################################################################################
def midpoint_left(x_values, y_values, n):
    x_values = np.nan_to_num(x_values)
    y_values = np.nan_to_num(y_values)
    integral = 0
    for i in range(n - 1):
        h = (x_values[i + 1] - x_values[i])
        integral += h * y_values[i]
    return integral
########################################################################################################################
def midpoint_right(x_values, y_values, n):
    x_values = np.nan_to_num(x_values)
    y_values = np.nan_to_num(y_values)
    integral = 0
    for i in range(n - 1):
        h = (x_values[i + 1] - x_values[i])
        integral += h * y_values[i + 1]
    return integral
########################################################################################################################
def adaptive(x_values, y_values, n):

    trapezoidal_i = trapezoidal(x_values, y_values)
    midpoint_i = midpoint(x_values, y_values, n)
    midpoint_r = midpoint_right(x_values, y_values, n)
    midpoint_l = midpoint_left(x_values, y_values, n)

    return trapezoidal_i * 0.6 + midpoint_i * 0.2 + midpoint_r * 0.1 + midpoint_l * 0.1
########################################################################################################################
########################################################################################################################
def ideal_points(f, a, b, n, tolerance = 1e-4):

    x_values = np.linspace(a, b, n)
    y_values = np.array([f(x) for x in x_values])

    first_derivative = np.gradient(y_values, x_values)
    second_derivative = np.gradient(first_derivative, x_values)



    max_slope = np.max(np.abs(first_derivative))
    max_curvature = np.max(np.abs(second_derivative))

    if max_curvature > 0:
        number = int(np.sqrt((b - a) * max_slope / (tolerance * max_curvature)))
    else:
        number = max(n, 100)

    number = max(min(number, n * 10), n // 2)
    return number
########################################################################################################################
def find_function_type(f, a, b, n, tolerance=1e-3):

    x_array = np.linspace(a, b, n)
    y_array = np.array([f(x) for x in x_array])

    delta_x = np.diff(x_array)
    delta_y = np.diff(y_array)
    slopes = delta_y / delta_x
    if np.all(np.abs(np.diff(slopes)) < tolerance):
        return "linear"

    first_derivative = np.gradient(y_array, x_array)
    second_derivative = np.gradient(first_derivative, x_array)
    if np.all(np.abs(second_derivative) < tolerance):
        return "quadratic"

    poly_param = solve_polynomial(x_array[:6], y_array[:6], degree=5)
    poly_values = np.array([evaluate_polynomial(poly_param, x) for x in x_array])
    error = np.max(np.abs(y_array - poly_values))
    if error < tolerance:
        return "high_order_polynomial"


    if np.all(y_array > 0) and np.all(np.diff(y_array) > 0):
        ratio = np.diff(np.log(y_array)) / np.diff(x_array)
        if np.all(np.abs(np.diff(ratio)) < tolerance):
            return "exponential"

    differences = np.diff(y_array)
    if len(set(np.round(differences, decimals=3))) < 5:
        return "periodic"

    max_first_derivative = max(abs(d) for d in first_derivative)
    max_second_derivative = max(abs(d) for d in second_derivative)
    if max_first_derivative > 1e5 or max_second_derivative > 1e8:
        return "chaotic"

    return "complex"
########################################################################################################################
def integrate_by_function_type(f, a, b, n):

    number = ideal_points(f, a, b, n)
    function_type = find_function_type(f, a, b, number)
    x_array = np.linspace(a, b, number)
    y_array = [f(x) for x in x_array]

    integration_methods = {
        "linear": lambda x, y, num: trapezoidal(x, y),
        "quadratic": lambda x, y, num: simpson(x, y, num),
        "exponential": lambda x, y, num: adaptive(x, y, num),
        "periodic": lambda x, y, num: simpson(x, y, num),
        "complex": lambda x, y, num: adaptive(x, y, num),
    }

    best_result = None
    best_error = float("inf")

    for method_name, method in integration_methods.items():
        if method_name == function_type:
            continue

        try:
            current_result = method(x_array, y_array, number)
            current_error = abs(current_result - method(x_array, y_array, max(2, number // 2)))

            if current_error < best_error:
                best_error = current_error
                best_result = current_result
        except Exception as e:
            print(f"error at {method_name}, {e}")
            continue


    if best_result is None:
        try:
            best_result = integration_methods[function_type](x_array, y_array, number)
        except Exception as e:
            print(f"error at default method ({function_type}), {e}")
            best_result = adaptive(x_array, y_array, number)

    return best_result
########################################################################################################################
########################################################################################################################

class Assignment3:
    def __init__(self):

        pass

    def integrate(self, f: callable, a: float, b: float, n: int) -> np.float32:

        if a > b:
            a, b = b, a

        ass1 = a1.Assignment1()

        interpolated_function = ass1.interpolate(f, a, b, n)

        result = np.float32(integrate_by_function_type(interpolated_function, a, b, n))


        return result

    def areabetween(self, f1: callable, f2: callable):

        ass2 = a2.Assignment2()

        intersection_values = list(ass2.intersections(f1, f2, 1, 100, 1e-4))


        if not intersection_values:
            return np.nan

        values_to_compute = np.sort(intersection_values)

        if len(values_to_compute) < 2:
            return np.nan


        def abs_difference(x):
            return abs(f1(x) - f2(x))

        area = 0
        for i in range(len(values_to_compute) - 1):
            a, b = values_to_compute[i], values_to_compute[i + 1]
            segment_length = b - a
            num_points = max(10, int(segment_length * 10))

            try:
                integral_value = self.integrate(abs_difference, a, b, num_points)

                # If the result is an array instead of a scalar, take the first value or mean
                if isinstance(integral_value, np.ndarray):
                    if integral_value.size == 0:
                        print(f"Warning: Integral calculation for range ({a}, {b}) returned an empty array")
                        continue
                    integral_value = integral_value.item() if integral_value.size == 1 else np.mean(integral_value)

                if np.isnan(integral_value):
                    print(f"Warning: Integral calculation for range ({a}, {b}) returned NaN")
                    continue

                area += abs(integral_value)

            except Exception as e:
                print(f"Error integrating between ({a}, {b}): {e}")
                continue

            return np.float32(area) if not np.isnan(area) else np.nan


########################################################################################################################
########################################################################################################################
########################################################################################################################
