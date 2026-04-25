"""
The function intersections finds the points where two functions f1 and f2 intersect in the range [a, b].


define gx(x) instead of finding where f1(x) = f2(x), we define gx(x) = f1(x) - f2(x).
initial splitting (initial_split function):
find critical points (find_critical_points function):
merge points and sort them:
find the intersection points using bisection:
remove duplicate or very close roots:

    Final Result:
        The function returns a sorted list of intersection points where f1(x) = f2(x).
"""
from os import close

import numpy as np
from collections.abc import Iterable

def bisection(f, x1, x2, max_iterations, max_error):
    y1 = f(x1)
    y2 = f(x2)

    for i in range(max_iterations):

        if y1 * y2 < 0:

            middle = (x2 + x1) / 2
            f_mid = f(middle)
            if abs(f_mid) < max_error:
                return middle

            if y1 * f_mid < 0:
                x2 = middle
                continue

            if f_mid * y2 < 0:
                x1 = middle
                continue

            return None
########################################################################################################################
def compute_derivative(f, x, dx=1e-5):
    return (f(x + dx) - f(x - dx)) / (2 * dx)
########################################################################################################################
def find_critical_points(f, max_error, x_value, max_iterations):

    critical_points_set = set()
    derivatives = [compute_derivative(f, x) for x in x_value]


    for i in range(len(x_value) - 1):

        x1, x2 = x_value[i], x_value[i + 1]

        x1_first_derivative = derivatives[i]
        x2_first_derivative = derivatives[i + 1]

        if x1_first_derivative * x2_first_derivative < 0:

            critical_point = bisection(lambda x: compute_derivative(f, x), x1, x2, max_iterations, max_error)

            if critical_point is not None and not any(abs(critical_point - root_already_found) < max_error for root_already_found in critical_points_set):critical_points_set.add(critical_point)

    if not critical_points_set:
        return []

    return sorted(critical_points_set)
########################################################################################################################
def initial_split(gx, a, b, number):

    x_values = np.linspace(a, b, number)
    filtered_values = [x_values[0]]

    for i in range(1, len(x_values)):
        if np.sign(gx(x_values[i])) != np.sign(gx(x_values[i - 1])):
            filtered_values.append(x_values[i])

    filtered_values.append(x_values[-1])
    return np.array(filtered_values)
########################################################################################################################
########################################################################################################################
class Assignment2:

    def __init__(self):

        pass

    def intersections(self, f1: callable, f2: callable, a: float, b: float, maxerr=0.001) -> Iterable:

        def gx(x_val):
            res = f1(x_val) - f2(x_val)
            return res

        #===============================================================================================================

        number_to_split = min(50000, int((b - a) / maxerr) * 50)
        initial_split_array = initial_split(gx, a, b, number_to_split)
        critical_points = find_critical_points(gx, maxerr, initial_split_array, 100)

        if len(critical_points) == 0:
            critical_points = np.array([])


        x_values = np.concatenate((initial_split_array, critical_points))

        #===============================================================================================================

        x_values = sorted(x_values)
        roots = []

        #===============================================================================================================

        for i in range(len(x_values) - 1):

            x1, x2 = x_values[i], x_values[i + 1]
            y1, y2 = np.float64(gx(x1)), np.float64(gx(x2))


            if abs(y1) <= maxerr:
                roots.append(x1)
            if abs(y2) <= maxerr:
                roots.append(x2)
            if y1 * y2 < 0:
                root = bisection(gx, x1, x2, 1000, maxerr)
                if root is not None:
                    roots.append(root)

        #===============================================================================================================

        unique_roots = []
        close_roots = []
        sorted_roots = sorted(roots)

        #===============================================================================================================

        for root in sorted_roots:

            if unique_roots:
                close_roots = [roo for roo in unique_roots if abs(roo - root) < maxerr]
            if close_roots:
                best_root = min(close_roots + [root], key=lambda x: abs(gx(x)))
                unique_roots = [roo for roo in unique_roots if roo not in close_roots]
                unique_roots.append(best_root)
            else:
                unique_roots.append(root)

        unique_roots = [r for r in unique_roots if abs(gx(r)) <= maxerr]

        return sorted(unique_roots)


########################################################################################################################
########################################################################################################################
########################################################################################################################
