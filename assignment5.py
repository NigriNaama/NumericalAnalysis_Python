
"""
This function tries to find the best geometric shape that fits a given sampled points

1.	Circle Fitting (circle_fitting)
2.	Optimized Point Processing (optimize_points1 and optimize_points2)
3.	Best Shape Selection (best_fit_selection)

The function runs within a time limit (maxtime) and returns MyShape or MyCircle, representing the best-fit shape.

Final Decision Process
if a circle fit is successful Return MyCircle.
otherwise Process points using optimize_points1 and optimize_points2.
if no valid shape is found Return a default square (MyShape with four points).

Final Output: A MyShape or MyCircle object representing the best-fit geometric shape.
"""

import numpy as np
import time
from scipy.optimize import least_squares
from scipy.spatial import distance_matrix, ConvexHull
from sklearn.cluster import DBSCAN, KMeans
from sklearn.neighbors import NearestNeighbors

from assignment1 import round_if_close
from functionUtils import AbstractShape

########################################################################################################################
########################################################################################################################
def shoelace_area(points_array):
    x_array, y_array = points_array[:, 0], points_array[:, 1]

    next_x, next_y = np.roll(x_array, 1), np.roll(y_array, 1)

    sum_x_y = np.dot(x_array, next_y)
    sum_y_x = np.dot(y_array, next_x)

    area = 0.5 * abs(sum_x_y - sum_y_x)
    return area
########################################################################################################################
def trapezoidal_area(points_array):

    area = 0
    for i in range(len(points_array)):
        x1, y1 = points_array[i - 1]
        x2, y2 = points_array[i]

        if x1 != x2:
            area += 0.5 * (x2 - x1) * (y1 + y2)

    return abs(area)
########################################################################################################################
def split_by_density(points_arr, num_segments=4):

    if len(points_arr) < 2:
        return points_arr

    kmeans = KMeans(n_clusters=num_segments, random_state=42, n_init=10)
    labels = kmeans.fit_predict(points_arr)

    clusters = [points_arr[labels == i] for i in range(num_segments)]

    def density(cluster):
        if len(cluster) < 3:
            return 0
        from scipy.spatial import ConvexHull
        hull = ConvexHull(cluster)
        return len(cluster) / hull.volume

    clusters_sorted = sorted(clusters, key=density, reverse=True)

    return clusters_sorted
########################################################################################################################
def remove_outliers_kmeans(points_arr, min_removed_ratio=0.2, max_removed_ratio=0.3):
    if len(points_arr) < 2:
        return points_arr
    kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = kmeans.fit_predict(points_arr)

    cluster_0_size = np.sum(labels == 0)
    cluster_1_size = np.sum(labels == 1)

    if cluster_0_size > cluster_1_size:
        filtered_points = points_arr[labels == 0]
    else:
        filtered_points = points_arr[labels == 1]

    removed_ratio = 1 - (len(filtered_points) / len(points_arr))

    if removed_ratio < min_removed_ratio:
        return points_arr

    if removed_ratio > max_removed_ratio:
        return points_arr

    return filtered_points
########################################################################################################################
def order_points(points_arr):
    n = len(points_arr)

    if n == 0:
        return points_arr
    dist_matrix = distance_matrix(points_arr, points_arr)
    np.fill_diagonal(dist_matrix, np.inf)

    ordered = [0]
    used = set(ordered)

    for _ in range(n - 1):
        last_idx = ordered[-1]
        nearest_idx = np.argmin(dist_matrix[last_idx])
        dist_matrix[:, last_idx] = np.inf
        ordered.append(nearest_idx)
        used.add(nearest_idx)

    return points_arr[np.array(ordered)]
########################################################################################################################
def filter_common_points(*filtered_sets):

    sets = [set(map(tuple, filtered)) for filtered in filtered_sets]

    common_points = set.intersection(*sets)

    return np.array(list(common_points))
########################################################################################################################
def extract_central_points(segments, num_points=5):

    central_points = []

    for segment in segments:
        if len(segment) <= num_points:
            central_points.append(segment)
            continue

        centroid = np.mean(segment, axis=0)

        distances = np.linalg.norm(segment - centroid, axis=1)

        central_indices = np.argsort(distances)[:num_points]
        central_points.append(segment[central_indices])

    return central_points
########################################################################################################################
def get_convex_hull_layers(points_arr, layers_to_remove=2):

    points_arr = np.array(points_arr)
    removed_layers = []

    for _ in range(layers_to_remove):
        if len(points_arr) < 3:
            break

        hull = ConvexHull(points_arr)
        hull_indices = hull.vertices
        layer_points = points_arr[hull_indices]
        removed_layers.append(layer_points)


        points_arr = np.array([point for i, point in enumerate(points_arr) if i not in hull_indices])


    return removed_layers[-1] if len(removed_layers) == layers_to_remove else None
########################################################################################################################
def adjust_sampling_based_on_range(shape, time_limit=5, number=300):
    start_time = time.time()
    points_array = []
    while time.time() - start_time < time_limit and len(points_array) < number:
        try:
            x, y = shape()
            points_array.append((x, y))
        except Exception:
            continue

    points_array = np.array(points_array)

    return points_array
########################################################################################################################
def optimize_points(points_array, min_sample = 5, percentile = 80, tolerance_duplicates = 1e-4, tolerance_shape = 0.1, ):

    points_array = remove_duplicates(points_array, tolerance_duplicates)
    points_array = reorder_points(points_array)
    points_array = close_shape(points_array, tolerance_shape)
    points_array = adaptive_dbscan(points_array, min_sample, percentile)

    return points_array
########################################################################################################################
def remove_duplicates(points_array, tolerance=1e-4):
    unique_points = np.unique(np.round(points_array, decimals=int(-np.log10(tolerance))), axis=0)
    return unique_points
########################################################################################################################
def adaptive_dbscan(data, min_samples=10, percentile=90):
    if len(data) == 0:
        return np.array([])

    neighbors = NearestNeighbors(n_neighbors=min_samples).fit(data)
    distances, _ = neighbors.kneighbors(data)


    eps = np.percentile(distances[:, -1], percentile)


    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(data)

    filtered_data = data[labels != -1]

    return filtered_data
########################################################################################################################
def reorder_points(points_array):
    if len(points_array) == 0:
        return points_array
    centroid = np.mean(points_array, axis=0)
    angles = np.arctan2(points_array[:, 1] - centroid[1], points_array[:, 0] - centroid[0])
    return points_array[np.argsort(angles)]
########################################################################################################################
def close_shape(points_array, tolerance=0.1):
    if len(points_array) == 0:
        return points_array
    if np.allclose(points_array[0], points_array[-1], atol=tolerance):
        return points_array
    return np.vstack([points_array, points_array[0]])
########################################################################################################################
def compute_distances_and_rotate(points_array, n_neighbors=10):

    nearest_neighbors = NearestNeighbors(n_neighbors=n_neighbors).fit(points_array)
    distances = nearest_neighbors.kneighbors(points_array)[0]
    distances = np.sort(distances, axis=0)[:, 1]

    x = np.arange(0, len(points_array))
    points_array = np.vstack((x, distances)).T

    y_range = points_array[:, 1].max() - points_array[:, 1].min()
    x_range = points_array[:, 0].max() - points_array[:, 0].min()

    angle = np.arctan2(y_range, x_range)

    rotated_array = np.array(((np.cos(angle), -np.sin(angle)), (np.sin(angle), np.cos(angle))))
    rotated_points = points_array.dot(rotated_array)

    return points_array, angle, rotated_points
########################################################################################################################
def find_dbscan_radius(points_array, rotated_points):

    index = np.where(rotated_points == rotated_points.min())[0][0]
    eps = points_array[index][1]

    return eps
########################################################################################################################
def extract_points_with_dbscan(points_array, eps, min_samples=5):

    dbscan = DBSCAN(eps=eps, min_samples=min_samples).fit(points_array)
    points_array = dbscan.components_
    return points_array
########################################################################################################################
def process_points_array(points_array, n_neighbors=13, min_samples=5):

    points_array_data, _, rotated_points = compute_distances_and_rotate(points_array, n_neighbors=n_neighbors)

    eps = find_dbscan_radius(points_array_data, rotated_points)

    filtered_points = extract_points_with_dbscan(points_array, eps, min_samples=min_samples)


    return filtered_points
########################################################################################################################
def optimize_points2(sample, time_limit, number=300):
    time_lim = max(1, int(time_limit // 2))
    points_array = adjust_sampling_based_on_range(sample, time_limit=time_lim, number= number)
    if len(points_array) == 0:
        return np.array([])

    optimized_points = optimize_points(points_array)
    processed_points = process_points_array(optimized_points, 10, 5)
    return processed_points
########################################################################################################################
def optimize_points1(shape, number=300, num_segments = 30, num_point = 10, layers_to_remove =7, time_limit=5):

    time_lim = min(1, int(time_limit // 2))
    initial_points = adjust_sampling_based_on_range(shape, time_limit=time_lim, number=number)
    if len(initial_points) == 0:
        return np.array([])
    points_ordered = order_points(initial_points)
    points_filtered_kmeans = remove_outliers_kmeans(points_ordered)

    segments = split_by_density(points_filtered_kmeans, num_segments=num_segments)
    segments = extract_central_points(segments, num_point)

    points_array = np.vstack(segments)
    points_array = get_convex_hull_layers(points_array, layers_to_remove)


    return np.array(points_array)
########################################################################################################################
def circle_fitting(sample, tolerance=0.01, time_limit=5):

    points_array = []
    time_lim = max(1, int(time_limit // 2))
    points_array = adjust_sampling_based_on_range(sample, time_limit=time_lim)

    if len(points_array) == 0:
        return None, None, None

    points_array = np.array(points_array)

    x_mean, y_mean = np.mean(points_array, axis=0)

    radii = np.sqrt((points_array[:, 0] - x_mean) ** 2 + (points_array[:, 1] - y_mean) ** 2)

    avg_radius = np.mean(radii)
    std_dev = np.std(radii)

    if std_dev > tolerance:
        return None, None, None

    def residuals(params):
        x0, y0, r = params
        return np.sqrt((points_array[:, 0] - x0) ** 2 + (points_array[:, 1] - y0) ** 2) - r

    initial_guess = [x_mean, y_mean, avg_radius]
    result = least_squares(residuals, initial_guess)

    x_center, y_center, radius = result.x
    return x_center, y_center, radius
########################################################################################################################
def best_fit_selection(original_sample, shapes, num_samples=100):
    if not shapes:
        return None

    original_points = np.array([original_sample() for _ in range(num_samples)])

    scores = []
    shape_errors = {}

    for shape in shapes:
        sampled_points = np.array([shape.sample() for _ in range(num_samples)])

        errors = []
        for x_real, y_real in original_points:
            closest_distance = np.min(np.sqrt((x_real - sampled_points[:, 0]) ** 2 + (y_real - sampled_points[:, 1]) ** 2))
            errors.append(closest_distance)

        mean_error = np.mean(errors)
        std_dev = np.std(errors)

        total_score = mean_error + std_dev
        scores.append((shape, total_score))
        shape_errors[shape] = (mean_error, std_dev)

    scores.sort(key=lambda x: x[1])

    best_shape, best_score = scores[0]

    threshold = best_score * 1.1
    combined_shapes = [shape for shape, score in scores if score <= threshold]

    if len(combined_shapes) == 1:
        return best_shape

    return merge_shapes(combined_shapes)
########################################################################################################################
def merge_shapes(shapes):

    points = []

    for shape in shapes:
        points.append(shape.points_array)
        merged_points = np.vstack(points)
        return MyShape(merged_points)

    if len(shapes) == 0:
        return MyShape()
    return shapes[0]
########################################################################################################################
class MyCircle(AbstractShape):

    def __init__(self, center_x, center_y, radius):
        self.center_x = center_x
        self.center_y = center_y
        self.radius = radius


    def sample(self):
        angle = np.random.uniform(0, 2 * np.pi)
        x = self.center_x + self.radius * np.cos(angle)
        y = self.center_y + self.radius * np.sin(angle)
        return x, y

    def contour(self, n: int):
        angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x = self.center_x + self.radius * np.cos(angles)
        y = self.center_y + self.radius * np.sin(angles)
        return np.column_stack((x, y))

    def area(self) -> np.float32:
        return np.pi * (self.radius ** 2)
########################################################################################################################
class MyShape(AbstractShape):
    # change this class with anything you need to implement the shape
    def __init__(self, points_array = np.array([[1,1], [0,1] , [1,0], [0,0]])):
        self.points_array = points_array

    def sample(self):

        index = np.random.randint(len(self.points_array))
        return self.points_array[index]

    def area(self):
        return shoelace_area(self.points_array)
########################################################################################################################
########################################################################################################################
class Assignment5:
    def __init__(self):


        pass

    def area(self, contour: callable, maxerr=0.001) -> np.float32:

        number = 500
        areas = []
        iteration = 0
        max_iteration = 50

        while iteration < max_iteration:
            points_array = contour(number)
            points_array = reorder_points(points_array)

            area_s = shoelace_area(points_array)
            area_t = trapezoidal_area(points_array)

            relative_error = abs(area_s - area_t) / max(abs(area_s), abs(area_t), 1e-6)

            if relative_error < 0.01:
                area = area_s
            elif relative_error < 0.1:
                area = (area_s + area_t) / 2
            else:
                area = area_t

            if len(areas) > 2:
                prev_mean = np.mean(areas[-3:])
                error = abs(area - prev_mean) / max(area, 1e-6)

                if error < maxerr:
                    break

            areas.append(area)
            number = int(number * 1.5)
            iteration += 1

        return np.float32(np.mean(areas[-3:]))

    def fit_shape(self, sample: callable, maxtime: float) -> AbstractShape:

        start_time = time.time()
# -----------------------------------------------------------------------------------------------------------------------
        center = []
        rad = []

        x_center, y_center, radius = circle_fitting(sample, 0.2, time_limit=int(maxtime // 10))
        if x_center is not None and y_center is not None and radius is not None:
            center.append([x_center, y_center])
            rad.append(radius)

        if len(center) > 0:
            for i in range(5):

                if time.time() - start_time > int(maxtime // 5):
                    break

                x_center, y_center, radius = circle_fitting(sample, 0.2, time_limit=int(maxtime // 10))
                if x_center is not None and y_center is not None and radius is not None:
                    center.append([x_center, y_center])
                    rad.append(radius)

        if len(center) > 0:
            avg_x = np.mean([c[0] for c in center])
            avg_y = np.mean([c[1] for c in center])
            avg_radius = np.mean(rad)
            return MyCircle(round_if_close(avg_x, 0.05), round_if_close(avg_y, 0.05), round_if_close(avg_radius, 0.05))
# -----------------------------------------------------------------------------------------------------------------------

        time_for_each_fit = max(1, int(maxtime // 15))
        shapes1 = []
        shapes2 = []
        for i in range(4):
            processed_points2 = optimize_points2(sample, time_limit=time_for_each_fit, number=2500)
            if len(processed_points2) > 0:
                shapes2.append(MyShape(processed_points2))
            processed_points1 = optimize_points1(sample, time_limit=time_for_each_fit, number=300)
            if len(processed_points1) > 0:
                shapes1.append(MyShape(processed_points1))

        if not shapes1 and not shapes2:
            return MyShape(np.array([[0, 0], [1, 0], [0, 1], [1, 1]]))
# -----------------------------------------------------------------------------------------------------------------------
        best_shape = np.random.choice(np.array(shapes1 + shapes2))

        if time.time() - start_time < int((8 * maxtime) // 10):
            best_shape = best_fit_selection(sample, shapes1 + shapes2, 100)

        if best_shape is None:
            best_shape = np.random.choice(np.array(shapes1 + shapes2))
# -----------------------------------------------------------------------------------------------------------------------
        return best_shape

########################################################################################################################
########################################################################################################################
########################################################################################################################
