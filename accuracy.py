from scipy.spatial.distance import euclidean
import numpy as np

def find_most_deviant(list_of_train_vec):
    largest_distance = 0
    mean = np.mean(list_of_train_vec, axis=0)
    for l in list_of_train_vec:
        dist = euclidean(mean, l)
        if dist > largest_distance:
            largest_distance = dist
    return largest_distance, mean


# This works both for frame and overall for body segments
def find_accuracy(mean_vec, biggest_deviance, given_vec):
    distance_from_mean = euclidean(given_vec, mean_vec)
    value = 1 - (distance_from_mean-biggest_deviance)/biggest_deviance
    return value

