import mediapipe as mp
import cv2
import numpy as np
from scipy.spatial.distance import cosine
import llm_grader

direction_indexes = ["X", "Y", "Z", "Visibility"]

landmark_names = [
    "NOSE",
    "LEFT_EYE_INNER",
    "LEFT_EYE",
    "LEFT_EYE_OUTER",
    "RIGHT_EYE_INNER",
    "RIGHT_EYE",
    "RIGHT_EYE_OUTER",
    "LEFT_EAR",
    "RIGHT_EAR",
    "MOUTH_LEFT",
    "MOUTH_RIGHT",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_ELBOW",
    "RIGHT_ELBOW",
    "LEFT_WRIST",
    "RIGHT_WRIST",
    "LEFT_PINKY",
    "RIGHT_PINKY",
    "LEFT_INDEX",
    "RIGHT_INDEX",
    "LEFT_THUMB",
    "RIGHT_THUMB",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_KNEE",
    "RIGHT_KNEE",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX"
]


model = mp.solutions.pose.Pose(min_detection_confidence=0.7, min_tracking_confidence=0.7)
draw = mp.solutions.drawing_utils
fourcc = cv2.VideoWriter_fourcc(*"MP4V")
cap = cv2.VideoCapture("train_data/nadal2.mp4")
out = cv2.VideoWriter("captures/tracked2.mp4", fourcc, 20, (1920, 1080))
black_image = cv2.resize(cv2.imread("captures/images (1).jpg"), (1920, 1080))

full_list = [[[] for n in range(4)] for z in range(33)]
ret, frame = cap.read()

def get_vectors(landmark_obj):
    for idx, n in enumerate(landmark_obj):
        for idx2, direction in enumerate([n.x, n.y, n.z, n.visibility]):
            full_list[idx][idx2].append(direction)

def compare_similarity(vector_list1, vector_list2):
    # Find cosine similarity for each landmark in each direction
    full_sim = []
    for n in range(33):
        direc_sim = []
        for direc in range(4):
            sim = (2-cosine(vector_list1[n][direc], vector_list2[n][direc]))/2 # Changes range to (0, 1)
            direc_sim.append(sim)
        full_sim.append(direc_sim)
    return full_sim


while ret:
    copy_image = black_image.copy()
    poses = model.process(frame)
    get_vectors(poses.pose_landmarks.landmark)

    draw.draw_landmarks(
        copy_image,
        poses.pose_landmarks,
        mp.solutions.pose.POSE_CONNECTIONS,
        draw.DrawingSpec(color=(255, 0, 0), thickness=6, circle_radius=2)
    )
    out.write(copy_image)
    ret, frame = cap.read()

cap.release()
out.release()

# Get difference between each frame for each pose
np_full_list = np.array(full_list)
vectors = np.diff(np_full_list, axis=2)

# Get similarity
sim_list = compare_similarity(vectors, vectors)
print(sim_list)
string = ""
for idx, values in enumerate(sim_list):
    string += "__________________\n"
    string += landmark_names[idx] + "\n"
    for n in range(4):
        string += f"{direction_indexes[n]}: {values[n]}"

print(llm_grader.get_grade(string))



