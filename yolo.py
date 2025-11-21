from ultralytics import YOLO
import os

os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"


model = YOLO("yolo11n-pose.pt")
results = model.track("train_data/nadal2.mp4", show=True, conf=0.6, save=True)
