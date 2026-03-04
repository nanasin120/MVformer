import cv2
import os

video_path = r'C:\Users\MSI\Desktop\data.mp4'
save_dir = r'./data/frames'
# os.makedirs(save_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)
count = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret : break

    frame = cv2.resize(frame, (640, 192))
    cv2.imwrite(f"{save_dir}/{count:05d}.jpg", frame)
    count += 1

cap.release()
print(f'총 {count}개의 프레임 저장 완료')