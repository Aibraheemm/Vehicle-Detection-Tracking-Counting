import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from tracker import *

# Load YOLOv5 pretrained
model = torch.hub.load('ultralytics/yolov5', 'custom', path='model/yolov5s.pt', source='github')
cap=cv2.VideoCapture('data/highway.mp4')

count=0
tracker = Tracker()

def POINTS(event, x, y, flags, param):
    if event == cv2.EVENT_MOUSEMOVE :  
        colorsBGR = [x, y]
        print(colorsBGR)

cv2.namedWindow('FRAME')
cv2.setMouseCallback('FRAME', POINTS)

# Define areas
area1 = [(445, 443), (425, 472), (526, 483), (524, 449)]
area2 = [(710, 429), (724, 442), (775, 434), (769, 419)]
area3 = [(358, 445), (317, 475), (407, 492), (433, 452)]
area4 = [(619, 411), (631, 440), (684, 435), (670, 415)]

# Store unique IDs per area
area_1, area_2, area_3, area_4 = set(), set(), set(), set()

# Store counts by class (added motorcycle)
lane_counts = {
    "area1": {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0},
    "area2": {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0},
    "area3": {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0},
    "area4": {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0},
}

# ===== Video Writer Setup =====
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 20
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
out = cv2.VideoWriter("annotated.mp4", fourcc, fps, (1020, 600))  # save resized video

while True:
    ret,frame=cap.read()
    if not ret:
        break
    count += 1
    if count % 3 != 0:
        continue
    frame=cv2.resize(frame,(1020,600))

    results=model(frame)
    detections = []
    for index, rows in results.pandas().xyxy[0].iterrows():
        x=int(rows[0]); y=int(rows[1]); x1=int(rows[2]); y1=int(rows[3])
        label = str(rows['name'])
        conf  = float(rows['confidence'])
        detections.append([x, y, x1, y1, label, conf])

    coords = [[x,y,x1,y1] for (x,y,x1,y1,_,_) in detections]
    idx_bbox = tracker.update(coords)

    for i, bbox in enumerate(idx_bbox):
        x2, y2, x3, y3, id = bbox
        label, conf = detections[i][4], detections[i][5]

        cv2.rectangle(frame, (x2, y2), (x3, y3), (0, 255, 0), 2)
        cv2.putText(frame, f"{label} {conf:.2f}", (x2, y2 - 5), 
                    cv2.FONT_HERSHEY_PLAIN, 1, (0, 255, 255), 2)
        cv2.putText(frame, f"ID {id}", (x2, y2 + 15), 
                    cv2.FONT_HERSHEY_PLAIN, 1, (255, 0, 0), 2)
        cv2.circle(frame, (x3, y3), 3, (0, 0, 255), -1)

        if label not in ["car","truck","bus","motorcycle"]:
            continue

        if cv2.pointPolygonTest(np.array(area1, np.int32), (x3, y3), False) > 0:
            if id not in area_1:
                lane_counts["area1"][label] += 1
                area_1.add(id)
        if cv2.pointPolygonTest(np.array(area2, np.int32), (x3, y3), False) > 0:
            if id not in area_2:
                lane_counts["area2"][label] += 1
                area_2.add(id)
        if cv2.pointPolygonTest(np.array(area3, np.int32), (x3, y3), False) > 0:
            if id not in area_3:
                lane_counts["area3"][label] += 1
                area_3.add(id)
        if cv2.pointPolygonTest(np.array(area4, np.int32), (x3, y3), False) > 0:
            if id not in area_4:
                lane_counts["area4"][label] += 1
                area_4.add(id)

    # Draw polygons
    cv2.polylines(frame, [np.array(area1, np.int32)], True, (0, 255, 255), 3)
    cv2.polylines(frame, [np.array(area2, np.int32)], True, (0, 255, 255), 3)
    cv2.polylines(frame, [np.array(area3, np.int32)], True, (255, 0, 255), 3)
    cv2.polylines(frame, [np.array(area4, np.int32)], True, (0, 255, 0), 3)
    
    # ===== Helper to format counts briefly =====
    def format_counts(counts):
        return f"C:{counts['car']} T:{counts['truck']} B:{counts['bus']} M:{counts['motorcycle']}"

# ===== Show counts (abbreviated) =====
    cv2.putText(frame, f"A1 {format_counts(lane_counts['area1'])}", (30, 40),
            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
    cv2.putText(frame, f"A2 {format_counts(lane_counts['area2'])}", (600, 40),
            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
    cv2.putText(frame, f"A3 {format_counts(lane_counts['area3'])}", (30, 80),
            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)
    cv2.putText(frame, f"A4 {format_counts(lane_counts['area4'])}", (600, 80),
            cv2.FONT_HERSHEY_PLAIN, 2, (255, 0, 255), 2)


    
    # Save to video file
    out.write(frame)

    # Show window
    cv2.imshow("FRAME", frame)
    if cv2.waitKey(1)&0xFF==27:
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# ===== After video: summarize totals & plot =====
totals = {"car": 0, "truck": 0, "bus": 0, "motorcycle": 0}
for lane in lane_counts.values():
    for k,v in lane.items():
        totals[k] += v

print("Final Totals:", totals)

# Plot bar chart
classes = list(totals.keys())
values = [totals[c] for c in classes]

plt.figure(figsize=(6,4))
plt.bar(classes, values, color="skyblue")
plt.title("Vehicle Counts per Class")
plt.xlabel("Vehicle Class")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("totals.png")
plt.show()
