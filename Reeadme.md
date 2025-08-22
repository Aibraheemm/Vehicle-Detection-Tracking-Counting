🚦 Vehicle Detection, Tracking & Counting (COEN552 Project)
🎯 Objective

This project implements vehicle detection, tracking, and counting using a pretrained YOLOv5 model with the Ultralytics YOLO API and a DeepSORT tracker.

Detects cars, motorcycles, buses, and trucks in traffic video.

Prevents double-counting using tracking IDs + line-cross logic.

Displays per-lane counts directly on the video.

Generates a bar chart of total counts per vehicle class.

Handles challenges like occlusion, blur, and lighting variations.

📂 Project Structure
COEN552_Project_Package/
├─ code/
│   ├─ count_vehicles.py      # main script
│   ├─ requirements.txt       # dependencies
├─ model/
│   └─ yolov5s.pt             # pretrained YOLOv5 weights
├─ data/
│   └─ traffic.mp4            # input traffic video
├─ annotated.mp4          # video with bounding boxes + counters
├─ totals.png             # bar chart of total counts
├─ report.pptx                # 7-slide project report
└─ README.md                  # instructions

⚙️ Installation
1) Create virtual environment and activate the venv
python -m venv venv

-activate venv
source venv/bin/activate   # macOS/Linux
# or
venv\Scripts\activate      # Windows

2) Install dependencies



Requirements include: 
copy and install the below requirements by creating a file called requirements.txt
torch>=1.9,<2.3
torchvision>=0.10,<0.20
opencv-python<4.10
ultralytics>=8.0
numpy<2
matplotlib>=3.5
seaborn>=0.11
pandas>=1.3
deep-sort-realtime>=1.3.2

install it by running this:
pip install -r code/requirements.txt


▶️ Run the Project

From the project root:

python code/main.py


Outputs generated automatically in the outputs/ folder:

annotated.mp4 → video with bounding boxes, vehicle classes, IDs, and lane counts.

totals.png → bar chart summarizing total vehicle counts.


📝 Notes

Per-lane counters are abbreviated (A1, A2, A3, A4) to prevent overlapping on video.

Total vehicle count is displayed below the lane counts.

Supports cars as C, trucks as T, buses as B, and motorcycles as M.

🙋 Author

COEN552 Group Project (2024/2025 Academic Session)