# 🐾 Animal Detection using YOLOv8

This project is a simple web app for **detecting animals in images** using the **YOLOv8** object detection model.  
You can upload an image, the model runs inference, and the app returns the same image with **bounding boxes and labels** drawn around detected animals.

---

## 🚀 Features

- 🔍 Detects animals using a pre-trained **YOLOv8** model (`yolov8n.pt` or similar)
- 🖼️ Upload an image and get results in the browser
- 📦 Filters only **animal classes** from YOLO’s COCO dataset
- 🧠 Shows **class labels** and **confidence scores**
- ⚙️ Simple, clean Python + Flask backend

---

## 🛠 Tech Stack

- **Python 3**
- **Flask**
- **Ultralytics YOLOv8**
- **Pillow**
- **NumPy**

---

## 📁 Project Structure

```bash
.
├── app.py
├── animal/
├── preview_images/
├── requirements.txt
└── README.md
```

---

## ▶️ Run the App

```bash
python app.py
```

Then visit:

```
http://127.0.0.1:5000/
```

---

## 🤖 Model Info

Uses YOLOv8 nano (`yolov8n.pt`) for efficient inference.  
⚠️ If the `.pt` file is > 100MB, don't upload it to GitHub.

---

## 👤 Author

**Hardik Dhawan**  
GitHub: https://github.com/Hardikdhawan2904
