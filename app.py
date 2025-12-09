from flask import Flask, request, jsonify, render_template_string, send_file
from ultralytics import YOLO
import io, os, time
from PIL import Image, ImageDraw
import numpy as np

app = Flask(__name__)

# COCO model (pre-trained) - auto downloads
model = YOLO("yolov8n.pt")

HTML = """
<!doctype html>
<html lang="en">
<head>
<title>Animal Species Detector</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css">
<style>
body{
  background: linear-gradient(135deg, #4e54c8, #8f94fb);
  min-height:100vh;
}
.card{
  backdrop-filter: blur(20px);
  background: rgba(255,255,255,0.15);
  border: 1px solid rgba(255,255,255,0.3);
}
h2{
  color:white;
  font-weight:700;
}
</style>
</head>
<body>
<div class="container py-5">

  <h2 class="text-center mb-4">Animal Species Detector</h2>

  <div class="card shadow-lg p-4 rounded-4">

    <div class="row g-3 align-items-center">
      <div class="col-md-8">
        <input type="file" id="imageUpload" class="form-control form-control-lg">
      </div>
      <div class="col-md-4 d-grid">
        <button id="detectBtn" class="btn btn-dark btn-lg">🔍 Detect Animals</button>
      </div>
    </div>

    <div class="text-center mt-3" id="loader" style="font-size:18px; display:none;">
      ⏳ Detecting, please wait...
    </div>

    <div class="row mt-4">
      <div class="col-md-8 text-center">
        <img id="boxed" class="img-fluid rounded border shadow-sm" style="display:none;">
      </div>

      <div class="col-md-4">
        <h5 class="fw-bold mb-3 text-white">Detections</h5>
        <ul id="list" class="list-group mb-3"></ul>

        <div id="counts" class="alert alert-warning small fw-bold text-center" style="display:none;"></div>
      </div>
    </div>

  </div>

</div>

<script>
detectBtn.onclick = async ()=>{
    const f = document.getElementById('imageUpload').files[0];
    if(!f) return alert("Select image first!");

    document.getElementById('loader').style.display="block";

    const fd = new FormData();
    fd.append("image", f);

    const r = await fetch("/detect", {method:"POST", body:fd});
    const j = await r.json();

    document.getElementById('loader').style.display="none";

    // list detections
    const list = document.getElementById("list");
    list.innerHTML = j.detections.map(d =>
        `<li class='list-group-item d-flex justify-content-between align-items-center'>
            <span>${d.label}</span>
            <span class='badge bg-success'>${(d.confidence*100).toFixed(0)}%</span>
         </li>`
    ).join("");

    const countsDiv = document.getElementById("counts");
    countsDiv.style.display="block";
    countsDiv.innerHTML = "Total Detected Animals: "+j.detections.length;

    const boxed = document.getElementById('boxed');
    boxed.src = j.preview + "?t=" + Date.now();
    boxed.style.display = "block";
};
</script>
</body>
</html>
"""



ANIMAL_CLASSES = {"cat","dog","cow","horse","sheep","bear","elephant","zebra","giraffe","bird"}

@app.route("/")
def home(): return render_template_string(HTML)

@app.route("/detect", methods=["POST"])
def detect():
    file=request.files["image"].read()
    img = Image.open(io.BytesIO(file)).convert("RGB")
    img_np=np.array(img)
    results=model.predict(img_np,conf=0.3,verbose=False)

    draw=ImageDraw.Draw(img)
    detections=[]
    for b in results[0].boxes:
        cls_name=results[0].names[int(b.cls[0])].lower()
        if cls_name not in ANIMAL_CLASSES: continue
        conf=float(b.conf[0])
        x1,y1,x2,y2=[int(v) for v in b.xyxy[0].tolist()]
        draw.rectangle([x1,y1,x2,y2],outline="green",width=4)
        draw.text((x1,y1-15),f"{cls_name} {conf:.2f}",fill="green")
        detections.append({"label":cls_name,"confidence":conf})

    fname=f"preview_{int(time.time()*1000)}.jpg"
    img.save(fname)
    return jsonify({"detections":detections,"preview":fname})

@app.route("/<path:p>")
def serve(p): return send_file(p)

if __name__=="__main__":
    app.run(debug=True)
