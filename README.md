# 🦴 Bone Fracture Detection and Classification System

An AI-powered medical imaging system designed to **detect, localize, and classify bone fractures** from X-ray images using deep learning techniques.

This project integrates **multiple datasets and models** to improve diagnostic accuracy and provide an assistive tool for medical analysis.

---

## 🚀 Features

* 🧠 Fracture Detection using Deep Learning
* 📍 Localization of fracture regions
* 🏷️ Multi-class classification (fracture / non-fracture / type-based)
* ⚡ Streamlit-based interactive web application
* 📊 Visualization of predictions
* 🔍 Modular pipeline for scalability

---

## 🏗️ Tech Stack

* **Frontend:** Streamlit
* **Backend:** Python
* **Deep Learning Models:**

  * DenseNet (Classification)
  * RetinaNet (Detection)
* **Libraries:** TensorFlow / PyTorch, OpenCV, NumPy, Pandas, Matplotlib

---

## 📂 Project Structure

```
bone-fracture-detection/
│
├── app/                  # Streamlit application
├── models/               # Model architecture & scripts
├── utils/                # Helper functions
├── notebooks/            # Jupyter notebooks
├── data/                 # (empty or sample data only)
│
├── requirements.txt
├── README.md
├── .gitignore
```

---

## 📊 Datasets Used

Due to size constraints, datasets are not included in this repository.

Please download them from the following sources:

* 🦴 MURA Dataset
  https://stanfordmlgroup.github.io/competitions/mura/

* 🦴 FracAtlas Dataset
  https://www.kaggle.com/datasets

* 🦴 BodyParts3D Dataset
  https://lifesciencedb.jp/bp3d/

After downloading, place them inside:

```
data/
 ├── MURA/
 ├── FracAtlas/
 ├── BodyParts3D/
```

---

## 🤖 Pretrained Models

Trained model weights are not included due to size limitations.

You can:

* Train models using provided scripts
* OR download pretrained weights from (add your link here)

Place them in:

```
models/weights/
```

---

## ⚙️ Installation

```bash
git clone https://github.com/your-username/bone-fracture-detection.git
cd bone-fracture-detection
pip install -r requirements.txt
```

---

## ▶️ Run the Application

```bash
streamlit run app/app.py
```

---

## 📈 Results

* High accuracy fracture classification using DenseNet
* Effective localization using RetinaNet
* Improved performance through multi-dataset training

(Add your metrics, graphs, screenshots here)

---

## 💡 Future Enhancements

* 🧠 Explainable AI (Grad-CAM visualization)
* 📄 Automatic radiology report generation
* 📊 Fracture severity grading
* 🦴 3D bone reconstruction

---

## ⚠️ Disclaimer

This project is for **educational and research purposes only** and should not be used as a substitute for professional medical diagnosis.

---

## 👩‍💻 Author

**Sahaana S G**

---

## ⭐ Acknowledgements

* Stanford MURA Dataset
* FracAtlas Contributors
* BodyParts3D Project

---
