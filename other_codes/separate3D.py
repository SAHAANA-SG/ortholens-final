import streamlit as st
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision import transforms
from PIL import Image
import trimesh
import plotly.graph_objects as go
import os

# -------------------------------
# 🧠 DenseNet Model (Body Part)
# -------------------------------
class DenseNetMURA(nn.Module):
    def __init__(self):
        super(DenseNetMURA, self).__init__()
        from torchvision.models import densenet121

        densenet = densenet121(pretrained=False)
        self.features = densenet.features
        self.fc = nn.Linear(1024, 512)

        self.fracture_head = nn.Linear(512, 1)
        self.region_head = nn.Linear(512, 7)

    def forward(self, x):
        features = self.features(x)
        features = torch.nn.functional.relu(features)
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)

        x = self.fc(features)

        fracture_output = self.fracture_head(x)
        region_output = self.region_head(x)

        return fracture_output, region_output


def load_densenet_model():
    model = DenseNetMURA()
    model.load_state_dict(torch.load("models/densenet_mura_best.pth", map_location="cpu"))
    model.eval()
    return model


def preprocess_densenet(img):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])
    return transform(img).unsqueeze(0)


def get_body_part(model, img):
    body_parts = ["Elbow","Finger","Forearm","Hand","Humerus","Shoulder","Wrist"]

    with torch.no_grad():
        _, region = model(img)
        pred = torch.argmax(region, dim=1).item()

    return body_parts[pred]


# -------------------------------
# 🤖 RetinaNet Model (Fracture)
# -------------------------------
def load_retinanet():
    model = retinanet_resnet50_fpn(num_classes=2)
    model.load_state_dict(torch.load("models/retinanet_trained.pth", map_location="cpu"))
    model.eval()
    return model


def preprocess_retinanet(img):
    img = np.array(img).astype(np.float32) / 255.0
    img = torch.from_numpy(img).permute(2,0,1).unsqueeze(0)
    return img


def detect_fractures(model, img_tensor, threshold=0.5):
    with torch.no_grad():
        preds = model(img_tensor)

    boxes = preds[0]['boxes'].numpy()
    scores = preds[0]['scores'].numpy()

    keep = scores > threshold
    return boxes[keep]


# -------------------------------
# 🦴 3D MODEL MAPPING
# -------------------------------
BODY_PART_TO_MODEL = {
    "Forearm": "models/left radius.obj",
    "Hand": "bone_models/hand/left_capitate.obj",
    "Wrist": "bone_models/wrist/left_scaphoid.obj"
}


# -------------------------------
# 🧬 3D VALIDATION
# -------------------------------
def render_3d(obj_path, boxes, img_size):

    mesh = trimesh.load(obj_path, force='mesh')
    v = mesh.vertices.copy()
    f = mesh.faces

    v = v - v.mean(axis=0)
    v = v / np.abs(v).max()

    intensity = np.zeros(len(v))

    img_w, img_h = img_size

    for box in boxes:
        x1,y1,x2,y2 = box

        cx = (x1+x2)/2/img_w
        cy = (y1+y2)/2/img_h

        fx = (cx*2)-1
        fy = 1-(cy*2)

        radius = 0.3

        dist = np.sqrt((v[:,0]-fx)**2 + (v[:,1]-fy)**2)
        mask = dist < radius

        intensity[mask] = 1 - (dist[mask]/radius)

    mesh3d = go.Mesh3d(
        x=v[:,0], y=v[:,1], z=v[:,2],
        i=f[:,0], j=f[:,1], k=f[:,2],
        intensity=intensity,
        colorscale=[
            [0.0, '#D4A574'],
            [0.8, '#FF8C42'],
            [1.0, '#FF2020']
        ],
        opacity=0.95,
        showscale=False
    )

    fig = go.Figure(data=[mesh3d])
    fig.update_layout(
        title="3D Bone Fracture Validation",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            bgcolor="#111827"
        ),
        paper_bgcolor="#111827",
        height=600
    )

    st.plotly_chart(fig, use_container_width=True)


# -------------------------------
# 🚀 STREAMLIT APP
# -------------------------------
def main():
    st.title("🦴 AI Fracture Detection + 3D Validation")

    uploaded = st.file_uploader("Upload X-ray", type=["png","jpg","jpeg"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.image(img, caption="X-ray")

        # Load models
        densenet = load_densenet_model()
        retinanet = load_retinanet()

        # DenseNet
        dn_img = preprocess_densenet(img)
        body_part = get_body_part(densenet, dn_img)

        st.info(f"Detected Body Part: {body_part}")

        # RetinaNet
        rn_img = preprocess_retinanet(img)
        boxes = detect_fractures(retinanet, rn_img)

        if len(boxes) == 0:
            st.success("No fracture detected")
            return
        else:
            st.error(f"{len(boxes)} fracture(s) detected")

        # 3D Validation
        model_path = BODY_PART_TO_MODEL.get(body_part)

        if model_path and os.path.exists(model_path):
            with col2:
                render_3d(model_path, boxes, img.size)
        else:
            st.warning("3D model not available for this body part")


if __name__ == "__main__":
    main()