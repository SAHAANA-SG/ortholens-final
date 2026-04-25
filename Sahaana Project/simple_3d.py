import streamlit as st
import numpy as np
import plotly.graph_objects as go
from PIL import Image


# -----------------------------
# Bone Geometry Functions
# -----------------------------

def create_long_bone():
    theta = np.linspace(0, 2*np.pi, 60)
    z = np.linspace(-4, 4, 80)

    theta_grid, z_grid = np.meshgrid(theta, z)

    radius = 0.6 + 0.1*np.sin(z_grid*2)

    x = radius * np.cos(theta_grid)
    y = radius * np.sin(theta_grid)

    shaft = go.Surface(
        x=x,
        y=y,
        z=z_grid,
        colorscale=[[0,"#f2f2f2"],[1,"#e6e6e6"]],
        showscale=False
    )

    return shaft


def create_spherical_joint(offset):
    phi = np.linspace(0, np.pi, 40)
    theta = np.linspace(0, 2*np.pi, 40)

    phi_grid, theta_grid = np.meshgrid(phi, theta)

    r = 1.2

    x = r*np.sin(phi_grid)*np.cos(theta_grid)
    y = r*np.sin(phi_grid)*np.sin(theta_grid)
    z = r*np.cos(phi_grid) + offset

    head = go.Surface(
        x=x,
        y=y,
        z=z,
        colorscale=[[0,"#f2f2f2"],[1,"#e6e6e6"]],
        showscale=False
    )

    return head


def create_fracture_marker():

    theta = np.linspace(0, 2*np.pi, 80)

    fracture = go.Scatter3d(
        x=0.7*np.cos(theta),
        y=0.7*np.sin(theta),
        z=np.zeros_like(theta),
        mode="lines",
        line=dict(color="red", width=8)
    )

    return fracture


# -----------------------------
# Bone Selection Logic
# -----------------------------

def generate_bone_visualization(body_part):

    shaft = create_long_bone()
    head = create_spherical_joint(4)
    fracture = create_fracture_marker()

    fig = go.Figure()

    if body_part in ["Humerus", "Forearm"]:
        fig.add_trace(shaft)
        fig.add_trace(head)

    elif body_part == "Finger":
        fig.add_trace(shaft)

    elif body_part == "Hand":
        fig.add_trace(shaft)

    elif body_part == "Wrist":
        fig.add_trace(head)

    elif body_part == "Elbow":
        fig.add_trace(shaft)
        fig.add_trace(head)

    elif body_part == "Shoulder":
        fig.add_trace(head)

    else:
        fig.add_trace(shaft)

    fig.add_trace(fracture)

    fig.update_layout(
        scene=dict(
            xaxis_visible=False,
            yaxis_visible=False,
            zaxis_visible=False
        ),
        margin=dict(l=0, r=0, b=0, t=0)
    )

    return fig


# -----------------------------
# Streamlit App
# -----------------------------

st.set_page_config(page_title="3D Bone Viewer", page_icon="🦴")

st.title("🦴 X-Ray to 3D Bone Visualization")

st.write("Upload an X-ray image and view a rotatable 3D bone model.")


uploaded_file = st.file_uploader(
    "Upload X-ray Image",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded X-ray", use_container_width=True)

    st.subheader("Detected Body Part")

    body_part = st.selectbox(
        "Select Anatomical Region",
        ["Humerus", "Forearm", "Finger", "Hand", "Wrist", "Elbow", "Shoulder"]
    )

    st.subheader("🦴 Anatomical 3D Bone Visualization")

    if st.button("Generate 3D Bone Model"):

        fig = generate_bone_visualization(body_part)

        st.plotly_chart(fig, use_container_width=True)                                                                  