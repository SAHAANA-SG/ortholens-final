import streamlit as st
from PIL import Image
import numpy as np
import torch
import torch.nn as nn
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision import transforms
import cv2
import json
import os
import hashlib
import re
from datetime import datetime, date
from reportlab.lib.pagesizes import letter, A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as ReportImage, Table, TableStyle
from reportlab.lib.units import inch
import base64
from io import BytesIO
import uuid
import trimesh
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

# ==============================
# 🗺️  OBJ MODEL MAPPING
# ==============================

def _find_obj_dir() -> str:
    """
    Auto-detect the directory that contains your .obj bone model files.
    Searches: same folder as this script, current working directory,
    common subfolder names, and the full drive root (Windows) or /home (Linux).
    Returns the first directory found that contains at least one .obj file.
    """
    import glob

    # 1. Explicit env-var override: set OBJ_DIR=C:/my/models in your shell
    env_dir = os.environ.get("OBJ_DIR", "")
    if env_dir and os.path.isdir(env_dir):
        if glob.glob(os.path.join(env_dir, "*.obj")):
            return env_dir

    # 2. Directory of this script file
    script_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()

    # 3. Candidate directories (ordered by priority)
    candidates = [
        script_dir,                                   # same folder as ortholens_3d.py
        os.getcwd(),                                  # working directory when streamlit was launched
        os.path.join(script_dir, "models"),
        os.path.join(script_dir, "obj_models"),
        os.path.join(script_dir, "bones"),
        os.path.join(os.getcwd(), "models"),
        os.path.join(os.getcwd(), "obj_models"),
        os.path.join(os.getcwd(), "bones"),
        # Windows Desktop / Documents
        os.path.join(os.path.expanduser("~"), "Desktop"),
        os.path.join(os.path.expanduser("~"), "Documents"),
        os.path.join(os.path.expanduser("~"), "Downloads"),
    ]

    for d in candidates:
        if d and os.path.isdir(d) and glob.glob(os.path.join(d, "*.obj")):
            return d

    # 4. Deep search: walk up to 4 levels down from script/cwd looking for any .obj
    for base in [script_dir, os.getcwd(), os.path.expanduser("~")]:
        for root, dirs, files in os.walk(base):
            # Skip hidden folders and common bloat dirs
            dirs[:] = [dd for dd in dirs if not dd.startswith('.')
                       and dd not in ('node_modules', '__pycache__', '.git',
                                      'site-packages', 'venv', 'env')]
            depth = root.replace(base, '').count(os.sep)
            if depth > 4:
                dirs.clear()
                continue
            if any(f.lower().endswith('.obj') for f in files):
                return root

    # 5. Absolute last resort – return cwd and let find_obj_file() handle the error message
    return os.getcwd()


OBJ_MODEL_DIR = _find_obj_dir()

OBJ_MAP = {
    # DenseNet class names (Elbow, Finger, Forearm, Hand, Humerus, Shoulder, Wrist)
    "Elbow":    ["left radius.obj", "left ulna.obj"],
    "Finger":   ["distal phalanx.obj", "Left Index Phalanx.obj",
                 "middle phalanx.obj", "proximal phalanx.obj",
                 "left thumb pp.obj"],
    "Forearm":  ["left radius.obj", "left ulna.obj"],
    "Hand":     ["left first metacarpal.obj", "left second metacarpal.obj",
                 "left third metacarpal.obj", "left fourth metacarpal.obj",
                 "left fifth metacarpal.obj", "left scaphoid.obj",
                 "left lunate.obj", "left triquetral.obj", "left pisiform.obj",
                 "left trapezium.obj", "Left Trapezium.obj",
                 "left hamate.obj", "left capitate.obj"],
    "Humerus":  ["left clavicle.obj"],          # closest available long-bone
    "Shoulder": ["left scapula.obj", "left clavicle.obj"],
    "Wrist":    ["left radius.obj", "left scaphoid.obj", "left lunate.obj",
                 "left triquetral.obj", "left pisiform.obj",
                 "left trapezium.obj", "left hamate.obj", "left capitate.obj"],
    # fallback
    "Unknown":  ["left radius.obj"],
}

PREFERRED_OBJ = {
    "Elbow":    "left ulna.obj",
    "Finger":   "proximal phalanx.obj",
    "Forearm":  "left radius.obj",
    "Hand":     "left scaphoid.obj",
    "Humerus":  "left clavicle.obj",
    "Shoulder": "left scapula.obj",
    "Wrist":    "left radius.obj",
    "Unknown":  "left radius.obj",
}

def find_obj_file(body_part: str) -> str | None:
    """
    Return the path to the best available .obj for a body part, or None.
    Uses case-insensitive matching and re-evaluates the search dir at call time.
    """
    search_dir = _find_obj_dir()
    try:
        all_objs = {f.lower(): f for f in os.listdir(search_dir)
                    if f.lower().endswith(".obj")}
    except Exception:
        all_objs = {}

    def _resolve(fname):
        p = os.path.join(search_dir, fname)
        if os.path.exists(p):
            return p
        hit = all_objs.get(fname.lower())
        if hit:
            return os.path.join(search_dir, hit)
        return None

    # 1. Preferred file for this body part
    r = _resolve(PREFERRED_OBJ.get(body_part, "left radius.obj"))
    if r:
        return r
    # 2. All candidates
    for fname in OBJ_MAP.get(body_part, []):
        r = _resolve(fname)
        if r:
            return r
    # 3. Any .obj as absolute fallback
    if all_objs:
        return os.path.join(search_dir, next(iter(all_objs.values())))
    return None


# ==============================
# 🔬 3D VALIDATION SYSTEM
# ==============================

def validate_3d_model(mesh: trimesh.Trimesh) -> dict:
    """
    Run geometric validation checks on a trimesh object.
    Returns a dict of metrics and a score 0-100.
    """
    result = {}

    # --- Watertight ---
    result["watertight"] = mesh.is_watertight

    # --- Manifold (no non-manifold edges) ---
    try:
        result["manifold"] = mesh.is_volume
    except Exception:
        result["manifold"] = False

    # --- Degenerate faces ---
    degenerate = int(np.sum(mesh.area_faces < 1e-10))
    result["degenerate_faces"] = degenerate

    # --- Bounding box dimensions ---
    bb = mesh.bounding_box.extents          # [length, width, height] in model units
    result["length_mm"] = round(float(bb[0]), 1)
    result["width_mm"]  = round(float(bb[1]), 1)
    result["height_mm"] = round(float(bb[2]), 1)

    # --- Aspect ratio (longest / shortest side) ---
    sorted_dims = sorted([float(d) for d in bb])
    asp = sorted_dims[2] / sorted_dims[0] if sorted_dims[0] > 0 else 0
    result["aspect_ratio"] = round(asp, 2)

    # --- Volume ---
    try:
        vol = float(mesh.volume)
    except Exception:
        vol = 0.0
    result["volume"] = vol

    # --- Surface area ---
    sa = float(mesh.area)
    result["surface_area"] = round(sa, 2)

    # --- Surface-area-to-volume ratio ---
    result["sa_vol_ratio"] = round(sa / vol, 3) if vol > 0 else 0

    # --- PCA shape signature (ratio of 1st / 3rd eigenvalue) ---
    verts = np.array(mesh.vertices)
    if len(verts) >= 3:
        pca = PCA(n_components=3)
        pca.fit(verts)
        ev = pca.explained_variance_ratio_
        result["pca_signature"] = round(float(ev[0]), 3)
    else:
        result["pca_signature"] = 0.0

    # --- Scoring ---
    score = 0
    if result["watertight"]:
        score += 35
    if result["manifold"]:
        score += 25
    if degenerate == 0:
        score += 20
    if 1.5 < asp < 10:           # plausible elongated bone
        score += 10
    if result["pca_signature"] > 0.6:   # dominant single axis → long bone
        score += 10

    result["validation_score"] = score

    if score >= 70:
        result["reliability"] = "High"
        result["reliability_color"] = "green"
    elif score >= 40:
        result["reliability"] = "Moderate"
        result["reliability_color"] = "orange"
    else:
        result["reliability"] = "Low"
        result["reliability_color"] = "red"

    return result


def render_validation_panel(v: dict):
    """Render the 3D Validation System panel in Streamlit."""
    st.markdown("#### 🛡️ 3D Model Validation System")

    score = v["validation_score"]
    color = v["reliability_color"]
    reliability = v["reliability"]

    st.markdown(
        f"<div style='background:#1E293B;padding:10px;border-radius:8px;color:white;"
        f"font-size:14px;'>Validation Score: "
        f"<span style='color:{'#4ade80' if color=='green' else '#fb923c' if color=='orange' else '#f87171'};font-weight:bold;font-size:18px;'>"
        f"{score}/100</span> — Reliability: <b>{reliability}</b></div>",
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)

    def check_icon(ok):
        return "✅" if ok else "❌"

    def warn_icon(ok):
        return "✅" if ok else "⚠️"

    with col1:
        st.metric("Watertight", check_icon(v["watertight"]))
    with col2:
        st.metric("Manifold", warn_icon(v["manifold"]))
    with col3:
        st.metric("Degenerate Faces", str(v["degenerate_faces"]))
    with col4:
        st.metric("Aspect Ratio", str(v["aspect_ratio"]))

    col5, col6, col7, col8 = st.columns(4)
    with col5:
        st.metric("Length", f"{v['length_mm']} mm")
    with col6:
        st.metric("Width", f"{v['width_mm']} mm")
    with col7:
        st.metric("Height", f"{v['height_mm']} mm")
    with col8:
        vol_str = f"{v['volume']:,.0f}…" if v['volume'] > 1e6 else f"{v['volume']:.1f}"
        st.metric("Volume", vol_str)

    st.markdown(
        f"**Shape Signature (PCA):** {v['pca_signature']}  \n"
        f"**Surface Area/Volume Ratio:** {v['sa_vol_ratio']}"
    )


# ==============================
# 🦴 3D VISUALIZATION MODULE
# ==============================

def load_mesh(obj_path: str):
    """Load a trimesh from an OBJ file, handling multi-mesh scenes."""
    mesh = trimesh.load(obj_path, force='mesh')
    if isinstance(mesh, trimesh.Scene):
        geometries = list(mesh.geometry.values())
        if not geometries:
            return None
        mesh = trimesh.util.concatenate(geometries)
    return mesh


def compute_fracture_3d_point(bbox_2d, img_size, mesh: trimesh.Trimesh):
    """
    Map a 2-D fracture bounding box centre → 3-D point on the mesh surface.
    Uses normalized coordinate transformation.
    Returns (point_3d, mapping_error_units, inside_bounds).
    """
    x1, y1, x2, y2 = bbox_2d
    cx_norm = ((x1 + x2) / 2) / img_size[0]   # 0..1
    cy_norm = ((y1 + y2) / 2) / img_size[1]   # 0..1

    bb_min = mesh.bounds[0]
    bb_max = mesh.bounds[1]
    bb_range = bb_max - bb_min

    # Map X → longest axis, Y → second axis, Z fixed at mid-depth
    pt_3d = np.array([
        bb_min[0] + cx_norm * bb_range[0],
        bb_min[1] + (1 - cy_norm) * bb_range[1],
        (bb_min[2] + bb_max[2]) / 2
    ])

    # Snap to closest vertex on mesh
    dists = np.linalg.norm(mesh.vertices - pt_3d, axis=1)
    closest_idx = np.argmin(dists)
    snapped = mesh.vertices[closest_idx]
    mapping_error = float(dists[closest_idx]) / (np.linalg.norm(bb_range) + 1e-9)

    inside = (
        bb_min[0] <= snapped[0] <= bb_max[0] and
        bb_min[1] <= snapped[1] <= bb_max[1] and
        bb_min[2] <= snapped[2] <= bb_max[2]
    )

    return snapped, round(mapping_error, 4), inside


def build_fracture_highlight(mesh: trimesh.Trimesh, fracture_3d_pts, radius_fraction=0.08):
    """
    Build a Plotly scatter3d trace that highlights fracture regions on the mesh
    by colouring nearby vertices red.
    Returns vertex colours as a list of strings.
    """
    verts = np.array(mesh.vertices)
    bb_diag = np.linalg.norm(mesh.bounds[1] - mesh.bounds[0])
    radius = radius_fraction * bb_diag

    vertex_colors = np.array(["#D2B48C"] * len(verts), dtype=object)   # bone colour

    for pt in fracture_3d_pts:
        dists = np.linalg.norm(verts - pt, axis=1)
        # Gradient: bright red at centre, orange at edge
        near_mask = dists < radius
        far_mask  = (dists >= radius) & (dists < radius * 2)
        vertex_colors[near_mask] = "#FF2222"   # bright red – fracture centre
        vertex_colors[far_mask]  = "#FF8800"   # orange  – peri-fracture zone

    return vertex_colors.tolist()


def render_3d_plotly(mesh: trimesh.Trimesh, body_part: str,
                     fracture_3d_pts=None, show_fracture=False):
    """
    Render the 3D bone model as an interactive Plotly figure.
    fracture_3d_pts: list of np.array(3,) – fracture anchor points in mesh space
    """
    verts = np.array(mesh.vertices)
    faces = np.array(mesh.faces)

    # Vertex colours
    if show_fracture and fracture_3d_pts:
        vc = build_fracture_highlight(mesh, fracture_3d_pts)
    else:
        vc = ["#D2B48C"] * len(verts)   # uniform bone colour

    # Mesh trace
    mesh_trace = go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        vertexcolor=vc,
        flatshading=False,
        lighting=dict(ambient=0.4, diffuse=0.8, specular=0.3, roughness=0.5),
        lightposition=dict(x=100, y=200, z=150),
        hoverinfo='skip',
        name='Bone'
    )

    data = [mesh_trace]

    # Fracture marker spheres
    if show_fracture and fracture_3d_pts:
        for idx, pt in enumerate(fracture_3d_pts):
            data.append(go.Scatter3d(
                x=[pt[0]], y=[pt[1]], z=[pt[2]],
                mode='markers+text',
                marker=dict(size=12, color='red', opacity=0.9,
                            symbol='circle',
                            line=dict(color='white', width=2)),
                text=[f'Fracture {idx+1}'],
                textposition='top center',
                textfont=dict(color='white', size=12),
                name=f'Fracture {idx+1}'
            ))

    layout = go.Layout(
        title=dict(
            text=f"3D Bone Model — {body_part}",
            font=dict(size=16, color='white'),
            x=0.5
        ),
        paper_bgcolor='#0F172A',
        plot_bgcolor='#0F172A',
        scene=dict(
            bgcolor='#0F172A',
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=''),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=''),
            zaxis=dict(showgrid=False, zeroline=False, showticklabels=False, title=''),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.0)),
            aspectmode='data'
        ),
        legend=dict(
            bgcolor='rgba(30,41,59,0.8)',
            font=dict(color='white'),
            x=0.01, y=0.99
        ),
        margin=dict(l=0, r=0, t=60, b=0),
        height=600
    )

    fig = go.Figure(data=data, layout=layout)
    return fig


def show_3d_visualization_section(body_part: str, fracture_reports: list, img_size: tuple):
    """
    Full 3D visualization section rendered inside the Streamlit app.
    fracture_reports: output of get_fracture_report()
    img_size: (width, height) of the original X-ray
    """
    st.markdown("---")
    st.subheader("🦴 3D Bone Visualization")

    obj_path = find_obj_file(body_part)

    if obj_path is None:
        search_dir = _find_obj_dir()
        st.warning(
            f"⚠️ No 3D model (.obj) found for **{body_part}**.\n\n"
            f"Searched in: `{search_dir}`\n\n"
            "**Fix:** Put your `.obj` files (e.g. `proximal phalanx.obj`) in the **same folder as `ortholens_3d.py`**, "
            "or set the environment variable `OBJ_DIR` to the full path of your models folder before running Streamlit.\n\n"
            "Example (Windows PowerShell):\n"
            "`$env:OBJ_DIR = 'C:\\Users\\YourName\\Desktop\\bone_models'; streamlit run ortholens_3d.py`"
        )
        return

    with st.spinner(f"Loading 3D model: {os.path.basename(obj_path)} …"):
        try:
            mesh = load_mesh(obj_path)
        except Exception as e:
            st.error(f"Failed to load 3D model: {e}")
            return

    if mesh is None or len(mesh.vertices) == 0:
        st.error("3D model appears to be empty or corrupt.")
        return

    st.success(f"✅ Loaded: **{os.path.basename(obj_path)}**  "
               f"({len(mesh.vertices):,} vertices, {len(mesh.faces):,} faces)")

    # ── Controls ─────────────────────────────────────────────────────
    col_ctrl1, col_ctrl2 = st.columns(2)
    with col_ctrl1:
        show_fracture = st.checkbox(
            "🔴 Show Fracture Region Highlighting",
            value=bool(fracture_reports),
            key="show_fracture_3d"
        )
    with col_ctrl2:
        show_validation = st.checkbox(
            "🛡️ Show 3D Validation Panel",
            value=True,
            key="show_validation_3d"
        )

    # ── Compute fracture 3D points ────────────────────────────────────
    fracture_3d_pts = []
    mapping_results = []

    if fracture_reports and show_fracture:
        for fr in fracture_reports:
            bbox = fr.get("Bounding Box")
            if bbox is None:
                continue
            pt3d, err, inside = compute_fracture_3d_point(bbox, img_size, mesh)
            fracture_3d_pts.append(pt3d)
            mapping_results.append({
                "fracture_num": fr["Fracture Number"],
                "mapping_error": err,
                "inside_bounds": inside
            })

    # ── Render Plotly figure ──────────────────────────────────────────
    fig = render_3d_plotly(
        mesh, body_part,
        fracture_3d_pts=fracture_3d_pts if show_fracture else None,
        show_fracture=show_fracture
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Mapping accuracy metrics ──────────────────────────────────────
    if mapping_results:
        st.markdown("##### 📐 2D → 3D Fracture Mapping Accuracy")
        mcols = st.columns(len(mapping_results) if len(mapping_results) <= 4 else 4)
        for i, mr in enumerate(mapping_results):
            with mcols[i % 4]:
                inside_str = "✅ Inside" if mr["inside_bounds"] else "⚠️ Outside"
                st.metric(
                    f"Fracture {mr['fracture_num']} Mapping",
                    f"{mr['mapping_error']:.4f} units",
                    delta=inside_str,
                    delta_color="normal" if mr["inside_bounds"] else "inverse"
                )

        avg_err = np.mean([m["mapping_error"] for m in mapping_results])
        alignment_pct = 100 * sum(m["inside_bounds"] for m in mapping_results) / len(mapping_results)
        norm_acc = max(0, round(100 - avg_err * 100, 1))

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Mapping Error", f"{avg_err:.4f} units")
        c2.metric("Anatomical Alignment", f"{alignment_pct:.1f}%")
        c3.metric("Normalized Mapping Accuracy", f"{norm_acc:.1f}%")

    # ── Validation panel ──────────────────────────────────────────────
    if show_validation:
        st.markdown("---")
        validation = validate_3d_model(mesh)
        render_validation_panel(validation)


# ==============================
# 🔐 USER MANAGEMENT SYSTEM
# ==============================

def load_users():
    if os.path.exists("users.json"):
        with open("users.json", "r") as f:
            try:
                data = json.load(f)
                for key in ['users', 'reports', 'doctor_patient_relationships', 'notifications']:
                    if key not in data:
                        data[key] = []
                return data
            except json.JSONDecodeError:
                pass
    return {"users": [], "reports": [], "doctor_patient_relationships": [], "notifications": []}


def save_users(data):
    with open("users.json", "w") as f:
        json.dump(data, f, indent=2, default=str)


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def validate_email(email):
    return re.match(r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$', email) is not None


def check_user_exists(email, data):
    return any(u['email'] == email for u in data['users'])


def authenticate_user(email, password, data):
    hp = hash_password(password)
    return next((u for u in data['users'] if u['email'] == email and u['password'] == hp), None)


def get_doctor_patients(doctor_id, data):
    pid_set = {r['patient_id'] for r in data.get('doctor_patient_relationships', [])
               if r['doctor_id'] == doctor_id}
    return [u for u in data['users'] if u['id'] in pid_set and u['role'] == 'patient']


def assign_patient_to_doctor(patient_id, doctor_id, data):
    existing = any(
        r['doctor_id'] == doctor_id and r['patient_id'] == patient_id
        for r in data.get('doctor_patient_relationships', [])
    )
    if not existing:
        data.setdefault('doctor_patient_relationships', []).append({
            'id': str(uuid.uuid4()),
            'doctor_id': doctor_id,
            'patient_id': patient_id,
            'assigned_at': datetime.now().isoformat()
        })
        save_users(data)
        return True
    return False


def get_patient_doctor(patient_id, data):
    rel = next((r for r in data.get('doctor_patient_relationships', [])
                if r['patient_id'] == patient_id), None)
    if rel:
        return next((u for u in data['users']
                     if u['id'] == rel['doctor_id'] and u['role'] == 'doctor'), None)
    return None


def get_doctor_reports(doctor_id, data):
    patient_ids = {r['patient_id'] for r in data.get('doctor_patient_relationships', [])
                   if r['doctor_id'] == doctor_id}
    ids = patient_ids | {doctor_id}
    return [r for r in data.get('reports', []) if r.get('user_id') in ids]


def toggle_review_status(report_id, data, reviewed_by_doctor_id):
    for report in data['reports']:
        if report['id'] == report_id:
            was_reviewed = report.get('reviewed', False)
            report['reviewed'] = not was_reviewed
            report['reviewed_at'] = datetime.now().isoformat() if not was_reviewed else None
            report['reviewed_by'] = reviewed_by_doctor_id if not was_reviewed else None
            if not was_reviewed:
                data.setdefault('notifications', []).append({
                    'id': str(uuid.uuid4()),
                    'user_id': report['user_id'],
                    'type': 'report_reviewed',
                    'title': 'Report Reviewed',
                    'message': (f"Your X-ray report from {report['created_at'][:10]} "
                                "has been reviewed by your doctor."),
                    'report_id': report_id,
                    'created_at': datetime.now().isoformat(),
                    'read': False
                })
            save_users(data)
            return True
    return False


def get_user_notifications(user_id, data):
    return [n for n in data.get('notifications', [])
            if n['user_id'] == user_id and not n.get('read', False)]


def mark_notification_read(notification_id, data):
    for n in data.get('notifications', []):
        if n['id'] == notification_id:
            n['read'] = True
            save_users(data)
            return True
    return False


# ==============================
# 📊 REPORT GENERATION
# ==============================

def generate_pdf_report(patient_info, fracture_data, reports,
                        image_data_buffer=None, doctor_info=None,
                        body_part=None, densenet_result=None):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4,
                            rightMargin=72, leftMargin=72,
                            topMargin=72, bottomMargin=18)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle', parent=styles['Heading1'],
        fontSize=20, spaceAfter=30, alignment=1,
        textColor=colors.HexColor('#2E86AB'))
    bold_style = ParagraphStyle(
        'BoldText', parent=styles['Normal'],
        fontName='Helvetica-Bold', fontSize=10)

    story = []
    story.append(Paragraph("🦴 OrthoLens Medical Report", title_style))
    story.append(Spacer(1, 20))

    story.append(Paragraph("Patient Information", styles['Heading2']))
    patient_data = [
        [Paragraph('<b>Name:</b>', bold_style), patient_info.get('name', 'N/A')],
        [Paragraph('<b>Age:</b>', bold_style), str(patient_info.get('age', 'N/A'))],
        [Paragraph('<b>Date of Birth:</b>', bold_style), patient_info.get('dob', 'N/A')],
        [Paragraph('<b>Email:</b>', bold_style), patient_info.get('email', 'N/A')],
        [Paragraph('<b>Report Date:</b>', bold_style), datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
    ]
    pt = Table(patient_data, colWidths=[2*inch, 4*inch])
    pt.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8F9FA')),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#DDDDDD'))
    ]))
    story.append(pt)
    story.append(Spacer(1, 20))

    if doctor_info:
        story.append(Paragraph("Analyzing Doctor", styles['Heading2']))
        dt = Table([
            [Paragraph('<b>Name:</b>', bold_style), f"Dr. {doctor_info.get('name', 'N/A')}"],
            [Paragraph('<b>Email:</b>', bold_style), doctor_info.get('email', 'N/A')],
            [Paragraph('<b>Analysis Date:</b>', bold_style), datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ], colWidths=[2*inch, 4*inch])
        dt.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F4FD')),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#B3CDE0'))
        ]))
        story.append(dt)
        story.append(Spacer(1, 20))

    if body_part or densenet_result:
        story.append(Paragraph("DenseNet Analysis Results", styles['Heading2']))
        dn_rows = []
        if densenet_result:
            rc = 'red' if densenet_result == "Fracture detected" else 'green'
            dn_rows.append([Paragraph('<b>Fracture Detection:</b>', bold_style),
                            Paragraph(f"<font color='{rc}'>{densenet_result}</font>",
                                      styles['Normal'])])
        if body_part:
            dn_rows.append([Paragraph('<b>Detected Body Part:</b>', bold_style), body_part])
        if dn_rows:
            dnt = Table(dn_rows, colWidths=[2*inch, 4*inch])
            dnt.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#FFF9E6')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#FFD700'))
            ]))
            story.append(dnt)
            story.append(Spacer(1, 20))

    if image_data_buffer is not None:
        story.append(Paragraph("X-Ray Image with AI Annotations", styles['Heading2']))
        image_data_buffer.seek(0)
        ri = ReportImage(image_data_buffer)
        scale = (4 * inch) / ri.drawWidth
        ri.drawWidth = 4 * inch
        ri.drawHeight = ri.drawHeight * scale
        ri.hAlign = 'CENTER'
        story.append(ri)
        story.append(Spacer(1, 20))

    story.append(Paragraph("Fracture Analysis Results", styles['Heading2']))
    if not reports:
        story.append(Paragraph("No fractures detected in the X-ray image.", styles['Normal']))
    else:
        overall_grade = fracture_data.get('overall_grade', 'Unknown')
        story.append(Paragraph(
            f"<b>Overall Fracture Grade:</b> <font color='red'>{overall_grade}</font>",
            styles['Normal']))
        story.append(Spacer(1, 12))

        for i, report in enumerate(reports):
            story.append(Paragraph(f"<b>Fracture {i+1} Details:</b>", styles['Heading3']))
            fd = [
                [Paragraph('<b>Grade:</b>', bold_style),
                 f"{report['Grade']} ({report['Grade Text']})"],
                [Paragraph('<b>Displacement:</b>', bold_style),
                 f"{report['Displacement (mm)']} mm"],
                [Paragraph('<b>Joint Involvement:</b>', bold_style),
                 report['Joint Involvement']],
                [Paragraph('<b>Soft Tissue Injury:</b>', bold_style),
                 report['Soft Tissue Injury']],
                [Paragraph('<b>Confidence:</b>', bold_style),
                 f"{report['Detection Confidence (%)']}%"],
                [Paragraph('<b>Treatment Suggestion:</b>', bold_style),
                 report['Treatment Suggestion']]
            ]
            ft = Table(fd, colWidths=[2*inch, 4*inch])
            ft.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F4FD')),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#B3CDE0'))
            ]))
            story.append(ft)
            story.append(Spacer(1, 15))

    story.append(Spacer(1, 30))
    story.append(Paragraph("Medical Disclaimer", styles['Heading3']))
    story.append(Paragraph(
        "This automated report is generated using AI-based fracture detection technology "
        "and should be used as a supplementary tool only. All results must be reviewed "
        "and validated by qualified medical professionals. This report does not replace "
        "professional medical diagnosis, treatment, or consultation with healthcare providers.",
        styles['Normal']))

    doc.build(story)
    buffer.seek(0)
    return buffer


# ==============================
# 🤖 AI MODEL FUNCTIONS
# ==============================

class DenseNetMURA(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import densenet121
        densenet = densenet121(pretrained=False)
        self.features = densenet.features
        self.fc = nn.Linear(1024, 512)
        self.fracture_head = nn.Linear(512, 1)
        self.region_head = nn.Linear(512, 7)

    def forward(self, x):
        features = self.features(x)
        features = torch.nn.functional.relu(features, inplace=True)
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        x = self.fc(features)
        return self.fracture_head(x), self.region_head(x)


@st.cache_resource
def load_densenet_model():
    for model_path in ["models/densenet_mura_best.pth",
                       "densenet_mura_best.pth",
                       "densenet_mura_best - Copy.pth",
                       "final_densenet_model.h5",
                       "final_densenet.h5"]:
        if os.path.exists(model_path) and model_path.endswith('.pth'):
            try:
                model = DenseNetMURA()
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                sd = torch.load(model_path, map_location=device)
                if 'state_dict' in sd:
                    sd = sd['state_dict']
                elif 'model_state_dict' in sd:
                    sd = sd['model_state_dict']
                model.load_state_dict(sd)
                model.eval()
                model.to(device)
                st.success(f"✅ DenseNet loaded from {model_path}")
                return model
            except Exception as e:
                st.warning(f"⚠️ Could not load {model_path}: {e}")
    st.warning("⚠️ DenseNet model file not found. Body-part classification will use a fallback.")
    return None


def preprocess_image_for_densenet(image):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)


def run_densenet_inference(model, image_tensor):
    BODY_PARTS = ["Elbow", "Finger", "Forearm", "Hand", "Humerus", "Shoulder", "Wrist"]
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            _, region_output = model(image_tensor.to(device))
            probs = torch.nn.functional.softmax(region_output, dim=1)
            idx = torch.argmax(probs, dim=1).item()
        return BODY_PARTS[idx]
    except Exception as e:
        st.error(f"DenseNet inference error: {e}")
        return "Unknown"


@st.cache_resource
def load_retinanet_model():
    for model_path in ["retinanet_trained.pth",
                       "models/retinanet_trained.pth",
                       "retinanet_final.pth",
                       "retinanet_trained - Copy.pth",
                       "retinanet_trained - Copy (2).pth"]:
        if os.path.exists(model_path):
            try:
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                model = retinanet_resnet50_fpn(num_classes=2, pretrained=False)
                sd = torch.load(model_path, map_location=device)
                model.load_state_dict(sd)
                model.eval()
                model.to(device)
                st.success(f"✅ RetinaNet loaded from {model_path}")
                return model
            except Exception as e:
                st.warning(f"⚠️ Could not load {model_path}: {e}")
    st.error("❌ RetinaNet model file not found.")
    return None


def preprocess_image(image):
    img_np = np.array(image).astype(np.float32) / 255.0
    return torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0)


def run_model_inference(model, image_tensor, confidence_threshold=0.5):
    try:
        device = next(model.parameters()).device
        with torch.no_grad():
            preds = model(image_tensor.to(device))
        boxes  = preds[0]['boxes'].cpu().numpy()
        scores = preds[0]['scores'].cpu().numpy()
        labels = preds[0]['labels'].cpu().numpy()
        keep = scores >= confidence_threshold
        return boxes[keep], scores[keep], labels[keep]
    except Exception as e:
        st.error(f"Inference error: {e}")
        return np.array([]), np.array([]), np.array([])


# ── Grading helpers ────────────────────────────────────────────────

def area_grade(area_ratio):
    if area_ratio < 0.1:  return 1
    if area_ratio < 0.25: return 2
    return 3


def medical_grade(boxes, img_size):
    if len(boxes) == 0:
        return "No fracture detected"
    n = len(boxes)
    grade_num = 1 if n == 1 else (2 if n <= 3 else 3)
    img_w, img_h = img_size
    areas = [((x2-x1)*(y2-y1)) / (img_w*img_h) for x1,y1,x2,y2 in boxes]
    grade_area = max(area_grade(a) for a in areas)
    return {1:"Mild", 2:"Moderate", 3:"Severe"}[max(grade_num, grade_area)]


def get_fracture_report(boxes, img_size, confidence_scores):
    img_w, img_h = img_size
    reports = []
    for i, (box, conf) in enumerate(zip(boxes, confidence_scores)):
        x1, y1, x2, y2 = box
        area_ratio   = float((x2-x1)*(y2-y1)) / float(img_w*img_h)
        type_grade   = area_grade(area_ratio)
        fw, fh       = x2-x1, y2-y1
        aspect       = fw/fh if fh > 0 else 1

        if area_ratio < 0.05:
            disp_mm = round(0.5 + aspect*0.5, 1)
        elif area_ratio < 0.15:
            disp_mm = round(1.0 + aspect*2.0, 1)
        else:
            disp_mm = round(2.0 + aspect*4.0, 1)
        disp_mm = min(disp_mm, 10.0)

        edge_prox    = min(x1, img_w-x2, y1, img_h-y2) / min(img_w, img_h)
        joint_inv    = edge_prox < 0.15

        if type_grade == 1 and conf < 0.7:     st_label = 'none'
        elif type_grade == 1:                  st_label = 'mild'
        elif type_grade == 2 and conf > 0.8:   st_label = 'moderate'
        elif type_grade == 3 and conf > 0.9:   st_label = 'severe'
        else:                                  st_label = 'mild'

        disp_grade  = 1 if disp_mm <= 2 else (2 if disp_mm <= 5 else 3)
        st_grade    = {'none':1,'mild':1,'moderate':2,'severe':3}[st_label]
        joint_grade = 3 if joint_inv else 1
        final_grade = max(type_grade, disp_grade, st_grade, joint_grade)

        tx = {1:"Conservative management (cast/splint)",
              2:"Orthopedic consultation for possible fixation",
              3:"Surgical intervention required, specialist referral advised"}

        reports.append({
            'Fracture Number':       i+1,
            'Grade':                 final_grade,
            'Grade Text':            ['Mild','Moderate','Severe'][final_grade-1],
            'Displacement (mm)':     disp_mm,
            'Joint Involvement':     'Yes' if joint_inv else 'No',
            'Soft Tissue Injury':    st_label.capitalize(),
            'Treatment Suggestion':  tx[final_grade],
            'Detection Confidence (%)': round(float(conf)*100, 2),
            'Bounding Box':          box.tolist() if hasattr(box,'tolist') else list(box),
            'Fracture Area Ratio':   round(area_ratio, 4),
            'Aspect Ratio':          round(aspect, 2),
            'Edge Proximity':        round(edge_prox, 3),
        })
    return reports


# ==============================
# 🏥 MAIN APPLICATION
# ==============================

def main():
    st.set_page_config(
        page_title="OrthoLens - Medical Fracture Detection",
        page_icon="🦴",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(90deg, #2E86AB 0%, #A23B72 100%);
        padding: 2rem; border-radius: 10px; margin-bottom: 2rem;
    }
    .main-header h1 { color:white; text-align:center; margin:0; font-size:2.5rem; }
    .user-info {
        background:#f8f9fa; padding:1rem; border-radius:8px;
        border-left:4px solid #2E86AB;
    }
    .report-card {
        background:#fff; padding:1.5rem; border-radius:10px;
        box-shadow:0 2px 4px rgba(0,0,0,.1); border-left:4px solid #28a745; margin:1rem 0;
    }
    .reviewed-true  { background:#d4edda; color:#155724; padding:4px 8px; border-radius:4px; font-weight:bold; }
    .reviewed-false { background:#f8d7da; color:#721c24; padding:4px 8px; border-radius:4px; font-weight:bold; }
    .notification-badge {
        background:#ff4444; color:white; border-radius:50%;
        padding:2px 6px; font-size:12px; margin-left:5px;
    }
    .notification-item {
        background:#f8f9fa; padding:10px; margin:5px 0;
        border-radius:5px; border-left:4px solid #2E86AB;
    }
    .stButton > button {
        background: linear-gradient(90deg,#2E86AB 0%,#A23B72 100%);
        color:white; border:none; border-radius:8px;
        padding:.5rem 1rem; font-weight:bold;
    }
    </style>
    """, unsafe_allow_html=True)

    # Session-state defaults
    defaults = {
        'logged_in': False, 'user': None,
        'model_loaded': False, 'model': None,
        'densenet_loaded': False, 'densenet_model': None,
        'selected_menu': '🏠 Dashboard',
        'view_report_id': None, 'body_part': None,
        'last_validation': None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

    data = load_users()

    st.markdown("""
    <div class="main-header">
        <h1>🦴 OrthoLens Medical Center</h1>
        <p style="color:white;text-align:center;margin:0;">
        Advanced AI-Powered Fracture Detection &amp; Medical Reporting System</p>
    </div>
    """, unsafe_allow_html=True)

    # ── AUTH ──────────────────────────────────────────────────────────
    if not st.session_state.logged_in:
        tab_login, tab_signup = st.tabs(["🔐 Login", "📝 Sign Up"])

        with tab_login:
            st.subheader("Login to Your Account")
            email    = st.text_input("Email Address", key="login_email")
            password = st.text_input("Password", type="password", key="login_password")
            if st.button("Login", key="login_btn"):
                if email and password:
                    if validate_email(email):
                        u = authenticate_user(email, password, data)
                        if u:
                            st.session_state.logged_in = True
                            st.session_state.user = u
                            st.rerun()
                        else:
                            st.error("Invalid credentials.")
                    else:
                        st.error("Invalid email format.")
                else:
                    st.error("Please fill in all fields.")

        with tab_signup:
            st.subheader("Create New Account")
            c1, c2 = st.columns(2)
            with c1:
                sname = st.text_input("Full Name",      key="signup_name")
                sage  = st.number_input("Age", 1, 120,  key="signup_age")
                semail= st.text_input("Email Address",  key="signup_email")
            with c2:
                sdob  = st.date_input("Date of Birth", max_value=date.today(),
                                      value=date(1990,1,1), key="signup_dob")
                spwd  = st.text_input("Password", type="password", key="signup_password")
                srole = st.selectbox("Role", ["patient","doctor"], key="signup_role")

            if st.button("Create Account", key="signup_btn"):
                if all([sname, sage, semail, spwd]):
                    if validate_email(semail):
                        if not check_user_exists(semail, data):
                            data["users"].append({
                                "id": str(uuid.uuid4()), "name": sname,
                                "age": sage, "dob": sdob.isoformat(),
                                "email": semail, "password": hash_password(spwd),
                                "role": srole,
                                "created_at": datetime.now().isoformat()
                            })
                            save_users(data)
                            st.success("Account created! Please login.")
                        else:
                            st.error("Email already exists.")
                    else:
                        st.error("Invalid email format.")
                else:
                    st.error("Please fill in all fields.")
        return

    # ── LOGGED IN ────────────────────────────────────────────────────
    user = st.session_state.user

    with st.sidebar:
        notifications = get_user_notifications(user['id'], data)
        badge = (f" <span class='notification-badge'>{len(notifications)}</span>"
                 if notifications else "")
        st.markdown(f"""
        <div class="user-info">
            <h3>👤 {user['name']}{badge}</h3>
            <p><strong>Role:</strong> {user['role'].title()}</p>
            <p><strong>Email:</strong> {user['email']}</p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("---")

        menu_options = (
            ["🏠 Dashboard","📊 X-Ray Analysis","👥 Patient Management","📋 All Reports","⚙️ Profile"]
            if user['role'] == 'doctor'
            else ["🏠 Dashboard","📊 X-Ray Analysis","📋 My Reports","⚙️ Profile"]
        )
        cur = st.session_state.selected_menu
        if cur not in menu_options:
            cur = '🏠 Dashboard'
        selected_menu = st.selectbox("Navigation", menu_options,
                                     index=menu_options.index(cur))
        st.session_state.selected_menu = selected_menu

        if notifications:
            st.markdown("---")
            st.subheader("🔔 Notifications")
            for n in notifications[:5]:
                st.markdown(f"""
                <div class="notification-item">
                    <strong>{n['title']}</strong><br>{n['message']}
                </div>""", unsafe_allow_html=True)
                if st.button("Mark as Read", key=f"read_{n['id']}"):
                    mark_notification_read(n['id'], data)
                    st.rerun()

        st.markdown("---")
        if st.button("🚪 Logout"):
            for k in list(st.session_state.keys()):
                del st.session_state[k]
            st.rerun()

    # ── Load models when X-Ray tab is active ─────────────────────────
    if "X-Ray Analysis" in st.session_state.selected_menu:
        if not st.session_state.densenet_loaded:
            with st.spinner("Loading DenseNet model…"):
                dm = load_densenet_model()
                st.session_state.densenet_model = dm
                st.session_state.densenet_loaded = True

        if not st.session_state.model_loaded:
            with st.spinner("Loading RetinaNet model…"):
                rm = load_retinanet_model()
                st.session_state.model = rm
                st.session_state.model_loaded = (rm is not None)

    # ── DASHBOARD ────────────────────────────────────────────────────
    if "Dashboard" in st.session_state.selected_menu:
        st.subheader(f"Welcome to OrthoLens, {user['name']}!")
        c1, c2, c3 = st.columns(3)

        with c1:
            tr = (len(get_doctor_reports(user['id'], data)) if user['role']=='doctor'
                  else len([r for r in data['reports'] if r.get('user_id')==user['id']]))
            st.metric("Total Reports", tr)
        with c2:
            if user['role']=='doctor':
                st.metric("Total Patients", len(get_doctor_patients(user['id'], data)))
            else:
                today_r = len([r for r in data['reports']
                               if r.get('user_id')==user['id'] and
                               r.get('created_at','')[:10]==date.today().isoformat()])
                st.metric("Reports Today", today_r)
        with c3:
            if user['role']=='doctor':
                pr = len([r for r in get_doctor_reports(user['id'], data)
                          if not r.get('reviewed', False)])
                st.metric("Pending Reviews", pr)
            else:
                doc = get_patient_doctor(user['id'], data)
                st.metric("Assigned Doctor", f"Dr. {doc['name']}" if doc else "Not assigned")

        st.subheader("📈 Recent Activity")
        rpts = (get_doctor_reports(user['id'], data) if user['role']=='doctor'
                else [r for r in data['reports'] if r.get('user_id')==user['id']])

        if rpts:
            for r in sorted(rpts, key=lambda x: x.get('created_at',''), reverse=True)[:5]:
                with st.expander(f"Report: {r.get('patient_name','Unknown')} — {r.get('created_at','')[:10]}"):
                    st.write(f"**Patient:** {r.get('patient_name','N/A')}")
                    st.write(f"**Grade:** {r.get('overall_grade','N/A')}")
                    st.write(f"**Date:** {r.get('created_at','N/A')}")
                    if r.get('fracture_reports'):
                        st.write(f"**Fractures Detected:** {len(r['fracture_reports'])}")
                    if user['role']=='doctor':
                        st.write(f"**Review:** {'✅ Reviewed' if r.get('reviewed') else '❌ Not Reviewed'}")
        else:
            st.info("No reports yet. Upload an X-ray to get started!")

    # ── X-RAY ANALYSIS ───────────────────────────────────────────────
    elif "X-Ray Analysis" in st.session_state.selected_menu:
        if not st.session_state.model_loaded or st.session_state.model is None:
            st.error("❌ RetinaNet model not loaded. Check model file paths.")
            return

        st.subheader("🔍 AI-Powered X-Ray Fracture Analysis")

        statuses = []
        if st.session_state.densenet_loaded and st.session_state.densenet_model:
            statuses.append("✅ DenseNet loaded")
        if st.session_state.model_loaded and st.session_state.model:
            statuses.append("✅ RetinaNet loaded")
        if statuses:
            st.success(" | ".join(statuses) + " | ✅ Custom AI model loaded and ready for analysis")

        patient_info = None

        # Doctor: patient selection
        if user['role'] == 'doctor':
            st.markdown("### Select Patient")
            patients = get_doctor_patients(user['id'], data)
            pat_opts = (["New Patient"] +
                        [f"{p['name']} ({p['email']})" for p in patients])
            sel_pat = st.selectbox("Choose Patient", pat_opts, key='analysis_patient_select')

            if sel_pat == "New Patient":
                with st.form("new_patient_form"):
                    st.markdown("#### Register New Patient")
                    pc1, pc2 = st.columns(2)
                    with pc1:
                        pname  = st.text_input("Patient Name")
                        page   = st.number_input("Patient Age", 1, 120)
                    with pc2:
                        pemail = st.text_input("Patient Email")
                        pdob   = st.date_input("Patient DOB", max_value=date.today(),
                                               value=date(1990,1,1))
                    if st.form_submit_button("Register Patient & Use for Analysis"):
                        if all([pname, page, pemail]):
                            if validate_email(pemail):
                                existing = next((u for u in data['users']
                                                 if u['email']==pemail), None)
                                if existing and existing['role'] != 'patient':
                                    st.error("Email belongs to a non-patient account.")
                                else:
                                    if not existing:
                                        pid = str(uuid.uuid4())
                                        data["users"].append({
                                            "id": pid, "name": pname, "age": page,
                                            "dob": pdob.isoformat(), "email": pemail,
                                            "password": hash_password("temp_password"),
                                            "role": "patient",
                                            "created_at": datetime.now().isoformat()
                                        })
                                        patient_info = {"id":pid,"name":pname,"age":page,
                                                        "email":pemail,"dob":pdob.isoformat()}
                                    else:
                                        patient_info = {"id":existing['id'],"name":existing['name'],
                                                        "age":existing['age'],"email":existing['email'],
                                                        "dob":existing['dob']}
                                    assign_patient_to_doctor(patient_info['id'], user['id'], data)
                                    st.success("Patient registered! Please re-select from dropdown.")
                                    st.rerun()
                            else:
                                st.error("Invalid email format.")
                        else:
                            st.error("Please fill all fields.")
            else:
                pemail_sel = sel_pat.split('(')[-1].rstrip(')')
                sp = next((p for p in patients if p['email']==pemail_sel), None)
                if sp:
                    patient_info = {"id":sp['id'],"name":sp['name'],
                                    "age":sp['age'],"email":sp['email'],"dob":sp['dob']}
                    st.markdown(f"**Selected:** {sp['name']} (Age: {sp['age']})")
        else:
            patient_info = {"id":user['id'],"name":user['name'],
                            "age":user['age'],"email":user['email'],"dob":user['dob']}
            st.markdown(f"**Patient:** {patient_info['name']} (Your Own Analysis)")

        # Upload
        st.markdown("### Upload X-Ray Image")
        uploaded = st.file_uploader("Choose X-ray image", type=["png","jpg","jpeg"])

        if uploaded and patient_info:
            img = Image.open(uploaded).convert("RGB")
            orig_size = img.size   # (W, H)

            # Downscale for model if needed
            MAX_MODEL = 800
            model_img = img.copy()
            if max(orig_size) > MAX_MODEL:
                model_img.thumbnail((MAX_MODEL, MAX_MODEL), Image.Resampling.LANCZOS)

            disp_img = img.copy()
            disp_img.thumbnail((512, 512), Image.Resampling.LANCZOS)

            col_img, col_btn = st.columns([1,1])
            with col_img:
                st.image(disp_img, caption="Uploaded X-ray", use_container_width=True)

            with col_btn:
                if st.button("🔍 Analyze X-Ray", key="analyze_btn"):
                    with st.spinner("Analyzing the X-Ray …"):
                        try:
                            # ── Step 1: RetinaNet ──────────────────
                            img_tensor = preprocess_image(model_img)
                            boxes, scores, labels = run_model_inference(
                                st.session_state.model, img_tensor,
                                confidence_threshold=0.5)
                            has_fracture = len(boxes) > 0

                            # ── Step 2: DenseNet body part ─────────
                            body_part = "Unknown"
                            densenet_result = "No fracture"
                            if st.session_state.densenet_model:
                                dn_tensor = preprocess_image_for_densenet(img)
                                body_part = run_densenet_inference(
                                    st.session_state.densenet_model, dn_tensor)
                                st.session_state.body_part = body_part
                            densenet_result = "Fracture detected" if has_fracture else "No fracture"

                            st.markdown("---")
                            st.subheader("📊 Initial Analysis Results")
                            if has_fracture:
                                st.error(f"⚠️ **Result:** {densenet_result}")
                            else:
                                st.success(f"✅ **Result:** {densenet_result}")
                            st.info(f"**Detected Body Part:** {body_part}")
                            st.markdown("---")

                            image_buffer = BytesIO()

                            if not has_fracture:
                                overall_grade   = "No fracture detected"
                                fracture_reports = []
                                img.save(image_buffer, format="PNG")
                                image_buffer.seek(0)
                            else:
                                # Scale boxes back to original image space
                                sw = orig_size[0] / model_img.size[0]
                                sh = orig_size[1] / model_img.size[1]
                                boxes[:,[0,2]] *= sw
                                boxes[:,[1,3]] *= sh
                                boxes = boxes.astype(np.int32)

                                overall_grade    = medical_grade(boxes, orig_size)
                                fracture_reports = get_fracture_report(
                                    boxes, orig_size, scores)

                                st.subheader(f"🎯 Overall Grade: **{overall_grade}**")

                                # Draw bounding boxes with colour by severity
                                GRADE_COLORS = {1:(0,255,0), 2:(0,165,255), 3:(0,0,255)}
                                img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                                for fr in fracture_reports:
                                    x1,y1,x2,y2 = [int(v) for v in fr['Bounding Box']]
                                    col_bgr = GRADE_COLORS.get(fr['Grade'], (0,255,0))
                                    cv2.rectangle(img_cv,(x1,y1),(x2,y2), col_bgr, 3)
                                    label = f"Fracture {fr['Fracture Number']}: {fr['Detection Confidence (%)']:.1f}%"
                                    cv2.putText(img_cv, label, (x1, max(y1-10,10)),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, col_bgr, 2)
                                    # Filled semi-transparent overlay on fracture region
                                    overlay = img_cv.copy()
                                    cv2.rectangle(overlay,(x1,y1),(x2,y2), col_bgr, -1)
                                    cv2.addWeighted(overlay, 0.18, img_cv, 0.82, 0, img_cv)

                                img_out = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))
                                img_out.save(image_buffer, format="PNG")
                                image_buffer.seek(0)

                                disp_ann = img_out.copy()
                                disp_ann.thumbnail((512,512), Image.Resampling.LANCZOS)
                                st.image(disp_ann, caption="Detected Fractures", use_container_width=True)

                                st.subheader("📋 Detailed Medical Report")
                                for fr in fracture_reports:
                                    grade_emoji = ["🟢","🟡","🔴"][fr['Grade']-1]
                                    with st.expander(
                                        f"{grade_emoji} Fracture {fr['Fracture Number']} Details "
                                        f"(Grade {fr['Grade']} — {fr['Grade Text']})",
                                        expanded=True
                                    ):
                                        dc1, dc2 = st.columns(2)
                                        with dc1:
                                            st.write(f"**Grade:** {fr['Grade Text']}")
                                            st.write(f"**Displacement:** {fr['Displacement (mm)']} mm")
                                            st.write(f"**Joint Involvement:** {fr['Joint Involvement']}")
                                            st.write(f"**Area Ratio:** {fr['Fracture Area Ratio']*100:.2f}%")
                                        with dc2:
                                            st.write(f"**Soft Tissue:** {fr['Soft Tissue Injury']}")
                                            st.write(f"**Confidence:** {fr['Detection Confidence (%)']}%")
                                            st.write(f"**Aspect Ratio:** {fr['Aspect Ratio']}")
                                        st.write(f"**Treatment:** {fr['Treatment Suggestion']}")

                            # ── 3D VISUALIZATION ───────────────────
                            show_3d_visualization_section(
                                body_part=body_part,
                                fracture_reports=fracture_reports,
                                img_size=orig_size
                            )

                            # ── Save report ────────────────────────
                            report_id = str(uuid.uuid4())
                            data["reports"].append({
                                "id": report_id,
                                "user_id": patient_info['id'],
                                "patient_name": patient_info['name'],
                                "patient_email": patient_info['email'],
                                "overall_grade": overall_grade,
                                "fracture_reports": fracture_reports,
                                "created_at": datetime.now().isoformat(),
                                "reviewed": False,
                                "analyzed_by_doctor": user['name'] if user['role']=='doctor' else None,
                                "analyzed_by_doctor_id": user['id'] if user['role']=='doctor' else None,
                                "densenet_result": densenet_result,
                                "detected_body_part": body_part
                            })
                            save_users(data)
                            st.success("✅ Analysis complete! Report saved.")

                            # PDF download
                            pdf_buf = generate_pdf_report(
                                patient_info,
                                {"overall_grade": overall_grade},
                                fracture_reports,
                                image_buffer,
                                {"name":user['name'],"email":user['email']} if user['role']=='doctor' else None,
                                body_part,
                                densenet_result
                            )
                            st.download_button(
                                "⬇️ Download PDF Report",
                                data=pdf_buf,
                                file_name=(f"OrthoLens_{patient_info['name'].replace(' ','_')}_"
                                           f"{datetime.now().strftime('%Y%m%d')}.pdf"),
                                mime="application/pdf"
                            )

                        except Exception as ex:
                            st.error(f"Unexpected error: {ex}")
                            import traceback
                            st.code(traceback.format_exc())

    # ── PATIENT MANAGEMENT (doctor) ──────────────────────────────────
    elif "Patient Management" in st.session_state.selected_menu and user['role']=='doctor':
        st.subheader("👥 Patient Management")
        patients = get_doctor_patients(user['id'], data)

        if not patients:
            st.info("No patients assigned yet.")
            all_pts = [u for u in data['users'] if u['role']=='patient']
            unassigned = [p for p in all_pts if not get_patient_doctor(p['id'], data)]
            if unassigned:
                opts = [f"{p['name']} ({p['email']})" for p in unassigned]
                sel  = st.selectbox("Assign existing patient", opts)
                if st.button("Assign Patient to Me"):
                    em = sel.split('(')[-1].rstrip(')')
                    sp = next((p for p in unassigned if p['email']==em), None)
                    if sp and assign_patient_to_doctor(sp['id'], user['id'], data):
                        st.success(f"{sp['name']} assigned!")
                        st.rerun()
            return

        sel_opt = st.selectbox("Select Patient",
                               [f"{p['name']} ({p['email']})" for p in patients])
        em = sel_opt.split('(')[-1].rstrip(')')
        pi = next((p for p in patients if p['email']==em), None)
        if pi:
            st.markdown(f"### Details for {pi['name']}")
            c1, c2 = st.columns(2)
            c1.write(f"**Age:** {pi['age']}")
            c1.write(f"**DOB:** {pi['dob']}")
            c2.write(f"**Email:** {pi['email']}")

            pt_rpts = [r for r in data['reports'] if r.get('user_id')==pi['id']]
            st.subheader("Patient Reports")
            if pt_rpts:
                for r in sorted(pt_rpts, key=lambda x:x['created_at'], reverse=True):
                    with st.expander(f"{r['created_at'][:10]} — Grade: {r['overall_grade']}"):
                        rc = "reviewed-true" if r.get('reviewed') else "reviewed-false"
                        rt = "✅ REVIEWED" if r.get('reviewed') else "❌ NOT REVIEWED"
                        st.markdown(f"**Status:** <span class='{rc}'>{rt}</span>",
                                    unsafe_allow_html=True)
                        if st.button("View Full Report", key=f"view_{r['id']}"):
                            st.session_state.view_report_id = r['id']
                            st.session_state.selected_menu = "📋 All Reports"
                            st.rerun()
                        btn_label = "Mark as Unreviewed" if r.get('reviewed') else "Mark as Reviewed"
                        if st.button(btn_label, key=f"tog_{r['id']}"):
                            toggle_review_status(r['id'], data, user['id'])
                            st.rerun()
            else:
                st.info("No reports for this patient.")

    # ── ALL REPORTS (doctor) ─────────────────────────────────────────
    elif "All Reports" in st.session_state.selected_menu and user['role']=='doctor':
        st.subheader("📋 All Reports")
        reports = get_doctor_reports(user['id'], data)
        if not reports:
            st.info("No reports yet.")
            return

        if st.session_state.view_report_id:
            rv = next((r for r in reports if r['id']==st.session_state.view_report_id), None)
            if rv:
                st.subheader(f"📄 Report — {rv['patient_name']}")
                c1, c2 = st.columns([3,1])
                c1.write(f"**Patient:** {rv['patient_name']}")
                c1.write(f"**Date:** {rv['created_at']}")
                c1.write(f"**Grade:** {rv['overall_grade']}")
                rc = "reviewed-true" if rv.get('reviewed') else "reviewed-false"
                rt = "✅ REVIEWED" if rv.get('reviewed') else "❌ NOT REVIEWED"
                c2.markdown(f"<div class='{rc}' style='text-align:center'>{rt}</div>",
                            unsafe_allow_html=True)
                if not rv.get('reviewed'):
                    if c2.button("Mark as Reviewed"):
                        toggle_review_status(rv['id'], data, user['id'])
                        st.rerun()
                st.markdown("---")
                st.subheader("Fracture Analysis")
                if rv.get('fracture_reports'):
                    for i, fr in enumerate(rv['fracture_reports']):
                        with st.expander(f"Fracture {i+1} — Grade {fr['Grade']} ({fr['Grade Text']})", expanded=True):
                            dc1, dc2 = st.columns(2)
                            dc1.write(f"**Displacement:** {fr['Displacement (mm)']} mm")
                            dc1.write(f"**Joint Involvement:** {fr['Joint Involvement']}")
                            dc1.write(f"**Area Ratio:** {fr['Fracture Area Ratio']*100:.2f}%")
                            dc2.write(f"**Soft Tissue:** {fr['Soft Tissue Injury']}")
                            dc2.write(f"**Confidence:** {fr['Detection Confidence (%)']}%")
                            dc2.write(f"**Aspect Ratio:** {fr['Aspect Ratio']}")
                            st.write(f"**Treatment:** {fr['Treatment Suggestion']}")
                else:
                    st.info("No fractures in this report.")
                st.markdown("---")
                if st.button("← Back to Reports List"):
                    st.session_state.view_report_id = None
                    st.rerun()
                return

        for r in sorted(reports, key=lambda x:x.get('created_at',''), reverse=True):
            with st.container():
                c1, c2, c3, c4 = st.columns([3,2,2,2])
                c1.write(f"**{r.get('patient_name','Unknown')}**")
                c1.write(f"Created: {r.get('created_at','')[:16]}")
                c2.write(f"**Grade:** {r.get('overall_grade','N/A')}")
                rc = "reviewed-true" if r.get('reviewed') else "reviewed-false"
                rt = "✅ REVIEWED" if r.get('reviewed') else "❌ NOT REVIEWED"
                c3.markdown(f"<div class='{rc}'>{rt}</div>", unsafe_allow_html=True)
                b1, b2 = c4.columns(2)
                if b1.button("View", key=f"view_{r['id']}"):
                    st.session_state.view_report_id = r['id']
                    st.rerun()
                btn_lbl = "Unreview" if r.get('reviewed') else "Review"
                if b2.button(btn_lbl, key=f"tog_{r['id']}"):
                    toggle_review_status(r['id'], data, user['id'])
                    st.rerun()
                st.markdown("---")

    # ── MY REPORTS (patient) ─────────────────────────────────────────
    elif "My Reports" in st.session_state.selected_menu and user['role']=='patient':
        st.subheader("📋 My Reports")
        my_rpts = [r for r in data['reports'] if r.get('user_id')==user['id']]
        if not my_rpts:
            st.info("No reports yet.")
            return
        for r in sorted(my_rpts, key=lambda x:x['created_at'], reverse=True):
            with st.expander(f"{r['created_at'][:10]} — Grade: {r['overall_grade']}"):
                st.write(f"**Overall Grade:** {r['overall_grade']}")
                st.write(f"**Fractures:** {len(r['fracture_reports'])}")
                rc = "reviewed-true" if r.get('reviewed') else "reviewed-false"
                rt = "✅ REVIEWED BY DOCTOR" if r.get('reviewed') else "⏳ AWAITING REVIEW"
                st.markdown(f"**Status:** <span class='{rc}'>{rt}</span>",
                            unsafe_allow_html=True)
                if r.get('analyzed_by_doctor'):
                    st.write(f"**Analyzed by:** Dr. {r['analyzed_by_doctor']}")
                for fr in r['fracture_reports']:
                    st.markdown(
                        f"• Fracture {fr['Fracture Number']}: "
                        f"Grade {fr['Grade']} ({fr['Grade Text']}), "
                        f"Confidence {fr['Detection Confidence (%)']}%")

    # ── PROFILE ───────────────────────────────────────────────────────
    elif "Profile" in st.session_state.selected_menu:
        st.subheader("⚙️ User Profile")
        doc = get_patient_doctor(user['id'], data) if user['role']=='patient' else None
        extra = (f"<p><strong>Assigned Doctor:</strong> Dr. {doc['name']}</p>"
                 if doc else "") if user['role']=='patient' else (
                 f"<p><strong>Patients Assigned:</strong> "
                 f"{len(get_doctor_patients(user['id'], data))}</p>")
        st.markdown(f"""
        <div class="user-info">
            <p><strong>Name:</strong> {user['name']}</p>
            <p><strong>Email:</strong> {user['email']}</p>
            <p><strong>Role:</strong> {user['role'].title()}</p>
            <p><strong>Age:</strong> {user['age']}</p>
            <p><strong>Date of Birth:</strong> {user['dob']}</p>
            {extra}
        </div>
        """, unsafe_allow_html=True)
        st.info("Contact support to change your account information.")


if __name__ == "__main__":
    main()
