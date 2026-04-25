"""
OrthoLens — Combined Fracture Detection, Severity Grading & 3D Visualization
=============================================================================
Sources:
  • Fracture detection + severity grading  → Code 1 (app.py)
  • 3D bone visualization                  → Code 2 (standalone)
  • 3D model validation                    → Report §4.4.1 + Code 1 (validate_bone_model)

§4.4.1 — 3D Visualization Evaluation (from project report)
───────────────────────────────────────────────────────────
The evaluation focuses on spatial accuracy and anatomical correctness.
The centre of the detected fracture bounding box is projected from 2-D X-ray
space into the 3-D coordinate space of the corresponding bone model via a
normalised coordinate transformation.

Metrics implemented:
  1. Mapping Error       — Euclidean distance between the projected fracture
                           location in 3-D space and the anatomical reference
                           point on the mesh surface.
  2. Anatomical Alignment — Checks that the projected fracture centroid lands
                            inside the valid anatomical region of the bone model
                            (nearest-surface-point check + boundary tolerance).
  3. Geometric Consistency — Dimension check (length / width vs. reference
                              ranges ±40 %) and aspect-ratio validation.
  4. Shape Correctness    — PCA on mesh vertices; first component variance
                            compared to anatomical expectation.
  5. Mesh Integrity       — Watertight + manifold checks.

A composite validation score (0–100) is computed from the above checks and
the detection confidence, then classified as:
  • High confidence   (score > 80)  ✅
  • Moderate confidence (score > 55) ⚠️
  • Low confidence    (score ≤ 55)  ❌

Run:
  streamlit run ortholens_combined.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn
from torchvision.models.detection import retinanet_resnet50_fpn
from torchvision import transforms
from PIL import Image
import trimesh
import plotly.graph_objects as go
import streamlit as st
import cv2
from io import BytesIO
from sklearn.decomposition import PCA


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 0 — §4.4.1  3D VISUALIZATION EVALUATION METRICS
# ══════════════════════════════════════════════════════════════════════════════
#
#  Two metrics from the project report are implemented here as standalone
#  functions so they can be called independently of the Streamlit UI:
#
#   compute_mapping_error()       → Metric 1: Mapping Error
#   check_anatomical_alignment()  → Metric 2: Anatomical Alignment
#
#  Both operate on normalised mesh vertex space [-1, 1]^3, matching the
#  coordinate system used in render_bone_3d().
# ──────────────────────────────────────────────────────────────────────────────


def _project_box_to_3d(box: list | np.ndarray,
                        img_size: tuple) -> np.ndarray:
    """
    Normalised coordinate transformation:
    Maps the centre of a 2-D fracture bounding box (pixel space) into
    the normalised 3-D mesh coordinate space [-1, 1]^3.

    The X-ray is treated as a frontal projection:
      • image-x  →  mesh-x  (lateral)
      • image-y  →  mesh-y  (superior–inferior, flipped)
      • mesh-z   →  0.0     (depth unknown from 2-D; set to centroid depth)

    Args:
        box      : [x1, y1, x2, y2] in pixel coordinates
        img_size : (width, height) of the original X-ray

    Returns:
        np.ndarray shape (3,) in normalised mesh space
    """
    x1, y1, x2, y2 = box
    W, H = img_size

    # Centre of bounding box, normalised to [0, 1]
    cx_norm = (x1 + x2) / 2.0 / W
    cy_norm = (y1 + y2) / 2.0 / H

    # Map to [-1, 1]; flip y so superior = +1
    fx =  cx_norm * 2.0 - 1.0
    fy =  1.0 - cy_norm * 2.0
    fz =  0.0   # depth unknown from single 2-D projection

    return np.array([fx, fy, fz], dtype=np.float32)


def compute_mapping_error(box: list | np.ndarray,
                           img_size: tuple,
                           mesh_vertices: np.ndarray) -> dict:
    """
    §4.4.1 — Metric 1: Mapping Error

    Computes the Euclidean distance between the projected fracture location
    in 3-D space and the nearest point on the bone mesh surface.

    A low mapping error indicates that the fracture centre maps cleanly onto
    the mesh surface; a high error suggests the projection misses the bone
    (e.g. wrong body-part model or extreme view angle).

    Args:
        box           : [x1, y1, x2, y2] fracture bounding box (pixels)
        img_size      : (W, H) of the original X-ray
        mesh_vertices : (N, 3) normalised mesh vertices from render_bone_3d()

    Returns:
        dict with keys:
          projected_point : np.ndarray (3,)  — 3-D projection of box centre
          nearest_point   : np.ndarray (3,)  — closest vertex on the mesh
          mapping_error   : float            — Euclidean distance (mesh units)
          mapping_label   : str              — 'Good' / 'Acceptable' / 'Poor'
    """
    projected = _project_box_to_3d(box, img_size)

    # Euclidean distance from projected point to every vertex
    dists          = np.linalg.norm(mesh_vertices - projected, axis=1)
    nearest_idx    = int(np.argmin(dists))
    nearest_point  = mesh_vertices[nearest_idx]
    mapping_error  = float(dists[nearest_idx])

    # Thresholds in normalised mesh units (mesh spans [-1, 1] → max span ≈ 2)
    if mapping_error < 0.20:
        label = "Good"
    elif mapping_error < 0.45:
        label = "Acceptable"
    else:
        label = "Poor"

    return {
        "projected_point": projected,
        "nearest_point":   nearest_point,
        "mapping_error":   round(mapping_error, 4),
        "mapping_label":   label,
    }


def check_anatomical_alignment(box: list | np.ndarray,
                                img_size: tuple,
                                mesh_vertices: np.ndarray,
                                boundary_tolerance: float = 0.15) -> dict:
    """
    §4.4.1 — Metric 2: Anatomical Alignment

    Checks that the projected fracture centroid lands inside the valid
    anatomical region of the bone model.

    Strategy:
      • Project box centre to 3-D (same normalised transform as above).
      • Compute the convex hull of the mesh vertices and test whether the
        projected point is within `boundary_tolerance` of the hull.
      • 'Within region'  → projection is inside or on the mesh boundary.
      • 'Near boundary'  → projection is just outside (within tolerance).
      • 'Outside region' → projection is clearly outside the bone model.

    Args:
        box                : [x1, y1, x2, y2] in pixels
        img_size           : (W, H)
        mesh_vertices      : (N, 3) normalised vertices
        boundary_tolerance : allowable signed distance outside hull (mesh units)

    Returns:
        dict with keys:
          projected_point : np.ndarray (3,)
          aligned         : bool   — True if within or near-boundary
          alignment_label : str    — 'Within Region' / 'Near Boundary' / 'Outside Region'
          signed_distance : float  — positive = inside, negative = outside (approx)
    """
    from scipy.spatial import ConvexHull, Delaunay

    projected = _project_box_to_3d(box, img_size)

    try:
        hull     = ConvexHull(mesh_vertices)
        tri      = Delaunay(mesh_vertices[hull.vertices])
        inside   = tri.find_simplex(projected) >= 0

        # Approximate signed distance: min distance to hull facets
        # (negative means outside)
        facet_dists = []
        for eq in hull.equations:
            normal, offset = eq[:3], eq[3]
            facet_dists.append(-(np.dot(normal, projected) + offset))
        signed_dist = float(min(facet_dists))

        if inside:
            label   = "Within Region"
            aligned = True
        elif signed_dist >= -boundary_tolerance:
            label   = "Near Boundary"
            aligned = True
        else:
            label   = "Outside Region"
            aligned = False

    except Exception:
        # Fallback: use simple nearest-vertex proximity
        dists       = np.linalg.norm(mesh_vertices - projected, axis=1)
        min_dist    = float(np.min(dists))
        signed_dist = -min_dist
        inside      = min_dist < boundary_tolerance
        label       = "Within Region" if inside else "Outside Region"
        aligned     = bool(inside)

    return {
        "projected_point": projected,
        "aligned":         bool(aligned),
        "alignment_label": label,
        "signed_distance": round(signed_dist, 4),
    }


def run_visualization_evaluation(boxes: list,
                                  img_size: tuple,
                                  mesh_vertices: np.ndarray) -> list[dict]:
    """
    §4.4.1 — Run both evaluation metrics for every detected fracture box.

    Args:
        boxes         : list of [x1,y1,x2,y2] (pixel coords, original image)
        img_size      : (W, H)
        mesh_vertices : (N, 3) normalised mesh vertices (after centering/scaling
                         in render_bone_3d)

    Returns:
        list of dicts, one per fracture, containing mapping + alignment results
    """
    results = []
    for i, box in enumerate(boxes):
        mapping   = compute_mapping_error(box, img_size, mesh_vertices)
        alignment = check_anatomical_alignment(box, img_size, mesh_vertices)
        results.append({
            "fracture_index":   i + 1,
            "mapping_error":    mapping["mapping_error"],
            "mapping_label":    mapping["mapping_label"],
            "projected_point":  mapping["projected_point"],
            "nearest_point":    mapping["nearest_point"],
            "aligned":          alignment["aligned"],
            "alignment_label":  alignment["alignment_label"],
            "signed_distance":  alignment["signed_distance"],
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 1 — AI MODELS
# ══════════════════════════════════════════════════════════════════════════════

class DenseNetMURA(nn.Module):
    """
    Multi-task DenseNet-121:
      • fracture_head  → binary fracture probability
      • region_head   → body-part classification (7 classes)
    """
    def __init__(self):
        super().__init__()
        from torchvision.models import densenet121
        base = densenet121(pretrained=False)
        self.features = base.features
        self.fc = nn.Linear(1024, 512)
        self.fracture_head = nn.Linear(512, 1)
        self.region_head   = nn.Linear(512, 7)

    def forward(self, x):
        x = self.features(x)
        x = torch.relu(x)
        x = torch.nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return self.fracture_head(x), self.region_head(x)


@st.cache_resource
def load_densenet_model():
    """Load DenseNet MURA model from disk (cached across reruns)."""
    path = "models/densenet_mura_best.pth"
    if not os.path.exists(path):
        st.warning(f"⚠️  DenseNet weights not found at `{path}`")
        return None
    try:
        model = DenseNetMURA()
        state = torch.load(path, map_location="cpu")
        # Handle various checkpoint formats
        state = state.get("state_dict", state.get("model_state_dict", state))
        model.load_state_dict(state)
        model.eval()
        return model
    except Exception as e:
        st.warning(f"⚠️  DenseNet load error: {e}")
        return None


@st.cache_resource
def load_retinanet_model():
    """Load custom-trained RetinaNet from disk (cached across reruns)."""
    candidates = ["retinanet_trained.pth", "models/retinanet_trained.pth"]
    for path in candidates:
        if os.path.exists(path):
            try:
                model = retinanet_resnet50_fpn(num_classes=2, pretrained=False)
                model.load_state_dict(torch.load(path, map_location="cpu"))
                model.eval()
                return model
            except Exception as e:
                st.warning(f"⚠️  RetinaNet load error ({path}): {e}")
    st.error("❌  RetinaNet weights not found.")
    return None


# ── Preprocessing helpers ────────────────────────────────────────────────────

def preprocess_for_densenet(pil_img: Image.Image) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    return tf(pil_img).unsqueeze(0)


def preprocess_for_retinanet(pil_img: Image.Image) -> torch.Tensor:
    arr = np.array(pil_img).astype(np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


# ── Inference ────────────────────────────────────────────────────────────────

BODY_PART_CLASSES = ["Elbow", "Finger", "Forearm", "Hand", "Humerus", "Shoulder", "Wrist"]


def run_densenet(model, tensor: torch.Tensor):
    """Returns (body_part_str, fracture_prob_float)."""
    with torch.no_grad():
        frac_logit, region_logit = model(tensor)
    frac_prob   = torch.sigmoid(frac_logit).item()
    region_pred = torch.argmax(torch.softmax(region_logit, dim=1), dim=1).item()
    return BODY_PART_CLASSES[region_pred], frac_prob


def run_retinanet(model, tensor: torch.Tensor, threshold: float = 0.5):
    """Returns (boxes ndarray [N,4], scores ndarray [N])."""
    with torch.no_grad():
        preds = model(tensor)
    boxes  = preds[0]["boxes"].numpy()
    scores = preds[0]["scores"].numpy()
    keep   = scores >= threshold
    return boxes[keep], scores[keep]


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 2 — FRACTURE SEVERITY GRADING  (from Code 1)
# ══════════════════════════════════════════════════════════════════════════════

def _area_grade(area_ratio: float) -> int:
    if area_ratio < 0.10:
        return 1
    elif area_ratio < 0.25:
        return 2
    return 3


def medical_grade(boxes: np.ndarray, img_size: tuple) -> str:
    """Overall severity label based on box count + area."""
    if len(boxes) == 0:
        return "No fracture detected"
    w, h = img_size
    n = len(boxes)
    grade_num  = 1 if n == 1 else (2 if n <= 3 else 3)
    areas      = [float((x2 - x1) * (y2 - y1)) / float(w * h)
                  for x1, y1, x2, y2 in boxes]
    grade_area = max(_area_grade(a) for a in areas)
    final      = max(grade_num, grade_area)
    return ["Mild", "Moderate", "Severe"][final - 1]


def get_fracture_reports(boxes: np.ndarray, img_size: tuple,
                         scores: np.ndarray) -> list[dict]:
    """
    Per-fracture structured report dict including:
    grade, displacement, joint involvement, soft-tissue, treatment.
    """
    img_w, img_h = img_size
    reports = []

    for i, (box, conf) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box
        area_ratio   = float((x2 - x1) * (y2 - y1)) / float(img_w * img_h)
        type_grade   = _area_grade(area_ratio)

        fw, fh       = x2 - x1, y2 - y1
        aspect       = fw / fh if fh > 0 else 1.0

        # Estimated displacement (heuristic, mm-equivalent)
        if area_ratio < 0.05:
            disp = round(0.5 + aspect * 0.5, 1)
        elif area_ratio < 0.15:
            disp = round(1.0 + aspect * 2.0, 1)
        else:
            disp = round(2.0 + aspect * 4.0, 1)
        disp = min(disp, 10.0)

        # Joint involvement → distance to nearest image edge
        edge_dist    = min(x1, img_w - x2, y1, img_h - y2)
        edge_prox    = edge_dist / min(img_w, img_h)
        joint        = edge_prox < 0.15

        # Soft-tissue severity
        if type_grade == 1 and conf < 0.7:
            soft = "none"
        elif type_grade == 1:
            soft = "mild"
        elif type_grade == 2 and conf > 0.8:
            soft = "moderate"
        elif type_grade == 3 and conf > 0.9:
            soft = "severe"
        else:
            soft = "mild"

        disp_grade = 1 if disp <= 2 else (2 if disp <= 5 else 3)
        st_grade   = {"none": 1, "mild": 1, "moderate": 2, "severe": 3}[soft]
        j_grade    = 3 if joint else 1
        final      = max(type_grade, disp_grade, st_grade, j_grade)

        treatment_map = {
            1: "Conservative management (cast / splint)",
            2: "Orthopedic consultation — possible fixation",
            3: "Surgical intervention required — specialist referral advised",
        }

        reports.append({
            "Fracture Number":          i + 1,
            "Grade":                    final,
            "Grade Text":               ["Mild", "Moderate", "Severe"][final - 1],
            "Displacement (mm)":        disp,
            "Joint Involvement":        "Yes" if joint else "No",
            "Soft Tissue Injury":       soft.capitalize(),
            "Treatment Suggestion":     treatment_map[final],
            "Detection Confidence (%)": round(float(conf) * 100, 2),
            "Bounding Box":             box.tolist(),
            "Fracture Area Ratio":      round(area_ratio, 4),
            "Aspect Ratio":             round(aspect, 2),
            "Edge Proximity":           round(edge_prox, 3),
        })

    return reports


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 3 — 3D MODEL VALIDATION  (from Code 1 report)
# ══════════════════════════════════════════════════════════════════════════════

#  Anatomical reference ranges (Gray's Anatomy + orthopedic literature)
ANATOMICAL_REFERENCE = {
    "Radius":    {"length": (220, 260), "width": (15, 20), "volume": (20000, 35000),
                  "type": "long",  "aspect_ratio_min": 10.0, "pca_variance_main": 0.85},
    "Ulna":      {"length": (235, 275), "width": (12, 18), "volume": (18000, 32000),
                  "type": "long",  "aspect_ratio_min": 12.0, "pca_variance_main": 0.85},
    "Humerus":   {"length": (290, 340), "width": (18, 22), "volume": (40000, 60000),
                  "type": "long",  "aspect_ratio_min": 14.0, "pca_variance_main": 0.85},
    "Clavicle":  {"length": (140, 160), "width": (12, 18), "volume": (8000,  15000),
                  "type": "long",  "aspect_ratio_min":  8.0, "pca_variance_main": 0.80},
    # Carpal bones
    "Scaphoid":  {"length": (25, 30), "width": (14, 16), "height": (10, 14),
                  "volume": (2000, 4000), "type": "short",
                  "aspect_ratio_max": 2.5, "pca_variance_main": 0.60},
    "Lunate":    {"length": (15, 20), "width": (12, 17), "height": (10, 14),
                  "volume": (1500, 3000), "type": "short",
                  "aspect_ratio_max": 2.2, "pca_variance_main": 0.60},
    "Capitate":  {"length": (18, 24), "width": (12, 16), "height": (15, 20),
                  "volume": (2500, 4500), "type": "short",
                  "aspect_ratio_max": 2.2, "pca_variance_main": 0.60},
    "Hamate":    {"length": (15, 22), "width": (12, 18), "height": (12, 18),
                  "volume": (2000, 4000), "type": "short",
                  "aspect_ratio_max": 2.3, "pca_variance_main": 0.60},
    "Pisiform":  {"length": (10, 15), "width": (8, 12),  "height": (8, 12),
                  "volume": (500, 1200),  "type": "short",
                  "aspect_ratio_max": 2.0, "pca_variance_main": 0.60},
    "Trapezium": {"length": (16, 22), "width": (12, 18), "height": (12, 16),
                  "volume": (1800, 3500), "type": "short",
                  "aspect_ratio_max": 2.2, "pca_variance_main": 0.60},
    "Triquetrum":{"length": (12, 18), "width": (10, 15), "height": (10, 15),
                  "volume": (1200, 2500), "type": "short",
                  "aspect_ratio_max": 2.2, "pca_variance_main": 0.60},
    # Metacarpals
    "Metacarpal":       {"length": (40, 70), "width": (8, 14), "volume": (4000, 8000),
                         "type": "long", "aspect_ratio_min": 5.0, "pca_variance_main": 0.80},
    "1st Metacarpal":   {"length": (40, 50), "width": (10, 14), "volume": (3500, 6000),
                         "type": "long", "aspect_ratio_min": 4.0, "pca_variance_main": 0.80},
    "2nd Metacarpal":   {"length": (60, 70), "width": (8, 12),  "volume": (5000, 8000),
                         "type": "long", "aspect_ratio_min": 6.0, "pca_variance_main": 0.80},
    "3rd Metacarpal":   {"length": (60, 70), "width": (8, 12),  "volume": (5000, 8000),
                         "type": "long", "aspect_ratio_min": 6.0, "pca_variance_main": 0.80},
    "4th Metacarpal":   {"length": (55, 65), "width": (8, 12),  "volume": (4500, 7500),
                         "type": "long", "aspect_ratio_min": 5.5, "pca_variance_main": 0.80},
    "5th Metacarpal":   {"length": (50, 60), "width": (8, 12),  "volume": (4000, 7000),
                         "type": "long", "aspect_ratio_min": 5.0, "pca_variance_main": 0.80},
    # Phalanges
    "Phalanx":          {"length": (25, 45), "width": (8, 14), "volume": (1500, 3500),
                         "type": "long", "aspect_ratio_min": 3.0, "pca_variance_main": 0.75},
    "Distal Phalanx":   {"length": (15, 25), "width": (6, 10),  "volume": (500,  1500),
                         "type": "short-long", "aspect_ratio_min": 2.0,
                         "aspect_ratio_max": 3.5, "pca_variance_main": 0.70},
    "Middle Phalanx":   {"length": (20, 30), "width": (7, 11),  "volume": (800,  2000),
                         "type": "long", "aspect_ratio_min": 2.5, "pca_variance_main": 0.75},
    "Proximal Phalanx": {"length": (30, 45), "width": (8, 14),  "volume": (1500, 3500),
                         "type": "long", "aspect_ratio_min": 3.0, "pca_variance_main": 0.75},
    "Thumb Proximal":   {"length": (25, 35), "width": (8, 14),  "volume": (1200, 2800),
                         "type": "long", "aspect_ratio_min": 2.5, "pca_variance_main": 0.75},
    "Scapula":          {"length": (140, 180), "width": (90, 120), "volume": (30000, 50000),
                         "type": "flat", "aspect_ratio_max": 2.0, "pca_variance_main": 0.60},
}


def validate_bone_model(mesh, bone_name: str,
                         confidence_score: float = 0.8) -> dict:
    """
    Anatomical validation of a trimesh mesh against ANATOMICAL_REFERENCE.

    Returns a dict:
      valid   : bool
      score   : float  (0–100)
      label   : str
      checks  : dict   (watertight, manifold, dimensions, aspect_ratio, pca)
      issues  : list[str]
    """
    result = {"valid": True, "score": 100.0, "checks": {}, "issues": []}

    # ── Scale fix: assume unit-cube OBJ → approximate mm ─────────────
    try:
        mesh = mesh.copy()
        mesh.apply_scale(200)
    except Exception:
        pass

    # ── Lookup reference ──────────────────────────────────────────────
    ref_key = next(
        (k for k in ANATOMICAL_REFERENCE if k.lower() in bone_name.lower()),
        None
    )
    if ref_key is None:
        result["issues"].append("⚠️ No anatomical reference — skipping strict validation")
        result["label"] = "Unverified ❓"
        return result
    ref = ANATOMICAL_REFERENCE[ref_key]

    # ── 1. Mesh integrity ─────────────────────────────────────────────
    try:
        result["checks"]["watertight"] = bool(mesh.is_watertight)
        if not mesh.is_watertight:
            result["score"] -= 10
            result["issues"].append("⚠️ Mesh not watertight")
    except Exception:
        result["checks"]["watertight"] = False

    try:
        result["checks"]["manifold"] = bool(mesh.is_volume)
        if not mesh.is_volume:
            result["score"] -= 8
            result["issues"].append("⚠️ Mesh not fully manifold")
    except Exception:
        result["checks"]["manifold"] = False

    # ── 2. Dimension check (±40 % tolerance) ─────────────────────────
    try:
        extents = mesh.bounding_box.extents
        length, width, height = sorted(extents, reverse=True)
        result["checks"]["dimensions"] = {
            "length_mm": round(length, 1),
            "width_mm":  round(width, 1),
            "height_mm": round(height, 1),
        }

        def _in_range(val, rng):
            lo, hi = rng
            return (lo * 0.6) <= val <= (hi * 1.4)

        if "length" in ref and not _in_range(length, ref["length"]):
            result["score"] -= 10
            result["issues"].append("⚠️ Length outside expected range")
        if "width" in ref and not _in_range(width, ref["width"]):
            result["score"] -= 6
            result["issues"].append("⚠️ Width outside expected range")
    except Exception:
        result["issues"].append("⚠️ Dimension check skipped")

    # ── 3. Aspect-ratio check ─────────────────────────────────────────
    try:
        nonzero = extents[extents > 0]
        aspect  = float(max(extents)) / float(min(nonzero))
        result["checks"]["aspect_ratio"] = round(aspect, 2)

        if ref.get("type") == "long":
            if aspect < ref.get("aspect_ratio_min", 5.0) * 0.7:
                result["score"] -= 8
                result["issues"].append("⚠️ Aspect ratio low for long bone")
        elif ref.get("type") == "short":
            if aspect > ref.get("aspect_ratio_max", 2.5) * 1.3:
                result["score"] -= 8
                result["issues"].append("⚠️ Aspect ratio high for short bone")
    except Exception:
        result["issues"].append("⚠️ Aspect ratio check skipped")

    # ── 4. PCA shape signature ────────────────────────────────────────
    try:
        verts = mesh.vertices
        if len(verts) > 3000:
            idx   = np.random.choice(len(verts), 3000, replace=False)
            verts = verts[idx]
        pca      = PCA(n_components=3).fit(verts)
        variance = float(pca.explained_variance_ratio_[0])
        result["checks"]["pca"] = round(variance, 3)
        expected = ref.get("pca_variance_main", 0.70)
        if abs(variance - expected) > 0.25:
            result["score"] -= 5
    except Exception:
        result["issues"].append("⚠️ PCA check skipped")

    # ── 5. Confidence boost ───────────────────────────────────────────
    if confidence_score > 0.85:
        result["score"] += 10
    elif confidence_score > 0.70:
        result["score"] += 5

    result["score"] = min(100.0, max(0.0, result["score"]))
    result["valid"] = result["score"] >= 40

    if result["score"] > 80:
        result["label"] = "High Confidence ✅"
    elif result["score"] > 55:
        result["label"] = "Moderate Confidence ⚠️"
    else:
        result["label"] = "Low Confidence ❌"

    return result


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 4 — 3D VISUALIZATION  (from Code 2, enhanced)
# ══════════════════════════════════════════════════════════════════════════════

# Body-part → OBJ file mapping  (extend as models become available)
BODY_PART_TO_MODELS: dict[str, list[tuple[str, str]]] = {
    "Elbow":    [],   # no model yet
    "Finger":   [
        ("Distal Phalanx",   "bone_models/finger/distal_phalanx.obj"),
        ("Middle Phalanx",   "bone_models/finger/middle_phalanx.obj"),
        ("Proximal Phalanx", "bone_models/finger/proximal_phalanx.obj"),
    ],
    "Forearm":  [
        ("Radius", "models/left radius.obj"),
        ("Ulna",   "models/left ulna.obj"),
    ],
    "Hand":     [
        ("Capitate",       "bone_models/hand/left_capitate.obj"),
        ("Hamate",         "bone_models/hand/left_hamate.obj"),
        ("Lunate",         "bone_models/hand/left_lunate.obj"),
        ("Pisiform",       "bone_models/hand/left_pisiform.obj"),
        ("Scaphoid",       "bone_models/hand/left_scaphoid.obj"),
        ("Trapezium",      "bone_models/hand/left_trapezium.obj"),
        ("Triquetrum",     "bone_models/hand/left_triquetrum.obj"),
        ("1st Metacarpal", "bone_models/hand/left_first_metacarpal.obj"),
        ("2nd Metacarpal", "bone_models/hand/left_second_metacarpal.obj"),
        ("3rd Metacarpal", "bone_models/hand/left_third_metacarpal.obj"),
        ("4th Metacarpal", "bone_models/hand/left_fourth_metacarpal.obj"),
        ("5th Metacarpal", "bone_models/hand/left_fifth_metacarpal.obj"),
        ("Index Phalanx",  "bone_models/hand/left_index_phalanx.obj"),
        ("Thumb Proximal", "bone_models/hand/left_thumb_pp.obj"),
    ],
    "Humerus":  [],   # no model yet
    "Shoulder": [
        ("Clavicle", "models/left clavicle.obj"),
        ("Scapula",  "bone_models/shoulder/left_scapula.obj"),
    ],
    "Wrist":    [
        ("Capitate",   "bone_models/wrist/left_capitate.obj"),
        ("Hamate",     "bone_models/wrist/left_hamate.obj"),
        ("Lunate",     "bone_models/wrist/left_lunate.obj"),
        ("Pisiform",   "bone_models/wrist/left_pisiform.obj"),
        ("Scaphoid",   "bone_models/wrist/left_scaphoid.obj"),
        ("Trapezium",  "bone_models/wrist/left_trapezium.obj"),
        ("Triquetrum", "bone_models/wrist/left_triquetrum.obj"),
    ],
}


def _fracture_intensity(vertices: np.ndarray,
                        boxes: list | None,
                        img_size: tuple | None) -> np.ndarray:
    """
    Map 2-D fracture bounding boxes onto normalised 3-D vertex space.
    Returns a float array [0, 1] per vertex (0 = healthy, 1 = fracture zone).
    From Code 2 render_3d logic, applied to the validated mesh.
    """
    intensity = np.zeros(len(vertices), dtype=np.float32)
    if not boxes or img_size is None:
        return intensity

    w, h = img_size
    for box in boxes:
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2 / w      # normalised [0,1]
        cy = (y1 + y2) / 2 / h
        fx =  cx * 2 - 1             # → [-1, 1] to match normalised mesh
        fy =  1 - cy * 2
        dist = np.sqrt((vertices[:, 0] - fx) ** 2 +
                       (vertices[:, 1] - fy) ** 2)
        mask = dist < 0.30
        intensity[mask] = np.maximum(intensity[mask], 1.0 - dist[mask] / 0.30)

    return intensity


def render_bone_3d(obj_path: str, bone_name: str,
                   fracture_boxes: list | None = None,
                   img_size: tuple | None = None,
                   fracture_scores: np.ndarray | None = None) -> dict | None:
    """
    Load OBJ → validate → render interactive Plotly 3-D mesh.

    Fracture zones are highlighted in red via vertex intensity colouring
    (logic from Code 2); validation panel is shown in an expander (Code 1).

    Returns the validation result dict.
    """
    # ── Load mesh ─────────────────────────────────────────────────────
    try:
        mesh = trimesh.load(obj_path, force="mesh")
    except Exception as e:
        st.error(f"Could not load OBJ `{obj_path}`: {e}")
        return None

    # ── Run validation ────────────────────────────────────────────────
    conf = float(np.max(fracture_scores)) if (
        fracture_scores is not None and len(fracture_scores) > 0) else 0.8
    val  = validate_bone_model(mesh, bone_name, conf)

    # ── Validation panel ──────────────────────────────────────────────
    with st.expander("🔬 3D Model Validation", expanded=False):
        score_col, label_col = st.columns(2)
        score_col.metric("Validation Score", f"{val['score']:.0f} / 100")
        label_col.metric("Confidence Label", val["label"])

        c1, c2, c3 = st.columns(3)
        c1.metric("Watertight", "✅" if val["checks"].get("watertight") else "❌")
        c2.metric("Manifold",   "✅" if val["checks"].get("manifold")   else "⚠️")
        dims = val["checks"].get("dimensions", {})
        if dims:
            c1.metric("Length",  f"{dims.get('length_mm', '?')} mm")
            c2.metric("Width",   f"{dims.get('width_mm',  '?')} mm")
            c3.metric("Height",  f"{dims.get('height_mm', '?')} mm")
        if "aspect_ratio" in val["checks"]:
            c3.metric("Aspect Ratio", val["checks"]["aspect_ratio"])
        if "pca" in val["checks"]:
            st.caption(f"PCA shape signature: {val['checks']['pca']:.3f}")
        if val["issues"]:
            st.markdown("**Issues detected:**")
            for issue in val["issues"]:
                st.markdown(issue)

    # ── Normalise vertices ────────────────────────────────────────────
    v = mesh.vertices.copy()
    f = mesh.faces
    v = v - v.mean(axis=0)
    v = v / np.abs(v).max()

    # ── Fracture intensity per vertex ─────────────────────────────────
    intensity = _fracture_intensity(v, fracture_boxes, img_size)

    has_fracture = bool(intensity.max() > 0)

    # ── Build Plotly figure ───────────────────────────────────────────
    if has_fracture:
        colorscale = [
            [0.00, "#D4A574"],   # bone colour
            [0.30, "#E8C49A"],
            [0.70, "#FF6B35"],   # orange transition
            [1.00, "#FF1A1A"],   # fracture red
        ]
        colorbar_title = "Fracture Zone"
    else:
        # Uniform bone colour when no fracture detected
        colorscale = [[0.0, "#D4A574"], [1.0, "#C49A6C"]]
        colorbar_title = "Bone Density"

    mesh3d = go.Mesh3d(
        x=v[:, 0], y=v[:, 1], z=v[:, 2],
        i=f[:, 0], j=f[:, 1], k=f[:, 2],
        intensity=intensity,
        colorscale=colorscale,
        showscale=has_fracture,                                          # now plain Python bool
        colorbar=dict(title=colorbar_title, thickness=12) if has_fracture else None,
        opacity=0.95,
        lighting=dict(ambient=0.4, diffuse=0.8, specular=0.3,
                      roughness=0.5, fresnel=0.2),
        lightposition=dict(x=100, y=200, z=300),
        name=bone_name,
    )

    camera = dict(eye=dict(x=1.5, y=1.5, z=1.5))

    fig = go.Figure(data=[mesh3d])
    fig.update_layout(
        title=dict(
            text=f"🦴 {bone_name} — {'Fracture Zone Highlighted' if has_fracture else 'No Fracture Detected'}",
            font=dict(size=16),
        ),
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            camera=camera,
            bgcolor="rgba(10,10,20,0.95)",
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=40, b=0),
        height=520,
    )

    st.plotly_chart(fig, use_container_width=True)

    # Return both validation result AND normalised vertices so the caller
    # can pass them directly into run_visualization_evaluation()
    return val, v


# ══════════════════════════════════════════════════════════════════════════════
# ███  SECTION 5 — STREAMLIT APPLICATION
# ══════════════════════════════════════════════════════════════════════════════

def annotate_image(pil_img: Image.Image,
                   boxes: np.ndarray,
                   scores: np.ndarray) -> Image.Image:
    """Draw bounding boxes on the original image."""
    img_cv = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    for (x1, y1, x2, y2), score in zip(boxes.astype(int), scores):
        cv2.rectangle(img_cv, (x1, y1), (x2, y2), (0, 220, 80), 3)
        label = f"Fracture {score * 100:.1f}%"
        cv2.putText(img_cv, label, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 80), 2)
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))


def _severity_color(grade_text: str) -> str:
    return {"Mild": "🟡", "Moderate": "🟠", "Severe": "🔴"}.get(grade_text, "⚪")


def main():
    st.set_page_config(
        page_title="OrthoLens · Fracture Detection",
        page_icon="🦴",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Custom CSS ────────────────────────────────────────────────────
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'DM Serif Display', serif; }

    .header-band {
        background: linear-gradient(135deg, #0D1B2A 0%, #1B2A3B 60%, #0A1628 100%);
        padding: 2rem 2.5rem 1.5rem;
        border-radius: 14px;
        border: 1px solid rgba(100,200,255,0.12);
        margin-bottom: 2rem;
    }
    .header-band h1 { color: #E8F4FD; margin: 0; font-size: 2.2rem; }
    .header-band p  { color: #8FB3CC; margin: 0.3rem 0 0; font-size: 1rem; }

    .grade-card {
        background: #0D1B2A;
        border-radius: 12px;
        border: 1px solid rgba(100,200,255,0.15);
        padding: 1rem 1.4rem;
        margin: 0.6rem 0;
    }
    .metric-pill {
        display: inline-block;
        background: rgba(100,200,255,0.08);
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 0.85rem;
        color: #8FB3CC;
        margin: 2px 4px;
    }
    .fracture-row {
        border-left: 3px solid #FF6B35;
        background: rgba(255,107,53,0.06);
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.4rem 0;
    }
    .no-fracture-row {
        border-left: 3px solid #2ECC71;
        background: rgba(46,204,113,0.06);
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        margin: 0.4rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Header ────────────────────────────────────────────────────────
    st.markdown("""
    <div class="header-band">
        <h1>🦴 OrthoLens · Fracture Detection & 3D Visualization</h1>
        <p>AI-powered X-ray analysis — fracture localization, severity grading & anatomical 3D mapping</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar: settings ─────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️  Settings")
        conf_thresh = st.slider("Detection confidence threshold",
                                0.30, 0.90, 0.50, 0.05)
        show_3d = st.checkbox("Show 3D visualization", value=True)
        st.markdown("---")
        st.caption("Models expected at:\n"
                   "• `models/densenet_mura_best.pth`\n"
                   "• `models/retinanet_trained.pth`\n"
                   "• OBJ files in `bone_models/` and `models/`")

    # ── Session-state initialisation ──────────────────────────────────
    for key in ("dn_model", "rn_model", "last_result"):
        if key not in st.session_state:
            st.session_state[key] = None

    # ── Model loading ─────────────────────────────────────────────────
    col_load1, col_load2 = st.columns(2)
    with col_load1:
        if st.button("🔄  Load / Reload Models"):
            with st.spinner("Loading DenseNet …"):
                st.session_state.dn_model = load_densenet_model()
            with st.spinner("Loading RetinaNet …"):
                st.session_state.rn_model = load_retinanet_model()

    model_ready = (st.session_state.dn_model is not None and
                   st.session_state.rn_model is not None)

    if not model_ready:
        st.info("👆  Click **Load / Reload Models** to initialise the AI pipeline before uploading an X-ray.")

    # ── X-ray upload ──────────────────────────────────────────────────
    uploaded = st.file_uploader("📤  Upload X-ray image",
                                type=["png", "jpg", "jpeg"])

    if uploaded and model_ready:
        pil_img = Image.open(uploaded).convert("RGB")
        orig_size = pil_img.size   # (W, H)

        # Resize for model (keep aspect, cap at 800 px)
        model_img = pil_img.copy()
        model_img.thumbnail((800, 800), Image.Resampling.LANCZOS)

        col_img, col_results = st.columns([1, 1], gap="large")

        with col_img:
            st.image(pil_img, caption="Uploaded X-ray", use_container_width=True)

        with col_results:
            if st.button("🔍  Analyse X-Ray", type="primary"):
                with st.spinner("Running AI pipeline …"):

                    # ── DenseNet: body part ───────────────────────────
                    dn_tensor  = preprocess_for_densenet(pil_img)
                    body_part, frac_prob = run_densenet(
                        st.session_state.dn_model, dn_tensor)

                    # ── RetinaNet: fracture boxes ─────────────────────
                    rn_tensor       = preprocess_for_retinanet(model_img)
                    raw_boxes, scores = run_retinanet(
                        st.session_state.rn_model, rn_tensor, conf_thresh)

                    # Scale boxes back to original image coordinates
                    sx = orig_size[0] / model_img.size[0]
                    sy = orig_size[1] / model_img.size[1]
                    boxes = raw_boxes.copy()
                    boxes[:, [0, 2]] *= sx
                    boxes[:, [1, 3]] *= sy
                    boxes = boxes.astype(np.int32)

                    fracture_detected = len(boxes) > 0

                    # ── Severity grading ──────────────────────────────
                    overall_grade   = medical_grade(boxes, orig_size)
                    fracture_reports = get_fracture_reports(
                        boxes, orig_size, scores)

                    # ── Annotated image ───────────────────────────────
                    annotated = annotate_image(pil_img, boxes, scores) \
                        if fracture_detected else pil_img

                    st.session_state.last_result = {
                        "body_part":       body_part,
                        "frac_prob":       frac_prob,
                        "boxes":           boxes,
                        "scores":          scores,
                        "overall_grade":   overall_grade,
                        "reports":         fracture_reports,
                        "annotated":       annotated,
                        "orig_size":       orig_size,
                    }

        # ── Display results ───────────────────────────────────────────
        res = st.session_state.last_result
        if res:
            st.markdown("---")

            # ── Top-level summary ─────────────────────────────────────
            s1, s2, s3 = st.columns(3)
            s1.metric("Body Part",    res["body_part"])
            s2.metric("DenseNet Prob",f"{res['frac_prob']*100:.1f}%")
            s3.metric("Overall Grade", res["overall_grade"])

            # ── Annotated image ───────────────────────────────────────
            if res["boxes"] is not None and len(res["boxes"]) > 0:
                st.image(res["annotated"],
                         caption="Detected Fracture Regions",
                         use_container_width=True)

            # ── Per-fracture detail cards ─────────────────────────────
            st.subheader("📋  Fracture Details")

            if not res["reports"]:
                st.markdown("""
                <div class="no-fracture-row">
                    ✅ <strong>No fractures detected</strong> at the current confidence threshold.
                </div>""", unsafe_allow_html=True)
            else:
                for rpt in res["reports"]:
                    icon = _severity_color(rpt["Grade Text"])
                    with st.expander(
                        f"{icon} Fracture {rpt['Fracture Number']} — "
                        f"Grade {rpt['Grade']} ({rpt['Grade Text']})",
                        expanded=True
                    ):
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Displacement",    f"{rpt['Displacement (mm)']} mm")
                        c2.metric("Confidence",      f"{rpt['Detection Confidence (%)']}%")
                        c3.metric("Joint Involved",  rpt["Joint Involvement"])
                        c1.metric("Soft Tissue",     rpt["Soft Tissue Injury"])
                        c2.metric("Area Ratio",      f"{rpt['Fracture Area Ratio']*100:.2f}%")
                        c3.metric("Aspect Ratio",    rpt["Aspect Ratio"])
                        st.info(f"🩺  **Treatment:** {rpt['Treatment Suggestion']}")

            # ── 3D Visualization ──────────────────────────────────────
            if show_3d:
                st.markdown("---")
                st.subheader("🦴  3D Anatomical Visualization")

                body_part_key = res["body_part"]
                model_list    = BODY_PART_TO_MODELS.get(body_part_key, [])

                if not model_list:
                    st.info(
                        f"ℹ️  No 3D model available for **{body_part_key}** yet. "
                        f"Add the corresponding OBJ file to `bone_models/` to enable visualization."
                    )
                else:
                    label_options = [lbl for lbl, _ in model_list]
                    selected_label = label_options[0] if len(label_options) == 1 else \
                        st.selectbox(
                            f"Select bone ({body_part_key} region):",
                            label_options,
                            key="bone_selector"
                        )
                    selected_path = dict(model_list)[selected_label]

                    if os.path.exists(selected_path):
                        fracture_boxes_list = (
                            [r["Bounding Box"] for r in res["reports"]]
                            if res["reports"] else None
                        )
                        with st.spinner(f"Rendering {selected_label} …"):
                            render_out = render_bone_3d(
                                obj_path       = selected_path,
                                bone_name      = selected_label,
                                fracture_boxes = fracture_boxes_list,
                                img_size       = res["orig_size"],
                                fracture_scores= res["scores"],
                            )

                        # ── §4.4.1 Evaluation panel ───────────────────
                        if (render_out is not None
                                and fracture_boxes_list
                                and res["orig_size"]):
                            _val_result, norm_vertices = render_out
                            eval_results = run_visualization_evaluation(
                                fracture_boxes_list,
                                res["orig_size"],
                                norm_vertices,
                            )

                            with st.expander(
                                "📐 §4.4.1 — 3D Visualization Evaluation Metrics",
                                expanded=True
                            ):
                                st.caption(
                                    "Spatial accuracy metrics as defined in the project report §4.4.1. "
                                    "Each fracture bounding box is projected from 2-D X-ray pixel space "
                                    "into the normalised 3-D mesh coordinate space."
                                )

                                for ev in eval_results:
                                    st.markdown(
                                        f"**Fracture {ev['fracture_index']}**"
                                    )
                                    ec1, ec2, ec3 = st.columns(3)

                                    # Metric 1 — Mapping Error
                                    me_color = (
                                        "🟢" if ev["mapping_label"] == "Good"
                                        else "🟡" if ev["mapping_label"] == "Acceptable"
                                        else "🔴"
                                    )
                                    ec1.metric(
                                        "Mapping Error (mesh units)",
                                        f"{ev['mapping_error']:.4f}",
                                        help="Euclidean distance between the projected "
                                             "fracture centre and the nearest point on "
                                             "the bone mesh surface (§4.4.1 Metric 1)."
                                    )
                                    ec1.markdown(
                                        f"{me_color} **{ev['mapping_label']}**  "
                                        f"*(< 0.20 Good · < 0.45 Acceptable · ≥ 0.45 Poor)*"
                                    )

                                    # Metric 2 — Anatomical Alignment
                                    al_color = "🟢" if ev["aligned"] else "🔴"
                                    ec2.metric(
                                        "Anatomical Alignment",
                                        ev["alignment_label"],
                                        help="Checks that the projected fracture centroid "
                                             "lands inside the valid anatomical region of "
                                             "the bone model (§4.4.1 Metric 2)."
                                    )
                                    ec2.markdown(
                                        f"{al_color} Signed distance: "
                                        f"`{ev['signed_distance']:+.4f}` "
                                        f"*(positive = inside hull)*"
                                    )

                                    # Projected point coordinates
                                    pp = ev["projected_point"]
                                    ec3.metric(
                                        "Projected 3-D Point",
                                        f"({pp[0]:+.3f}, {pp[1]:+.3f}, {pp[2]:+.3f})",
                                        help="Normalised coordinate of the fracture "
                                             "centre after 2-D → 3-D projection."
                                    )
                                    np_ = ev["nearest_point"]
                                    ec3.caption(
                                        f"Nearest mesh vertex: "
                                        f"({np_[0]:+.3f}, {np_[1]:+.3f}, {np_[2]:+.3f})"
                                    )

                                    st.markdown("---")
                    else:
                        st.warning(f"OBJ file not found: `{selected_path}`")

    elif uploaded and not model_ready:
        st.warning("⚠️  Please load the models first using the button above.")


if __name__ == "__main__":
    main()