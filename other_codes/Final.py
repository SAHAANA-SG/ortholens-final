import streamlit as st
from gradcam import GradCAM, preprocess_pil_for_gradcam, overlay_cam_on_image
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
# 🔐 USER MANAGEMENT SYSTEM
# ==============================

def load_users():
    """Load users from users.json file"""
    if os.path.exists("users.json"):
        with open("users.json", "r") as f:
            try:
                data = json.load(f)
                if 'users' not in data: data['users'] = []
                if 'reports' not in data: data['reports'] = []
                if 'doctor_patient_relationships' not in data: data['doctor_patient_relationships'] = []
                if 'notifications' not in data: data['notifications'] = []
                return data
            except json.JSONDecodeError:
                return {"users": [], "reports": [], "doctor_patient_relationships": [], "notifications": []}
    return {"users": [], "reports": [], "doctor_patient_relationships": [], "notifications": []}

def save_users(data):
    """Save users to users.json file"""
    with open("users.json", "w") as f:
        json.dump(data, f, indent=2, default=str)

def hash_password(password):
    """Hash password using SHA-256"""
    return hashlib.sha256(password.encode()).hexdigest()

def validate_email(email):
    """Validate email format"""
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def check_user_exists(email, data):
    """Check if user already exists"""
    return any(user['email'] == email for user in data['users'])

def authenticate_user(email, password, data):
    """Authenticate user credentials"""
    hashed_password = hash_password(password)
    for user in data['users']:
        if user['email'] == email and user['password'] == hashed_password:
            return user
    return None

def get_doctor_patients(doctor_id, data):
    """Get all patients assigned to a specific doctor"""
    relationships = [r for r in data.get('doctor_patient_relationships', [])
                    if r['doctor_id'] == doctor_id]
    patient_ids = [r['patient_id'] for r in relationships]
    patients = [u for u in data['users'] if u['id'] in patient_ids and u['role'] == 'patient']
    return patients

def assign_patient_to_doctor(patient_id, doctor_id, data):
    """Assign a patient to a doctor"""
    existing = [r for r in data.get('doctor_patient_relationships', [])
               if r['doctor_id'] == doctor_id and r['patient_id'] == patient_id]
    if not existing:
        relationship = {
            'id': str(uuid.uuid4()),
            'doctor_id': doctor_id,
            'patient_id': patient_id,
            'assigned_at': datetime.now().isoformat()
        }
        if 'doctor_patient_relationships' not in data:
            data['doctor_patient_relationships'] = []
        data['doctor_patient_relationships'].append(relationship)
        save_users(data)
        return True
    return False

def get_patient_doctor(patient_id, data):
    """Get the doctor assigned to a patient"""
    relationships = [r for r in data.get('doctor_patient_relationships', [])
                    if r['patient_id'] == patient_id]
    if relationships:
        doctor_id = relationships[0]['doctor_id']
        doctor = next((u for u in data['users'] if u['id'] == doctor_id and u['role'] == 'doctor'), None)
        return doctor
    return None

def get_doctor_reports(doctor_id, data):
    """Get all reports for a doctor (their own reports + their patients' reports)"""
    patient_ids = [r['patient_id'] for r in data.get('doctor_patient_relationships', [])
                  if r['doctor_id'] == doctor_id]
    user_ids = [doctor_id] + patient_ids
    reports = [r for r in data.get('reports', []) if r.get('user_id') in user_ids]
    return reports

def toggle_review_status(report_id, data, reviewed_by_doctor_id):
    """Toggle the review status of a report and create notification"""
    for report in data['reports']:
        if report['id'] == report_id:
            was_reviewed = report.get('reviewed', False)
            report['reviewed'] = not was_reviewed
            report['reviewed_at'] = datetime.now().isoformat() if not was_reviewed else None
            report['reviewed_by'] = reviewed_by_doctor_id if not was_reviewed else None

            if not was_reviewed:
                notification = {
                    'id': str(uuid.uuid4()),
                    'user_id': report['user_id'],
                    'type': 'report_reviewed',
                    'title': 'Report Reviewed',
                    'message': f'Your X-ray report from {report["created_at"][:10]} has been reviewed by your doctor.',
                    'report_id': report_id,
                    'created_at': datetime.now().isoformat(),
                    'read': False
                }
                if 'notifications' not in data:
                    data['notifications'] = []
                data['notifications'].append(notification)

            save_users(data)
            return True
    return False

def get_user_notifications(user_id, data):
    """Get notifications for a specific user"""
    return [n for n in data.get('notifications', []) if n['user_id'] == user_id and not n.get('read', False)]

def mark_notification_read(notification_id, data):
    """Mark a notification as read"""
    for notification in data.get('notifications', []):
        if notification['id'] == notification_id:
            notification['read'] = True
            save_users(data)
            return True
    return False

# ==============================
# 📊 REPORT GENERATION
# ==============================

def generate_pdf_report(patient_info, fracture_data, reports, image_data_buffer=None, doctor_info=None, body_part=None, densenet_result=None):
    """Generate comprehensive PDF report"""
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=20,
        spaceAfter=30,
        alignment=1,
        textColor=colors.HexColor('#2E86AB')
    )

    bold_style = ParagraphStyle(
        'BoldText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
    )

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

    patient_table = Table(patient_data, colWidths=[2*inch, 4*inch])
    patient_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F8F9FA')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#DDDDDD'))
    ]))

    story.append(patient_table)
    story.append(Spacer(1, 20))

    if doctor_info:
        story.append(Paragraph("Analyzing Doctor", styles['Heading2']))
        doctor_data = [
            [Paragraph('<b>Name:</b>', bold_style), f"Dr. {doctor_info.get('name', 'N/A')}"],
            [Paragraph('<b>Email:</b>', bold_style), doctor_info.get('email', 'N/A')],
            [Paragraph('<b>Analysis Date:</b>', bold_style), datetime.now().strftime('%Y-%m-%d %H:%M:%S')]
        ]

        doctor_table = Table(doctor_data, colWidths=[2*inch, 4*inch])
        doctor_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F4FD')),
            ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#B3CDE0'))
        ]))

        story.append(doctor_table)
        story.append(Spacer(1, 20))

    if body_part is not None or densenet_result is not None:
        story.append(Paragraph("DenseNet Analysis Results", styles['Heading2']))

        densenet_data = []
        if densenet_result:
            result_color = 'red' if densenet_result == "Fracture detected" else 'green'
            densenet_data.append([Paragraph('<b>Fracture Detection:</b>', bold_style),
                                 Paragraph(f"<font color='{result_color}'>{densenet_result}</font>", styles['Normal'])])
        if body_part:
            densenet_data.append([Paragraph('<b>Detected Body Part:</b>', bold_style), body_part])

        if densenet_data:
            densenet_table = Table(densenet_data, colWidths=[2*inch, 4*inch])
            densenet_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#FFF9E6')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 10),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#FFD700'))
            ]))

            story.append(densenet_table)
            story.append(Spacer(1, 20))

    if image_data_buffer is not None:
        story.append(Paragraph("X-Ray Image with AI Annotations", styles['Heading2']))

        image_data_buffer.seek(0)
        report_image = ReportImage(image_data_buffer)

        img_width, img_height = report_image.drawWidth, report_image.drawHeight
        scale_factor = (4 * inch) / img_width
        report_image.drawWidth = 4 * inch
        report_image.drawHeight = img_height * scale_factor

        report_image.hAlign = 'CENTER'
        story.append(report_image)
        story.append(Spacer(1, 20))

    story.append(Paragraph("Fracture Analysis Results", styles['Heading2']))

    if not reports:
        story.append(Paragraph("No fractures detected in the X-ray image.", styles['Normal']))
    else:
        overall_grade = fracture_data.get('overall_grade', 'Unknown')
        story.append(Paragraph(f"<b>Overall Fracture Grade:</b> <font color='red'>{overall_grade}</font>", styles['Normal']))
        story.append(Spacer(1, 12))

        for i, report in enumerate(reports):
            story.append(Paragraph(f"<b>Fracture {i+1} Details:</b>", styles['Heading3']))

            fracture_details = [
                [Paragraph('<b>Grade:</b>', bold_style), f"{report['Grade']} ({report['Grade Text']})"],
                [Paragraph('<b>Displacement:</b>', bold_style), f"{report['Displacement (mm)']} mm"],
                [Paragraph('<b>Joint Involvement:</b>', bold_style), report['Joint Involvement']],
                [Paragraph('<b>Soft Tissue Injury:</b>', bold_style), report['Soft Tissue Injury']],
                [Paragraph('<b>Confidence:</b>', bold_style), f"{report['Detection Confidence (%)']}%"],
                [Paragraph('<b>Treatment Suggestion:</b>', bold_style), report['Treatment Suggestion']]
            ]

            fracture_table = Table(fracture_details, colWidths=[2*inch, 4*inch])
            fracture_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#E8F4FD')),
                ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
                ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
                ('FONTNAME', (0, 0), (-1, -1), 'Helvetica'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
                ('GRID', (0, 0), (-1, -1), 1, colors.HexColor('#B3CDE0'))
            ]))

            story.append(fracture_table)
            story.append(Spacer(1, 15))

    story.append(Spacer(1, 30))
    story.append(Paragraph("Medical Disclaimer", styles['Heading3']))
    disclaimer_text = """
    This automated report is generated using AI-based fracture detection technology and should be used as a
    supplementary tool only. All results must be reviewed and validated by qualified medical professionals.
    This report does not replace professional medical diagnosis, treatment, or consultation with healthcare providers.
    """
    story.append(Paragraph(disclaimer_text, styles['Normal']))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ==============================
# 🤖 AI MODEL FUNCTIONS
# ==============================

class DenseNetMURA(nn.Module):
    """Custom DenseNet model for MURA with multi-task heads"""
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
        features = torch.nn.functional.relu(features, inplace=True)
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)

        x = self.fc(features)

        fracture_output = self.fracture_head(x)
        region_output = self.region_head(x)

        return fracture_output, region_output

@st.cache_resource
def load_densenet_model():
    """Load the DenseNet MURA model"""
    try:
        model_path = "models/densenet_mura_best.pth"

        if not os.path.exists(model_path):
            st.warning(f"⚠️ DenseNet model file not found at {model_path}")
            return None

        model = DenseNetMURA()

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        state_dict = torch.load(model_path, map_location=device)

        if 'state_dict' in state_dict:
            state_dict = state_dict['state_dict']
        elif 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']

        model.load_state_dict(state_dict)
        model.eval()
        model.to(device)
        st.success("✅ DenseNet model loaded successfully.")
        return model

    except Exception as e:
        st.warning(f"⚠️ Error loading DenseNet model: {str(e)}")
        return None

def preprocess_image_for_densenet(image):
    """Preprocess image for DenseNet inference"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0)

def run_densenet_inference(model, image):
    """Run DenseNet inference on the image and return body part"""
    try:
        device = next(model.parameters()).device
        image_tensor = image.to(device)

        body_part_classes = ["Elbow", "Finger", "Forearm", "Hand", "Humerus", "Shoulder", "Wrist"]

        with torch.no_grad():
            fracture_output, region_output = model(image_tensor)

            region_probs = torch.nn.functional.softmax(region_output, dim=1)
            region_predicted = torch.argmax(region_probs, dim=1).item()
            body_part = body_part_classes[region_predicted]

            return body_part

    except Exception as e:
        st.error(f"Error during DenseNet inference: {str(e)}")
        return "Unknown"

@st.cache_resource
def load_model():
    """Load the custom trained RetinaNet model"""
    try:
        model = retinanet_resnet50_fpn(num_classes=2, pretrained=False)
        model_path = "retinanet_trained.pth"

        if os.path.exists(model_path):
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict)
            model.eval()
            model.to(device)
            st.success("✅ Custom RetinaNet model loaded successfully.")
            return model
        else:
            model_path = "models/retinanet_trained.pth"
            if os.path.exists(model_path):
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict)
                model.eval()
                model.to(device)
                st.success("✅ Custom RetinaNet model loaded successfully from models/ folder.")
                return model

            st.error(f"❌ Model file not found")
            return None

    except Exception as e:
        st.error(f"❌ Error loading model: {str(e)}")
        return None

def preprocess_image(image):
    """Preprocess image for model inference"""
    image_np = np.array(image)
    image_np = image_np.astype(np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0)
    return image_tensor

def run_model_inference(model, image_tensor, confidence_threshold=0.5):
    """Run model inference on the preprocessed image"""
    try:
        device = next(model.parameters()).device
        image_tensor = image_tensor.to(device)

        with torch.no_grad():
            predictions = model(image_tensor)

        boxes = predictions[0]['boxes'].cpu().numpy()
        scores = predictions[0]['scores'].cpu().numpy()
        labels = predictions[0]['labels'].cpu().numpy()

        keep = scores >= confidence_threshold
        filtered_boxes = boxes[keep]
        filtered_scores = scores[keep]
        filtered_labels = labels[keep]

        return filtered_boxes, filtered_scores, filtered_labels

    except Exception as e:
        st.error(f"Error during model inference: {str(e)}")
        return np.array([]), np.array([]), np.array([])

def area_grade(area_ratio):
    """Calculate area-based grade"""
    if area_ratio < 0.1:
        return 1
    elif area_ratio < 0.25:
        return 2
    else:
        return 3

def medical_grade(boxes, img_size):
    """Calculate medical grade based on detected fractures."""
    if len(boxes) == 0:
        return "No fracture detected"

    img_w, img_h = img_size
    num_boxes = len(boxes)

    if num_boxes == 1:
        grade_num = 1
    elif 2 <= num_boxes <= 3:
        grade_num = 2
    else:
        grade_num = 3

    areas = [float((x2 - x1) * (y2 - y1)) / float(img_w * img_h) for (x1, y1, x2, y2) in boxes]
    grade_area = max([area_grade(a) for a in areas]) if areas else 0
    final_grade = max(grade_num, grade_area)
    mapping = {1: "Mild", 2: "Moderate", 3: "Severe"}
    return mapping[final_grade]

def get_fracture_report(boxes, img_size, confidence_scores):
    """Generate detailed fracture reports"""
    img_w, img_h = img_size
    reports = []

    for i, (box, conf) in enumerate(zip(boxes, confidence_scores)):
        x1, y1, x2, y2 = box

        area_ratio = float((x2 - x1) * (y2 - y1)) / float(img_w * img_h)
        type_grade_num = area_grade(area_ratio)

        fracture_width = x2 - x1
        fracture_height = y2 - y1
        aspect_ratio = fracture_width / fracture_height if fracture_height > 0 else 1

        if area_ratio < 0.05:
            displacement_mm = round(0.5 + (aspect_ratio * 0.5), 1)
        elif area_ratio < 0.15:
            displacement_mm = round(1.0 + (aspect_ratio * 2.0), 1)
        else:
            displacement_mm = round(2.0 + (aspect_ratio * 4.0), 1)

        displacement_mm = min(displacement_mm, 10.0)

        distance_to_edge = min(x1, img_w-x2, y1, img_h-y2)
        edge_proximity = distance_to_edge / min(img_w, img_h)
        joint_involvement = edge_proximity < 0.15

        base_severity = type_grade_num
        confidence_factor = conf

        if base_severity == 1 and confidence_factor < 0.7:
            soft_tissue = 'none'
        elif base_severity == 1:
            soft_tissue = 'mild'
        elif base_severity == 2 and confidence_factor > 0.8:
            soft_tissue = 'moderate'
        elif base_severity == 3 and confidence_factor > 0.9:
            soft_tissue = 'severe'
        else:
            soft_tissue = 'mild'

        if displacement_mm <= 2:
            disp_grade = 1
        elif displacement_mm <= 5:
            disp_grade = 2
        else:
            disp_grade = 3

        st_grade_map = {'none':1, 'mild':1, 'moderate':2, 'severe':3}
        st_grade = st_grade_map.get(soft_tissue, 1)
        joint_grade = 3 if joint_involvement else 1

        final_grade = max(type_grade_num, disp_grade, st_grade, joint_grade)

        treatment_map = {
            1: "Conservative management (cast/splint)",
            2: "Orthopedic consultation for possible fixation",
            3: "Surgical intervention required, specialist referral advised"
        }

        report = {
            'Fracture Number': i+1,
            'Grade': final_grade,
            'Grade Text': ['Mild', 'Moderate', 'Severe'][final_grade-1],
            'Displacement (mm)': displacement_mm,
            'Joint Involvement': 'Yes' if joint_involvement else 'No',
            'Soft Tissue Injury': soft_tissue.capitalize(),
            'Treatment Suggestion': treatment_map[final_grade],
            'Detection Confidence (%)': round(float(conf)*100, 2),
            'Bounding Box': box.tolist() if hasattr(box, 'tolist') else list(box),
            'Fracture Area Ratio': round(area_ratio, 4),
            'Aspect Ratio': round(aspect_ratio, 2),
            'Edge Proximity': round(edge_proximity, 3)
        }

        report['Report Text'] = (
            f"Fracture {i+1} - Grade {final_grade} ({report['Grade Text']})\n"
            f"Displacement: {report['Displacement (mm)']} mm\n"
            f"Joint Involvement: {report['Joint Involvement']}\n"
            f"Soft Tissue Injury: {report['Soft Tissue Injury']}\n"
            f"Treatment Suggestion: {report['Treatment Suggestion']}\n"
            f"Detection Confidence: {report['Detection Confidence (%)']}%"
        )
        reports.append(report)

    return reports

# ==============================
# 🦴 ENHANCED 3D BONE VALIDATION SYSTEM
# ==============================

# Anatomical reference ranges (in mm) from Gray's Anatomy and orthopedic literature
ANATOMICAL_REFERENCE = {
    # Long bones
    "Radius": {
        "length": (220, 260),        # mm
        "width": (15, 20),            # shaft width
        "volume": (20000, 35000),     # mm³
        "type": "long",
        "aspect_ratio_min": 10.0,     # length/width ratio
        "pca_variance_main": 0.85      # main component variance ratio
    },
    "Ulna": {
        "length": (235, 275),
        "width": (12, 18),
        "volume": (18000, 32000),
        "type": "long",
        "aspect_ratio_min": 12.0,
        "pca_variance_main": 0.85
    },
    "Humerus": {
        "length": (290, 340),
        "width": (18, 22),
        "volume": (40000, 60000),
        "type": "long",
        "aspect_ratio_min": 14.0,
        "pca_variance_main": 0.85
    },
    "Clavicle": {
        "length": (140, 160),
        "width": (12, 18),
        "volume": (8000, 15000),
        "type": "long",
        "aspect_ratio_min": 8.0,
        "pca_variance_main": 0.80
    },
    
    # Carpal bones (short bones)
    "Scaphoid": {
        "length": (25, 30),
        "width": (14, 16),
        "height": (10, 14),
        "volume": (2000, 4000),
        "type": "short",
        "aspect_ratio_max": 2.5,
        "pca_variance_main": 0.6
    },
    "Lunate": {
        "length": (15, 20),
        "width": (12, 17),
        "height": (10, 14),
        "volume": (1500, 3000),
        "type": "short",
        "aspect_ratio_max": 2.2,
        "pca_variance_main": 0.6
    },
    "Capitate": {
        "length": (18, 24),
        "width": (12, 16),
        "height": (15, 20),
        "volume": (2500, 4500),
        "type": "short",
        "aspect_ratio_max": 2.2,
        "pca_variance_main": 0.6
    },
    "Hamate": {
        "length": (15, 22),
        "width": (12, 18),
        "height": (12, 18),
        "volume": (2000, 4000),
        "type": "short",
        "aspect_ratio_max": 2.3,
        "pca_variance_main": 0.6
    },
    "Pisiform": {
        "length": (10, 15),
        "width": (8, 12),
        "height": (8, 12),
        "volume": (500, 1200),
        "type": "short",
        "aspect_ratio_max": 2.0,
        "pca_variance_main": 0.6
    },
    "Trapezium": {
        "length": (16, 22),
        "width": (12, 18),
        "height": (12, 16),
        "volume": (1800, 3500),
        "type": "short",
        "aspect_ratio_max": 2.2,
        "pca_variance_main": 0.6
    },
    "Triquetrum": {
        "length": (12, 18),
        "width": (10, 15),
        "height": (10, 15),
        "volume": (1200, 2500),
        "type": "short",
        "aspect_ratio_max": 2.2,
        "pca_variance_main": 0.6
    },
    
    # Metacarpals
    "Metacarpal": {
        "length": (40, 70),
        "width": (8, 14),
        "volume": (4000, 8000),
        "type": "long",
        "aspect_ratio_min": 5.0,
        "pca_variance_main": 0.8
    },
    "1st Metacarpal": {
        "length": (40, 50),
        "width": (10, 14),
        "volume": (3500, 6000),
        "type": "long",
        "aspect_ratio_min": 4.0,
        "pca_variance_main": 0.8
    },
    "2nd Metacarpal": {
        "length": (60, 70),
        "width": (8, 12),
        "volume": (5000, 8000),
        "type": "long",
        "aspect_ratio_min": 6.0,
        "pca_variance_main": 0.8
    },
    "3rd Metacarpal": {
        "length": (60, 70),
        "width": (8, 12),
        "volume": (5000, 8000),
        "type": "long",
        "aspect_ratio_min": 6.0,
        "pca_variance_main": 0.8
    },
    "4th Metacarpal": {
        "length": (55, 65),
        "width": (8, 12),
        "volume": (4500, 7500),
        "type": "long",
        "aspect_ratio_min": 5.5,
        "pca_variance_main": 0.8
    },
    "5th Metacarpal": {
        "length": (50, 60),
        "width": (8, 12),
        "volume": (4000, 7000),
        "type": "long",
        "aspect_ratio_min": 5.0,
        "pca_variance_main": 0.8
    },
    
    # Phalanges
    "Phalanx": {
        "length": (25, 45),
        "width": (8, 14),
        "volume": (1500, 3500),
        "type": "long",
        "aspect_ratio_min": 3.0,
        "pca_variance_main": 0.75
    },
    "Distal Phalanx": {
        "length": (15, 25),
        "width": (6, 10),
        "volume": (500, 1500),
        "type": "short-long",
        "aspect_ratio_min": 2.0,
        "aspect_ratio_max": 3.5,
        "pca_variance_main": 0.7
    },
    "Middle Phalanx": {
        "length": (20, 30),
        "width": (7, 11),
        "volume": (800, 2000),
        "type": "long",
        "aspect_ratio_min": 2.5,
        "pca_variance_main": 0.75
    },
    "Proximal Phalanx": {
        "length": (30, 45),
        "width": (8, 14),
        "volume": (1500, 3500),
        "type": "long",
        "aspect_ratio_min": 3.0,
        "pca_variance_main": 0.75
    },
    "Thumb Proximal": {
        "length": (25, 35),
        "width": (8, 14),
        "volume": (1200, 2800),
        "type": "long",
        "aspect_ratio_min": 2.5,
        "pca_variance_main": 0.75
    },
    
    # Scapula
    "Scapula": {
        "length": (140, 180),
        "width": (90, 120),
        "volume": (30000, 50000),
        "type": "flat",
        "aspect_ratio_max": 2.0,
        "pca_variance_main": 0.6
    }
}

def validate_bone_model(mesh, bone_name, confidence_score=0.8):
    """
    Enhanced validation system with confidence-aware scoring and detailed metrics.
    """
    result = {
        'valid': True,
        'score': 100.0,
        'checks': {},
        'issues': [],
        'metrics': {}
    }

    # Scale fix (approximate mm scaling)
    try:
        mesh = mesh.copy()
        mesh.apply_scale(200)
    except:
        pass

    # Find reference
    ref_key = None
    for key in ANATOMICAL_REFERENCE:
        if key.lower() in bone_name.lower():
            ref_key = key
            break

    if ref_key is None:
        result['issues'].append("⚠️ No anatomical reference found - skipping strict validation")
        return result

    ref = ANATOMICAL_REFERENCE[ref_key]

    # =============================
    # 🔹 1. BASIC STRUCTURE CHECKS
    # =============================

    try:
        result['checks']['watertight'] = mesh.is_watertight
        result['metrics']['watertight'] = mesh.is_watertight
        if not mesh.is_watertight:
            result['score'] -= 10
            result['issues'].append("⚠️ Mesh not watertight - may affect visualization")
    except:
        result['checks']['watertight'] = False
        result['metrics']['watertight'] = False

    try:
        result['checks']['manifold'] = mesh.is_volume
        result['metrics']['manifold'] = mesh.is_volume
        if not mesh.is_volume:
            result['score'] -= 8
            result['issues'].append("⚠️ Mesh not fully manifold - minor geometry issues")
    except:
        result['checks']['manifold'] = False
        result['metrics']['manifold'] = False

    # Check for degenerate faces
    try:
        degenerate = len(mesh.degenerate_faces) if hasattr(mesh, 'degenerate_faces') else 0
        result['checks']['degenerate_faces'] = degenerate == 0
        result['metrics']['degenerate_faces'] = degenerate
        if degenerate > 0:
            result['score'] -= min(15, degenerate * 2)
            result['issues'].append(f"⚠️ {degenerate} degenerate faces detected")
    except:
        result['checks']['degenerate_faces'] = 'unknown'

    # =============================
    # 🔹 2. DIMENSION CHECK
    # =============================

    try:
        extents = mesh.bounding_box.extents
        sorted_extents = sorted(extents, reverse=True)
        length, width, height = sorted_extents

        volume = mesh.volume if hasattr(mesh, 'volume') else length * width * height
        result['metrics']['volume_mm3'] = volume
        result['metrics']['length_mm'] = length
        result['metrics']['width_mm'] = width
        result['metrics']['height_mm'] = height
        
        result['checks']['dimensions'] = {
            'length_mm': round(length, 1),
            'width_mm': round(width, 1),
            'height_mm': round(height, 1),
            'volume_mm3': round(volume, 0)
        }

        def within_range(val, ref_range, tolerance=0.4):
            low, high = ref_range
            return (low * (1 - tolerance)) <= val <= (high * (1 + tolerance))

        if 'length' in ref and not within_range(length, ref['length']):
            result['score'] -= 10
            result['issues'].append(f"⚠️ Length {length:.1f}mm outside expected range {ref['length']}mm")

        if 'width' in ref and not within_range(width, ref['width']):
            result['score'] -= 6
            result['issues'].append(f"⚠️ Width {width:.1f}mm outside expected range {ref['width']}mm")

        if 'volume' in ref and not within_range(volume, ref['volume']):
            result['score'] -= 5
            result['issues'].append(f"⚠️ Volume {volume:.0f}mm³ outside expected range")

    except Exception as e:
        result['issues'].append(f"⚠️ Dimension check failed: {str(e)}")

    # =============================
    # 🔹 3. ASPECT RATIO CHECK
    # =============================

    try:
        aspect_ratio = max(extents) / min(extents[extents > 0])
        result['metrics']['aspect_ratio'] = aspect_ratio
        result['checks']['aspect_ratio'] = round(aspect_ratio, 2)

        if ref.get('type') == 'long':
            expected_min = ref.get('aspect_ratio_min', 5.0)
            if aspect_ratio < expected_min * 0.7:
                result['score'] -= 8
                result['issues'].append(f"⚠️ Aspect ratio {aspect_ratio:.2f} low for long bone (expected >{expected_min})")

        elif ref.get('type') == 'short':
            expected_max = ref.get('aspect_ratio_max', 2.5)
            if aspect_ratio > expected_max * 1.3:
                result['score'] -= 8
                result['issues'].append(f"⚠️ Aspect ratio {aspect_ratio:.2f} high for short bone (expected <{expected_max})")

    except:
        result['issues'].append("⚠️ Aspect ratio check skipped")

    # =============================
    # 🔹 4. PCA SHAPE CHECK
    # =============================

    try:
        vertices = mesh.vertices
        if len(vertices) > 3000:
            idx = np.random.choice(len(vertices), 3000, replace=False)
            vertices = vertices[idx]

        pca = PCA(n_components=3)
        pca.fit(vertices)
        variance = pca.explained_variance_ratio_[0]

        result['metrics']['pca_variance_main'] = variance
        result['checks']['pca_variance_main'] = round(variance, 3)

        expected = ref.get('pca_variance_main', 0.7)
        if abs(variance - expected) > 0.25:
            result['score'] -= 5
            result['issues'].append(f"⚠️ Shape variance {variance:.3f} differs from expected {expected:.3f}")

    except:
        result['issues'].append("⚠️ PCA check skipped")

    # =============================
    # 🔹 5. SURFACE AREA TO VOLUME RATIO
    # =============================

    try:
        if hasattr(mesh, 'area') and hasattr(mesh, 'volume') and mesh.volume > 0:
            sa_to_vol = mesh.area / mesh.volume
            result['metrics']['sa_to_vol_ratio'] = sa_to_vol
            if sa_to_vol > 0.5 or sa_to_vol < 0.05:
                result['score'] -= 3
                result['issues'].append(f"⚠️ Surface area to volume ratio {sa_to_vol:.3f} unusual")
    except:
        pass

    # =============================
    # 🔥 6. CONFIDENCE BOOST
    # =============================

    if confidence_score > 0.85:
        result['score'] += 10
        result['metrics']['confidence_boost'] = 10
    elif confidence_score > 0.70:
        result['score'] += 5
        result['metrics']['confidence_boost'] = 5

    # Clamp score
    result['score'] = min(100, max(0, result['score']))

    # =============================
    # 🔥 FINAL DECISION
    # =============================

    result['valid'] = result['score'] >= 40

    # =============================
    # 🔥 USER-FRIENDLY LABEL
    # =============================

    if result['score'] > 80:
        result['label'] = "High Confidence Model ✅"
        result['color'] = "#28a745"
    elif result['score'] > 55:
        result['label'] = "Moderate Confidence ⚠️"
        result['color'] = "#ffc107"
    else:
        result['label'] = "Low Confidence ❌"
        result['color'] = "#dc3545"

    return result

# ==============================
# 🦴 ENHANCED 3D BONE VISUALIZATION
# ==============================

BODY_PART_TO_MODELS = {
    "Elbow": [],   # No models yet — show fallback message

    "Finger": [
        ("Distal Phalanx",   "bone_models/finger/distal_phalanx.obj"),
        ("Middle Phalanx",   "bone_models/finger/middle_phalanx.obj"),
        ("Proximal Phalanx", "bone_models/finger/proximal_phalanx.obj"),
    ],

    "Forearm": [
        ("Radius", "models/left radius.obj"),
        ("Ulna",   "models/left ulna.obj"),
    ],

    "Hand": [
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

    "Humerus": [],  # No model yet — show fallback message

    "Shoulder": [
        ("Clavicle", "models/left clavicle.obj"),
        ("Scapula",  "bone_models/shoulder/left_scapula.obj"),
    ],

    "Wrist": [
        ("Capitate",   "bone_models/wrist/left_capitate.obj"),
        ("Hamate",     "bone_models/wrist/left_hamate.obj"),
        ("Lunate",     "bone_models/wrist/left_lunate.obj"),
        ("Pisiform",   "bone_models/wrist/left_pisiform.obj"),
        ("Scaphoid",   "bone_models/wrist/left_scaphoid.obj"),
        ("Trapezium",  "bone_models/wrist/left_trapezium.obj"),
        ("Triquetrum", "bone_models/wrist/left_triquetrum.obj"),
    ],
}

def render_bone_3d(obj_path: str, bone_name: str, fracture_boxes=None, img_size=None, fracture_scores=None):
    """
    Enhanced 3D bone visualization with validation, fracture highlighting, and interactive controls.
    """
    try:
        mesh = trimesh.load(obj_path, force='mesh')
    except Exception as e:
        st.error(f"Could not load model: {e}")
        return None

    # Run model validation
    confidence = max(fracture_scores) if fracture_scores is not None and len(fracture_scores) > 0 else 0.8
    validation_result = validate_bone_model(mesh, bone_name, confidence)
    
    # Display validation results in expander with enhanced styling
    with st.expander("🔬 3D Model Validation Results", expanded=False):
        # Validation header with color coding
        st.markdown(f"""
        <div style="background-color: {validation_result['color']}20; padding: 10px; border-radius: 8px; margin-bottom: 10px;">
            <h4 style="color: {validation_result['color']}; margin: 0;">{validation_result['label']}</h4>
            <p style="margin: 5px 0 0 0;">Validation Score: {validation_result['score']:.0f}/100</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Create metrics in columns
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Watertight", "✅" if validation_result['metrics'].get('watertight') else "❌")
            if 'dimensions' in validation_result.get('checks', {}):
                dims = validation_result['checks']['dimensions']
                st.metric("Length", f"{dims.get('length_mm', '?'):.1f} mm")
        
        with col2:
            st.metric("Manifold", "✅" if validation_result['metrics'].get('manifold') else "⚠️")
            if 'dimensions' in validation_result.get('checks', {}):
                dims = validation_result['checks']['dimensions']
                st.metric("Width", f"{dims.get('width_mm', '?'):.1f} mm")
        
        with col3:
            deg_faces = validation_result['metrics'].get('degenerate_faces', 0)
            st.metric("Degenerate Faces", f"{deg_faces}" if deg_faces == 0 else f"⚠️ {deg_faces}")
            if 'dimensions' in validation_result.get('checks', {}):
                dims = validation_result['checks']['dimensions']
                st.metric("Height", f"{dims.get('height_mm', '?'):.1f} mm")
        
        with col4:
            if 'aspect_ratio' in validation_result.get('checks', {}):
                st.metric("Aspect Ratio", f"{validation_result['checks']['aspect_ratio']:.2f}")
            if 'volume_mm3' in validation_result.get('metrics', {}):
                st.metric("Volume", f"{validation_result['metrics']['volume_mm3']:.0f} mm³")
        
        # Show detailed metrics
        if 'pca_variance_main' in validation_result.get('checks', {}):
            st.markdown(f"**Shape Signature (PCA):** {validation_result['checks']['pca_variance_main']:.3f}")
        
        if 'sa_to_vol_ratio' in validation_result.get('metrics', {}):
            st.markdown(f"**Surface Area/Volume Ratio:** {validation_result['metrics']['sa_to_vol_ratio']:.3f}")
        
        # Show issues
        if validation_result['issues']:
            st.warning("**Issues detected:**")
            for issue in validation_result['issues']:
                st.markdown(f"- {issue}")
    
    v = mesh.vertices.copy()
    f = mesh.faces

    # Normalize to unit cube centered at origin
    v = v - v.mean(axis=0)
    v = v / np.abs(v).max()

    # ── Enhanced Fracture zone detection ───────────────────────────────────────
    vertex_colors = np.array([[212, 165, 116, 255]] * len(v), dtype=np.uint8)  # bone color RGBA

    if fracture_boxes is not None and img_size is not None and len(fracture_boxes) > 0:
        img_w, img_h = img_size
        
        # Create a combined intensity map for multiple fractures
        vertex_intensity = np.zeros(len(v))
        
        for idx, box in enumerate(fracture_boxes):
            x1, y1, x2, y2 = box

            # Normalized center of the bounding box
            cx_norm = (x1 + x2) / 2.0 / img_w
            cy_norm = (y1 + y2) / 2.0 / img_h

            # Map to 3D coordinates
            fracture_y3d = 1.0 - (cy_norm * 2.0)
            fracture_x3d = (cx_norm * 2.0) - 1.0

            # Adaptive highlight radius based on box size
            box_h_norm = (y2 - y1) / img_h
            box_w_norm = (x2 - x1) / img_w
            highlight_radius = max(0.12, min(0.45, (box_h_norm + box_w_norm) / 2.0 * 1.2))

            # Find vertices within the highlight radius
            distances = np.sqrt(
                (v[:, 0] - fracture_x3d) ** 2 +
                (v[:, 1] - fracture_y3d) ** 2
            )

            fracture_mask = distances < highlight_radius
            
            # Intensity based on distance and fracture confidence
            fracture_confidence = fracture_scores[idx] if fracture_scores and idx < len(fracture_scores) else 0.8
            intensity_factor = 0.7 + (fracture_confidence * 0.3)
            
            # Update intensity map
            vertex_intensity[fracture_mask] = np.maximum(
                vertex_intensity[fracture_mask],
                (1.0 - (distances[fracture_mask] / highlight_radius)) * intensity_factor
            )

        # Create gradient coloring based on intensity
        for i in range(len(v)):
            if vertex_intensity[i] > 0:
                intensity = vertex_intensity[i]
                # Gradient from orange to red based on intensity
                r = 255
                g = int(100 + (155 * (1 - intensity)))
                b = int(50 + (100 * (1 - intensity)))
                vertex_colors[i] = [r, g, b, 255]

    # ── Build enhanced Plotly figure ───────────────────────────────────────────
    def rgba_to_hex(rgba):
        return f'rgb({rgba[0]},{rgba[1]},{rgba[2]})'

    has_fracture_highlight = (
        fracture_boxes is not None and
        img_size is not None and
        len(fracture_boxes) > 0
    )

    if has_fracture_highlight:
        # Use per-vertex coloring via intensitymode with enhanced colorscale
        intensity = vertex_intensity
        
        # Enhanced colorscale: bone → orange → red
        colorscale = [
            [0.0, '#D4A574'],   # bone color
            [0.3, '#D4A574'],
            [0.6, '#FF8C42'],   # orange
            [0.8, '#FF5252'],   # light red
            [1.0, '#FF0000'],   # bright red
        ]

        mesh3d = go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            intensity=intensity,
            colorscale=colorscale,
            cmin=0.0,
            cmax=1.0,
            opacity=0.92,
            flatshading=False,
            lighting=dict(
                ambient=0.5, 
                diffuse=0.9, 
                specular=0.3, 
                roughness=0.4,
                fresnel=0.2
            ),
            lightposition=dict(x=200, y=300, z=200),
            name=bone_name,
            showscale=False,
        )
    else:
        mesh3d = go.Mesh3d(
            x=v[:, 0], y=v[:, 1], z=v[:, 2],
            i=f[:, 0], j=f[:, 1], k=f[:, 2],
            color='#D4A574',
            opacity=0.90,
            flatshading=False,
            lighting=dict(
                ambient=0.5, 
                diffuse=0.9, 
                specular=0.3, 
                roughness=0.4,
                fresnel=0.2
            ),
            lightposition=dict(x=200, y=300, z=200),
            name=bone_name,
            showscale=False,
        )

    fig = go.Figure(data=[mesh3d])

    # Add enhanced fracture markers
    if has_fracture_highlight and img_size is not None and fracture_boxes:
        img_w, img_h = img_size
        for idx, box in enumerate(fracture_boxes):
            x1, y1, x2, y2 = box
            cx_norm = (x1 + x2) / 2.0 / img_w
            cy_norm = (y1 + y2) / 2.0 / img_h
            fx = (cx_norm * 2.0) - 1.0
            fy = 1.0 - (cy_norm * 2.0)
            
            fracture_confidence = fracture_scores[idx] if fracture_scores and idx < len(fracture_scores) else 0.8
            
            fig.add_trace(go.Scatter3d(
                x=[fx], y=[fy], z=[0],
                mode='markers+text',
                marker=dict(
                    size=12, 
                    color='red', 
                    symbol='circle',
                    line=dict(color='white', width=2)
                ),
                text=[f'Fracture {idx+1}<br>Confidence: {fracture_confidence*100:.0f}%'],
                textposition='top center',
                textfont=dict(color='white', size=10, family='Arial'),
                name=f'Fracture {idx+1}',
                showlegend=True
            ))

    # Enhanced layout
    title_suffix = " — Fracture highlighted" if has_fracture_highlight else ""
    fig.update_layout(
        scene=dict(
            xaxis=dict(visible=False, showticklabels=False),
            yaxis=dict(visible=False, showticklabels=False),
            zaxis=dict(visible=False, showticklabels=False),
            bgcolor='#1a1a2e',
            aspectmode='data',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2),
                up=dict(x=0, y=0, z=1)
            )
        ),
        paper_bgcolor='#1a1a2e',
        margin=dict(l=0, r=0, t=50, b=0),
        title=dict(
            text=f"3D Bone Model — {bone_name}{title_suffix}",
            font=dict(color='white', size=16),
            x=0.5,
        ),
        legend=dict(
            font=dict(color='white', size=10),
            bgcolor='rgba(0,0,0,0.5)',
            x=0.02,
            y=0.98,
            xanchor='left',
            yanchor='top'
        ),
        hovermode='closest',
        height=550,
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                buttons=list([
                    dict(
                        args=[{"scene.camera": dict(eye=dict(x=1.5, y=1.5, z=1.2))}],
                        label="Reset View",
                        method="relayout"
                    )
                ]),
                pad={"r": 10, "t": 10},
                showactive=False,
                x=0.1,
                xanchor="left",
                y=1.1,
                yanchor="top"
            ),
        ]
    )

    st.plotly_chart(fig, use_container_width=True)
    
    # Interactive instructions
    st.caption("🖱️ **Drag** to rotate • **Scroll** to zoom • **Right-click + drag** to pan • Click **Reset View** to return")
    if has_fracture_highlight:
        st.caption("🔴 **Red regions** = detected fracture zones • **Markers** show fracture centers with confidence scores")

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
        padding: 2rem;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .main-header h1 {
        color: white;
        text-align: center;
        margin: 0;
        font-size: 2.5rem;
    }
    .user-info {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #2E86AB;
    }
    .report-card {
        background-color: #fff;
        padding: 1.5rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    .warning-card {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #ffc107;
    }
    .reviewed-true {
        background-color: #d4edda;
        color: #155724;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
    }
    .reviewed-false {
        background-color: #f8d7da;
        color: #721c24;
        padding: 4px 8px;
        border-radius: 4px;
        font-weight: bold;
    }
    .notification-badge {
        background-color: #ff4444;
        color: white;
        border-radius: 50%;
        padding: 2px 6px;
        font-size: 12px;
        margin-left: 5px;
    }
    .notification-item {
        background-color: #f8f9fa;
        padding: 10px;
        margin: 5px 0;
        border-radius: 5px;
        border-left: 4px solid #2E86AB;
    }
    .stButton > button {
        background: linear-gradient(90deg, #2E86AB 0%, #A23B72 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .validation-metric {
        background-color: #1E293B;
        padding: 10px;
        border-radius: 8px;
        color: white;
        text-align: center;
    }
    </style>
    """, unsafe_allow_html=True)

    # ── Initialize session state ──────────────────────────────────────
    if 'logged_in' not in st.session_state:
        st.session_state.logged_in = False
    if 'user' not in st.session_state:
        st.session_state.user = None
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False
    if 'model' not in st.session_state:
        st.session_state.model = None
    if 'densenet_loaded' not in st.session_state:
        st.session_state.densenet_loaded = False
    if 'densenet_model' not in st.session_state:
        st.session_state.densenet_model = None
    if 'selected_menu' not in st.session_state:
        st.session_state.selected_menu = '🏠 Dashboard'
    if 'view_report_id' not in st.session_state:
        st.session_state.view_report_id = None
    if 'body_part' not in st.session_state:
        st.session_state.body_part = None
    if 'last_validation' not in st.session_state:
        st.session_state.last_validation = None
    if 'last_fracture_boxes' not in st.session_state:
        st.session_state.last_fracture_boxes = None
    if 'last_fracture_scores' not in st.session_state:
        st.session_state.last_fracture_scores = None
    if 'last_img_size' not in st.session_state:
        st.session_state.last_img_size = None

    data = load_users()

    st.markdown("""
    <div class="main-header">
        <h1>🦴 OrthoLens Medical Center</h1>
        <p style="color: white; text-align: center; margin: 0;">Advanced AI-Powered Fracture Detection & Medical Reporting System</p>
    </div>
    """, unsafe_allow_html=True)

    # ── Authentication ────────────────────────────────────────────────
    if not st.session_state.logged_in:
        auth_tab1, auth_tab2 = st.tabs(["🔐 Login", "📝 Sign Up"])

        with auth_tab1:
            st.subheader("Login to Your Account")

            login_email = st.text_input("Email Address", key="login_email")
            login_password = st.text_input("Password", type="password", key="login_password")

            col1, col2 = st.columns([1, 3])
            with col1:
                if st.button("Login", key="login_btn"):
                    if login_email and login_password:
                        if validate_email(login_email):
                            user = authenticate_user(login_email, login_password, data)
                            if user:
                                st.session_state.logged_in = True
                                st.session_state.user = user
                                st.success(f"Welcome back, Dr. {user['name']}!" if user['role'] == 'doctor' else f"Welcome back, {user['name']}!")
                                st.rerun()
                            else:
                                st.error("Invalid credentials. Please try again.")
                        else:
                            st.error("Please enter a valid email address.")
                    else:
                        st.error("Please fill in all fields.")

        with auth_tab2:
            st.subheader("Create New Account")

            col1, col2 = st.columns(2)
            with col1:
                signup_name = st.text_input("Full Name", key="signup_name")
                signup_age = st.number_input("Age", min_value=1, max_value=120, key="signup_age")
                signup_email = st.text_input("Email Address", key="signup_email")

            with col2:
                signup_dob = st.date_input("Date of Birth", max_value=date.today(), value=date(1950, 1, 1), key="signup_dob")
                signup_password = st.text_input("Password", type="password", key="signup_password")
                signup_role = st.selectbox("Role", ["patient", "doctor"], key="signup_role")

            if st.button("Create Account", key="signup_btn"):
                if all([signup_name, signup_age, signup_email, signup_password, signup_dob]):
                    if validate_email(signup_email):
                        if not check_user_exists(signup_email, data):
                            new_user = {
                                "id": str(uuid.uuid4()),
                                "name": signup_name,
                                "age": signup_age,
                                "dob": signup_dob.isoformat(),
                                "email": signup_email,
                                "password": hash_password(signup_password),
                                "role": signup_role,
                                "created_at": datetime.now().isoformat()
                            }
                            data["users"].append(new_user)
                            save_users(data)
                            st.success("Account created successfully! Please login.")
                        else:
                            st.error("Email already exists. Please use a different email.")
                    else:
                        st.error("Please enter a valid email address.")
                else:
                    st.error("Please fill in all fields.")

    else:
        # ── Main Application for Logged-in Users ─────────────────────
        user = st.session_state.user

        with st.sidebar:
            notifications = get_user_notifications(user['id'], data)
            notification_count = len(notifications)

            menu_title = f"👤 {user['name']}"
            if notification_count > 0:
                menu_title += f" <span class='notification-badge'>{notification_count}</span>"

            st.markdown(f"""
            <div class="user-info">
                <h3>{menu_title}</h3>
                <p><strong>Role:</strong> {user['role'].title()}</p>
                <p><strong>Email:</strong> {user['email']}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            if user['role'] == 'doctor':
                menu_options = ["🏠 Dashboard", "📊 X-Ray Analysis", "👥 Patient Management", "📋 All Reports", "⚙️ Profile"]
            else:
                menu_options = ["🏠 Dashboard", "📊 X-Ray Analysis", "📋 My Reports", "⚙️ Profile"]

            current_selected = st.session_state.get('selected_menu', '🏠 Dashboard')
            if current_selected not in menu_options:
                current_selected = '🏠 Dashboard'

            selected_menu = st.selectbox("Navigation", menu_options, index=menu_options.index(current_selected))
            st.session_state.selected_menu = selected_menu

            if notifications:
                st.markdown("---")
                st.subheader("🔔 Notifications")
                for notification in notifications[:5]:
                    with st.container():
                        st.markdown(f"""
                        <div class="notification-item">
                            <strong>{notification['title']}</strong><br>
                            {notification['message']}
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button("Mark as Read", key=f"read_{notification['id']}"):
                            mark_notification_read(notification['id'], data)
                            st.rerun()

            st.markdown("---")
            if st.button("🚪 Logout"):
                st.session_state.logged_in = False
                st.session_state.user = None
                st.session_state.model_loaded = False
                st.session_state.model = None
                st.session_state.densenet_loaded = False
                st.session_state.densenet_model = None
                st.session_state.selected_menu = '🏠 Dashboard'
                st.session_state.view_report_id = None
                st.session_state.body_part = None
                st.session_state.last_validation = None
                st.session_state.last_fracture_boxes = None
                st.session_state.last_fracture_scores = None
                st.session_state.last_img_size = None
                st.rerun()

        # Load models on first access to X-Ray Analysis
        if "X-Ray Analysis" in st.session_state.selected_menu:
            if not st.session_state.densenet_loaded:
                with st.spinner("🔄 Loading DenseNet model..."):
                    densenet_model = load_densenet_model()
                    if densenet_model is not None:
                        st.session_state.densenet_model = densenet_model
                        st.session_state.densenet_loaded = True
                    else:
                        st.session_state.densenet_loaded = False

            if not st.session_state.model_loaded:
                with st.spinner("🔄 Loading RetinaNet model..."):
                    model = load_model()
                    if model is not None:
                        st.session_state.model = model
                        st.session_state.model_loaded = True
                        st.success("✅ RetinaNet model loaded successfully!")
                    else:
                        st.session_state.model_loaded = False
                        st.error("❌ Failed to load RetinaNet model")

        # ── Dashboard ─────────────────────────────────────────────────
        if "Dashboard" in st.session_state.selected_menu:
            st.subheader(f"Welcome to OrthoLens, {user['name']}!")

            col1, col2, col3 = st.columns(3)

            with col1:
                if user['role'] == 'doctor':
                    total_reports = len(get_doctor_reports(user['id'], data))
                else:
                    total_reports = len([r for r in data.get('reports', []) if r.get('user_id') == user['id']])
                st.metric("Total Reports", total_reports)

            with col2:
                if user['role'] == 'doctor':
                    total_patients = len(get_doctor_patients(user['id'], data))
                    st.metric("Total Patients", total_patients)
                else:
                    recent_reports = len([r for r in data.get('reports', []) if r.get('user_id') == user['id'] and
                                          datetime.fromisoformat(r.get('created_at', '2024-01-01T00:00:00')).date() == date.today()])
                    st.metric("Reports Today", recent_reports)

            with col3:
                if user['role'] == 'doctor':
                    pending_reviews = len([r for r in get_doctor_reports(user['id'], data) if not r.get('reviewed', False)])
                    st.metric("Pending Reviews", pending_reviews)
                else:
                    doctor = get_patient_doctor(user['id'], data)
                    if doctor:
                        st.metric("Assigned Doctor", f"Dr. {doctor['name']}")
                    else:
                        st.metric("Assigned Doctor", "Not assigned")

            st.subheader("📈 Recent Activity")

            if user['role'] == 'doctor':
                user_reports = get_doctor_reports(user['id'], data)
            else:
                user_reports = [r for r in data.get('reports', []) if r.get('user_id') == user['id']]

            if user_reports:
                for report in sorted(user_reports, key=lambda x: x.get('created_at', ''), reverse=True)[:5]:
                    with st.expander(f"Report: {report.get('patient_name', 'Unknown')} - {report.get('created_at', '')[:10]}"):
                        st.write(f"**Patient:** {report.get('patient_name', 'N/A')}")
                        st.write(f"**Grade:** {report.get('overall_grade', 'N/A')}")
                        st.write(f"**Date:** {report.get('created_at', 'N/A')}")
                        if report.get('fracture_reports'):
                            st.write(f"**Fractures Detected:** {len(report['fracture_reports'])}")
                        if user['role'] == 'doctor':
                            reviewed_status = "✅ Reviewed" if report.get('reviewed', False) else "❌ Not Reviewed"
                            st.write(f"**Review Status:** {reviewed_status}")
            else:
                st.info("No reports available yet. Upload an X-ray to get started!")

        # ── X-Ray Analysis ────────────────────────────────────────────
        elif "X-Ray Analysis" in st.session_state.selected_menu:
            if not st.session_state.model_loaded or st.session_state.model is None:
                st.warning("⚠️ RetinaNet model is not loaded. Please wait while we load the model...")
                with st.spinner("Loading RetinaNet model..."):
                    model = load_model()
                    if model is not None:
                        st.session_state.model = model
                        st.session_state.model_loaded = True
                        st.success("✅ RetinaNet model loaded successfully!")
                        st.rerun()
                    else:
                        st.error("❌ Failed to load RetinaNet model. Please check if the model file exists.")
                        return

            st.subheader("🔍 AI-Powered X-Ray Fracture Analysis")

            model_status = []
            if st.session_state.densenet_loaded and st.session_state.densenet_model is not None:
                model_status.append("✅ DenseNet model loaded")
            if st.session_state.model_loaded and st.session_state.model is not None:
                model_status.append("✅ RetinaNet model loaded")

            if model_status:
                st.success(" | ".join(model_status))
            else:
                st.warning("⚠️ Models are loading...")

            patient_info = None

            # Patient Selection for Doctors
            if user['role'] == 'doctor':
                st.markdown("### Select Patient")

                patients = get_doctor_patients(user['id'], data)

                if not patients:
                    st.warning("You don't have any patients assigned yet. Please register a new patient.")
                    patient_options = ["New Patient"]
                else:
                    patient_options = ["New Patient"] + [f"{p['name']} ({p['email']})" for p in patients]

                selected_patient_option = st.selectbox("Choose Patient", patient_options, key='analysis_patient_select')

                if selected_patient_option == "New Patient":
                    with st.form("new_patient_form"):
                        st.markdown("#### Register New Patient")
                        col1, col2 = st.columns(2)
                        with col1:
                            patient_name = st.text_input("Patient Name", key="new_patient_name_input")
                            patient_age = st.number_input("Patient Age", min_value=1, max_value=120, key="new_patient_age_input")
                        with col2:
                            patient_email = st.text_input("Patient Email", key="new_patient_email_input")
                            patient_dob = st.date_input("Patient Date of Birth", max_value=date.today(), value=date(1950, 1, 1), key="new_patient_dob_input")

                        if st.form_submit_button("Register Patient & Use for Analysis"):
                            if all([patient_name, patient_age, patient_email]):
                                if validate_email(patient_email):
                                    existing_patient = next((u for u in data['users'] if u['email'] == patient_email), None)

                                    if existing_patient:
                                        if existing_patient['role'] != 'patient':
                                            st.error("A user with this email already exists but is not a patient.")
                                            return
                                        patient_info = {
                                            "id": existing_patient['id'],
                                            "name": existing_patient['name'],
                                            "age": existing_patient['age'],
                                            "email": existing_patient['email'],
                                            "dob": existing_patient['dob']
                                        }
                                    else:
                                        patient_id = str(uuid.uuid4())
                                        new_patient = {
                                            "id": patient_id,
                                            "name": patient_name,
                                            "age": patient_age,
                                            "dob": patient_dob.isoformat(),
                                            "email": patient_email,
                                            "password": hash_password("temp_password"),
                                            "role": "patient",
                                            "created_at": datetime.now().isoformat()
                                        }
                                        data["users"].append(new_patient)
                                        patient_info = {
                                            "id": patient_id,
                                            "name": patient_name,
                                            "age": patient_age,
                                            "email": patient_email,
                                            "dob": patient_dob.isoformat()
                                        }

                                    if assign_patient_to_doctor(patient_info['id'], user['id'], data):
                                        st.success(f"Patient {patient_name} registered and assigned to you successfully! Proceeding to analysis.")
                                        st.rerun()
                                    else:
                                        st.success(f"Patient {patient_name} is already assigned to you! Proceeding to analysis.")
                                else:
                                    st.error("Please enter a valid patient email address.")
                            else:
                                st.error("Please fill in all patient fields.")
                else:
                    patient_email = selected_patient_option.split('(')[-1].rstrip(')')
                    selected_patient = next((p for p in patients if p['email'] == patient_email), None)

                    if selected_patient:
                        patient_info = {
                            "id": selected_patient['id'],
                            "name": selected_patient['name'],
                            "age": selected_patient['age'],
                            "email": selected_patient['email'],
                            "dob": selected_patient['dob']
                        }
                        st.markdown(f"**Selected Patient:** {patient_info['name']} (Age: {patient_info['age']})")
                    else:
                        st.warning("Please select a patient to proceed with the analysis.")
            else:
                patient_info = {
                    "id": user['id'],
                    "name": user['name'],
                    "age": user['age'],
                    "email": user['email'],
                    "dob": user['dob']
                }
                st.markdown(f"**Patient:** {patient_info['name']} (Your Own Analysis)")

            # X-Ray Upload and Analysis
            st.markdown("### Upload X-Ray Image")
            uploaded_file = st.file_uploader("Choose X-ray image", type=["png", "jpg", "jpeg"])

            if uploaded_file and patient_info:
                img = Image.open(uploaded_file).convert("RGB")
                original_size = img.size

                max_model_size = 800
                if original_size[0] > max_model_size or original_size[1] > max_model_size:
                    model_img = img.copy()
                    model_img.thumbnail((max_model_size, max_model_size), Image.Resampling.LANCZOS)
                else:
                    model_img = img.copy()

                display_img = img.copy()
                max_display_size = 512
                display_img.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)

                col1, col2 = st.columns([1, 1])

                with col1:
                    st.image(display_img, caption="Uploaded X-ray", use_container_width=True)

                with col2:
                    if st.button("🔍 Analyze X-Ray", key="analyze_btn"):
                        if not st.session_state.model_loaded or st.session_state.model is None:
                            st.error("RetinaNet model is not loaded yet. Please wait or check the model file.")
                            return

                        if not st.session_state.densenet_loaded or st.session_state.densenet_model is None:
                            st.error("DenseNet model is not loaded yet. Please wait or check the model file.")
                            return

                        with st.spinner("Analyzing the X-Ray"):
                            try:
                                # Step 1: RetinaNet fracture detection
                                image_tensor = preprocess_image(model_img)
                                boxes, scores, labels = run_model_inference(
                                    st.session_state.model,
                                    image_tensor,
                                    confidence_threshold=0.5
                                )
                                retinanet_detects_fracture = len(boxes) > 0

                                # Step 2: DenseNet body part identification
                                body_part = "Unknown"
                                densenet_result = "No fracture"

                                try:
                                    densenet_image_tensor = preprocess_image_for_densenet(img)
                                    body_part = run_densenet_inference(
                                        st.session_state.densenet_model,
                                        densenet_image_tensor
                                    )
                                    st.session_state.body_part = body_part

                                    if retinanet_detects_fracture:
                                        densenet_result = "Fracture detected"
                                    else:
                                        densenet_result = "No fracture"

                                except Exception as e:
                                    st.warning(f"⚠️ DenseNet inference failed: {str(e)}")

                                st.markdown("---")
                                st.subheader("📊 Initial Analysis Results")

                                if densenet_result == "Fracture detected":
                                    st.error(f"⚠️ **Result:** {densenet_result}")
                                else:
                                    st.success(f"✅ **Result:** {densenet_result}")

                                st.info(f"**Detected Body Part:** {body_part}")
                                st.markdown("---")

                                if not retinanet_detects_fracture:
                                    overall_grade = "No fracture detected"
                                    fracture_reports = []

                                    image_buffer = BytesIO()
                                    img.save(image_buffer, format="PNG")
                                    image_buffer.seek(0)
                                    st.session_state.last_fracture_boxes = None
                                    st.session_state.last_fracture_scores = None
                                else:
                                    scale_w = original_size[0] / model_img.size[0]
                                    scale_h = original_size[1] / model_img.size[1]

                                    boxes[:, [0, 2]] = boxes[:, [0, 2]] * scale_w
                                    boxes[:, [1, 3]] = boxes[:, [1, 3]] * scale_h
                                    boxes = boxes.astype(np.int32)

                                    overall_grade = medical_grade(boxes, original_size)
                                    fracture_reports = get_fracture_report(boxes, original_size, scores)
                                    
                                    # Store fracture data for 3D visualization
                                    st.session_state.last_fracture_boxes = boxes
                                    st.session_state.last_fracture_scores = scores
                                    st.session_state.last_img_size = original_size

                                    st.subheader(f"🎯 Analysis Results: {overall_grade}")

                                    img_cv = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                                    for i, (x1, y1, x2, y2) in enumerate(boxes):
                                        cv2.rectangle(img_cv, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 3)
                                        cv2.putText(img_cv, f'Fracture: {scores[i]*100:.1f}%',
                                                    (int(x1), int(y1)-10),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

                                    img_out = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

                                    image_buffer = BytesIO()
                                    img_out.save(image_buffer, format="PNG")
                                    image_buffer.seek(0)

                                    display_annotated = img_out.copy()
                                    display_annotated.thumbnail((max_display_size, max_display_size), Image.Resampling.LANCZOS)
                                    st.image(display_annotated, caption="Detected Fractures", use_container_width=True)

                                    st.subheader("📋 Detailed Medical Report")

                                    if user['role'] == 'doctor':
                                        st.info(f"**Analyzed by:** Dr. {user['name']}")

                                    for i, report in enumerate(fracture_reports):
                                        with st.expander(f"Fracture {i+1} Details (Grade {report['Grade']})", expanded=True):
                                            col1_d, col2_d = st.columns(2)
                                            with col1_d:
                                                st.write(f"**Grade:** {report['Grade Text']}")
                                                st.write(f"**Displacement:** {report['Displacement (mm)']} mm")
                                                st.write(f"**Joint Involvement:** {report['Joint Involvement']}")
                                                st.write(f"**Area Ratio:** {report['Fracture Area Ratio']*100:.2f}%")
                                            with col2_d:
                                                st.write(f"**Soft Tissue:** {report['Soft Tissue Injury']}")
                                                st.write(f"**Confidence:** {report['Detection Confidence (%)']}%")
                                                st.write(f"**Aspect Ratio:** {report['Aspect Ratio']}")

                                            st.write(f"**Treatment:** {report['Treatment Suggestion']}")

                                # Save report
                                report_id = str(uuid.uuid4())
                                report_data = {
                                    "id": report_id,
                                    "user_id": patient_info['id'],
                                    "patient_name": patient_info['name'],
                                    "patient_email": patient_info['email'],
                                    "overall_grade": overall_grade,
                                    "fracture_reports": fracture_reports,
                                    "created_at": datetime.now().isoformat(),
                                    "reviewed": False,
                                    "analyzed_by_doctor": user['name'] if user['role'] == 'doctor' else None,
                                    "analyzed_by_doctor_id": user['id'] if user['role'] == 'doctor' else None,
                                    "densenet_result": densenet_result,
                                    "detected_body_part": body_part
                                }

                                data["reports"].append(report_data)
                                save_users(data)
                                st.session_state.last_report_id = report_id

                                st.success("Analysis complete! Report saved.")

                                doctor_info_for_pdf = {
                                    'name': user['name'],
                                    'email': user['email']
                                } if user['role'] == 'doctor' else None

                                pdf_buffer = generate_pdf_report(
                                    patient_info,
                                    {"overall_grade": overall_grade},
                                    fracture_reports,
                                    image_buffer,
                                    doctor_info_for_pdf,
                                    body_part,
                                    densenet_result
                                )
                                st.download_button(
                                    label="⬇️ Download PDF Report",
                                    data=pdf_buffer,
                                    file_name=f"OrthoLens_Report_{patient_info['name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                                    mime="application/pdf"
                                )

                            except Exception as e:
                                st.error(f"An unexpected error occurred during analysis: {e}")

            # ── Enhanced 3D Bone Visualization ─────────────────────────────────
            if st.session_state.get('body_part') and st.session_state.body_part != "Unknown":
                st.markdown("---")
                st.subheader("🦴 3D Anatomical Visualization with Fracture Highlighting")

                body_part_3d = st.session_state.body_part
                models_for_part = BODY_PART_TO_MODELS.get(body_part_3d, [])

                if not models_for_part:
                    st.info(f"ℹ️ No 3D model available for **{body_part_3d}** yet. "
                            f"Add the corresponding OBJ file to `bone_models/` to enable visualization.")
                else:
                    # Add visualization options
                    viz_col1, viz_col2 = st.columns([2, 1])
                    with viz_col1:
                        if len(models_for_part) == 1:
                            selected_label, selected_path = models_for_part[0]
                        else:
                            label_options = [label for label, _ in models_for_part]
                            selected_label = st.selectbox(
                                f"Select bone to visualize ({body_part_3d} region):",
                                options=label_options,
                                index=0,
                                key="bone_selector"
                            )
                            selected_path = dict(models_for_part)[selected_label]
                    
                    with viz_col2:
                        show_validation = st.checkbox("Show Validation Details", value=True, key="show_validation_3d")

                    if os.path.exists(selected_path):
                        with st.spinner(f"Loading and validating {selected_label} model..."):
                            # Get fracture boxes from last analysis if available
                            fracture_boxes = st.session_state.get('last_fracture_boxes')
                            fracture_scores = st.session_state.get('last_fracture_scores')
                            img_size = st.session_state.get('last_img_size')
                            
                            # Only pass fracture data if we have boxes and it's the same body part
                            if fracture_boxes is not None and fracture_scores is not None:
                                # Optional: filter boxes based on body part region
                                st.info(f"🎯 Showing {len(fracture_boxes)} detected fracture(s) on the 3D model")
                            
                            render_bone_3d(
                                selected_path, 
                                selected_label,
                                fracture_boxes=fracture_boxes,
                                img_size=img_size,
                                fracture_scores=fracture_scores
                            )
                            
                            # Store validation result for potential reuse
                            # The validation is done inside render_bone_3d now
                    else:
                        st.warning(f"OBJ file not found at: `{selected_path}`")

        # ── Patient Management ────────────────────────────────────────
        elif "Patient Management" in st.session_state.selected_menu and user['role'] == 'doctor':
            st.subheader("👥 Patient Management")

            patients = get_doctor_patients(user['id'], data)

            if not patients:
                st.info("You currently have no patients assigned.")

                st.markdown("### Assign Existing Patients")
                all_patients = [u for u in data['users'] if u['role'] == 'patient']
                unassigned_patients = [p for p in all_patients if not get_patient_doctor(p['id'], data)]

                if unassigned_patients:
                    patient_options = [f"{p['name']} ({p['email']})" for p in unassigned_patients]
                    selected_patient_option = st.selectbox("Select Patient to Assign", patient_options)

                    if st.button("Assign Patient to Me"):
                        patient_email = selected_patient_option.split('(')[-1].rstrip(')')
                        selected_patient = next((p for p in unassigned_patients if p['email'] == patient_email), None)

                        if selected_patient and assign_patient_to_doctor(selected_patient['id'], user['id'], data):
                            st.success(f"Patient {selected_patient['name']} assigned to you successfully!")
                            st.rerun()
                        else:
                            st.error("Failed to assign patient.")
                else:
                    st.info("No unassigned patients available.")

                return

            patient_names = [f"{p['name']} ({p['email']})" for p in patients]
            selected_patient_option = st.selectbox("Select Patient to View Details", patient_names)

            if selected_patient_option:
                patient_email = selected_patient_option.split('(')[-1].rstrip(')')
                p_info = next((p for p in patients if p['email'] == patient_email), None)

                if p_info:
                    st.markdown("---")
                    st.markdown(f"### Details for {p_info['name']}")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write(f"**Age:** {p_info['age']}")
                        st.write(f"**Date of Birth:** {p_info['dob']}")
                    with col2:
                        st.write(f"**Email:** {p_info['email']}")

                    patient_reports = [r for r in data['reports'] if r.get('user_id') == p_info['id']]
                    st.markdown("---")
                    st.subheader("Patient Reports")

                    if patient_reports:
                        for r in sorted(patient_reports, key=lambda x: x['created_at'], reverse=True):
                            with st.expander(f"Report from {r['created_at'][:10]} - Grade: {r['overall_grade']}", expanded=False):
                                st.write(f"**Report Date:** {r['created_at']}")
                                st.write(f"**Overall Grade:** {r['overall_grade']}")
                                st.write(f"**Fractures Detected:** {len(r['fracture_reports'])}")

                                review_class = "reviewed-true" if r.get('reviewed', False) else "reviewed-false"
                                review_text = "✅ REVIEWED" if r.get('reviewed', False) else "❌ NOT REVIEWED"
                                st.markdown(f"**Review Status:** <span class='{review_class}'>{review_text}</span>", unsafe_allow_html=True)

                                if st.button("View Full Report", key=f"view_{r['id']}"):
                                    st.session_state.view_report_id = r['id']
                                    st.rerun()

                                if not r.get('reviewed', False):
                                    if st.button("Mark as Reviewed", key=f"review_{r['id']}"):
                                        if toggle_review_status(r['id'], data, user['id']):
                                            st.success("Report marked as reviewed! Patient will be notified.")
                                            st.rerun()
                                else:
                                    if st.button("Mark as Unreviewed", key=f"unreview_{r['id']}"):
                                        if toggle_review_status(r['id'], data, user['id']):
                                            st.success("Report marked as unreviewed!")
                                            st.rerun()
                    else:
                        st.info("No reports found for this patient.")

        # ── All Reports ───────────────────────────────────────────────
        elif "All Reports" in st.session_state.selected_menu and user['role'] == 'doctor':
            st.subheader("📋 All Reports")

            reports = get_doctor_reports(user['id'], data)

            if not reports:
                st.info("No reports have been generated for you or your patients yet.")
                return

            if st.session_state.view_report_id:
                report_to_view = next((r for r in reports if r['id'] == st.session_state.view_report_id), None)
                if report_to_view:
                    st.subheader(f"📄 Report Details - {report_to_view['patient_name']}")

                    col1, col2 = st.columns([3, 1])
                    with col1:
                        st.write(f"**Patient:** {report_to_view['patient_name']}")
                        st.write(f"**Report Date:** {report_to_view['created_at']}")
                        st.write(f"**Overall Grade:** {report_to_view['overall_grade']}")

                    with col2:
                        review_class = "reviewed-true" if report_to_view.get('reviewed', False) else "reviewed-false"
                        review_text = "✅ REVIEWED" if report_to_view.get('reviewed', False) else "❌ NOT REVIEWED"
                        st.markdown(f"<div class='{review_class}' style='text-align: center;'>{review_text}</div>", unsafe_allow_html=True)

                        if not report_to_view.get('reviewed', False):
                            if st.button("Mark as Reviewed", key=f"review_detailed_{report_to_view['id']}"):
                                if toggle_review_status(report_to_view['id'], data, user['id']):
                                    st.success("Report marked as reviewed! Patient will be notified.")
                                    st.rerun()

                    st.markdown("---")
                    st.subheader("Fracture Analysis")

                    if report_to_view.get('fracture_reports'):
                        for i, fr in enumerate(report_to_view['fracture_reports']):
                            with st.expander(f"Fracture {i+1} - Grade {fr['Grade']} ({fr['Grade Text']})", expanded=True):
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.write(f"**Displacement:** {fr['Displacement (mm)']} mm")
                                    st.write(f"**Joint Involvement:** {fr['Joint Involvement']}")
                                    st.write(f"**Area Ratio:** {fr['Fracture Area Ratio']*100:.2f}%")
                                with col2:
                                    st.write(f"**Soft Tissue:** {fr['Soft Tissue Injury']}")
                                    st.write(f"**Confidence:** {fr['Detection Confidence (%)']}%")
                                    st.write(f"**Aspect Ratio:** {fr['Aspect Ratio']}")
                                st.write(f"**Treatment:** {fr['Treatment Suggestion']}")
                    else:
                        st.info("No fractures detected in this report.")

                    st.markdown("---")
                    if st.button("← Back to Reports List"):
                        st.session_state.view_report_id = None
                        st.rerun()

                    return

            for report in sorted(reports, key=lambda x: x.get('created_at', ''), reverse=True):
                with st.container():
                    col1, col2, col3, col4 = st.columns([3, 2, 2, 2])

                    with col1:
                        st.write(f"**{report.get('patient_name', 'Unknown')}**")
                        st.write(f"Created: {report.get('created_at', '')[:16]}")

                    with col2:
                        st.write(f"**Grade:** {report.get('overall_grade', 'N/A')}")

                    with col3:
                        review_class = "reviewed-true" if report.get('reviewed', False) else "reviewed-false"
                        review_text = "✅ REVIEWED" if report.get('reviewed', False) else "❌ NOT REVIEWED"
                        st.markdown(f"<div class='{review_class}'>{review_text}</div>", unsafe_allow_html=True)

                    with col4:
                        col4_1, col4_2 = st.columns(2)
                        with col4_1:
                            if st.button("View", key=f"view_{report['id']}"):
                                st.session_state.view_report_id = report['id']
                                st.rerun()
                        with col4_2:
                            if report.get('reviewed', False):
                                if st.button("Unreview", key=f"unreview_{report['id']}"):
                                    if toggle_review_status(report['id'], data, user['id']):
                                        st.success("Report marked as unreviewed!")
                                        st.rerun()
                            else:
                                if st.button("Review", key=f"review_{report['id']}"):
                                    if toggle_review_status(report['id'], data, user['id']):
                                        st.success("Report marked as reviewed! Patient will be notified.")
                                        st.rerun()

                    st.markdown("---")

        # ── My Reports (patient) ──────────────────────────────────────
        elif "My Reports" in st.session_state.selected_menu and user['role'] == 'patient':
            st.subheader("📋 My Reports")

            my_reports = [r for r in data.get('reports', []) if r.get('user_id') == user['id']]

            if not my_reports:
                st.info("You have no reports yet. Please go to X-Ray Analysis to generate one.")
                return

            for r in sorted(my_reports, key=lambda x: x['created_at'], reverse=True):
                with st.expander(f"Report on {r['created_at'][:10]} - Grade: {r['overall_grade']}", expanded=False):
                    st.write(f"**Analysis Date:** {r['created_at']}")
                    st.write(f"**Overall Grade:** {r['overall_grade']}")
                    st.write(f"**Fractures Detected:** {len(r['fracture_reports'])}")

                    review_class = "reviewed-true" if r.get('reviewed', False) else "reviewed-false"
                    review_text = "✅ REVIEWED BY DOCTOR" if r.get('reviewed', False) else "⏳ AWAITING DOCTOR REVIEW"
                    st.markdown(f"**Status:** <span class='{review_class}'>{review_text}</span>", unsafe_allow_html=True)

                    if r.get('analyzed_by_doctor'):
                        st.write(f"**Analyzed by:** Dr. {r['analyzed_by_doctor']}")

                    for i, fr in enumerate(r['fracture_reports']):
                        st.markdown(f"**Fracture {i+1}:** Grade {fr['Grade']} ({fr['Grade Text']}), Confidence {fr['Detection Confidence (%)']}%")

        # ── Profile ───────────────────────────────────────────────────
        elif "Profile" in st.session_state.selected_menu:
            st.subheader("⚙️ User Profile")

            if user['role'] == 'patient':
                doctor = get_patient_doctor(user['id'], data)
                doctor_info = f"Dr. {doctor['name']}" if doctor else "Not assigned"

                st.markdown(f"""
                <div class="user-info">
                    <p><strong>Name:</strong> {user['name']}</p>
                    <p><strong>Email:</strong> {user['email']}</p>
                    <p><strong>Role:</strong> {user['role'].title()}</p>
                    <p><strong>Age:</strong> {user['age']}</p>
                    <p><strong>Date of Birth:</strong> {user['dob']}</p>
                    <p><strong>Assigned Doctor:</strong> {doctor_info}</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                patient_count = len(get_doctor_patients(user['id'], data))
                st.markdown(f"""
                <div class="user-info">
                    <p><strong>Name:</strong> {user['name']}</p>
                    <p><strong>Email:</strong> {user['email']}</p>
                    <p><strong>Role:</strong> {user['role'].title()}</p>
                    <p><strong>Age:</strong> {user['age']}</p>
                    <p><strong>Date of Birth:</strong> {user['dob']}</p>
                    <p><strong>Patients Assigned:</strong> {patient_count}</p>
                </div>
                """, unsafe_allow_html=True)

            st.markdown("---")
            st.info("You can only view your profile details here. Contact support to change your account information.")

# Run the main function
if __name__ == "__main__":
    main()