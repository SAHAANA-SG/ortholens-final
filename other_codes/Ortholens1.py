import streamlit as st
from PIL import Image, ImageDraw, ImageFont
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

# ==============================
# 🎨 UI & CONFIGURATION
# ==============================

def setup_page_style():
    st.markdown("""
    <style>
    /* Main Layout */
    .main { background-color: #f4f6f9; }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #2E86AB 0%, #1F4F78 100%);
        padding: 2rem;
        border-radius: 15px;
        margin-bottom: 2rem;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
        color: white;
        text-align: center;
    }
    
    /* Cards */
    .metric-card {
        background-color: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
        border-left: 5px solid #2E86AB;
        transition: transform 0.2s;
    }
    .metric-card:hover { transform: translateY(-5px); }
    
    /* Status Badges */
    .status-reviewed {
        background-color: #e3fcef;
        color: #006644;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .status-pending {
        background-color: #fff8e6;
        color: #b76e00;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #2E86AB;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.6rem 1.2rem;
        font-weight: 500;
    }
    .stButton > button:hover { background-color: #1F4F78; }
    
    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #ffffff; }
    
    /* Alerts */
    .notification-box {
        background-color: #fff;
        border: 1px solid #e1e4e8;
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 0.5rem;
        border-left: 4px solid #ff4757;
    }
    </style>
    """, unsafe_allow_html=True)

# ==============================
# 🔐 USER MANAGEMENT SYSTEM
# ==============================

def load_users():
    """Load users from users.json file"""
    if os.path.exists("users.json"):
        with open("users.json", "r") as f:
            try:
                data = json.load(f)
                # Ensure all keys exist
                keys = ['users', 'reports', 'doctor_patient_relationships', 'notifications']
                for k in keys:
                    if k not in data: data[k] = []
                return data
            except json.JSONDecodeError:
                pass
    return {"users": [], "reports": [], "doctor_patient_relationships": [], "notifications": []}

def save_users(data):
    """Save users to users.json file"""
    with open("users.json", "w") as f:
        json.dump(data, f, indent=2, default=str)

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

def validate_email(email):
    pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$'
    return re.match(pattern, email) is not None

def check_user_exists(email, data):
    return any(user['email'] == email for user in data['users'])

def authenticate_user(email, password, data):
    hashed_password = hash_password(password)
    for user in data['users']:
        if user['email'] == email and user['password'] == hashed_password:
            return user
    return None

def get_doctor_patients(doctor_id, data):
    relationships = [r for r in data.get('doctor_patient_relationships', []) if r['doctor_id'] == doctor_id]
    patient_ids = [r['patient_id'] for r in relationships]
    return [u for u in data['users'] if u['id'] in patient_ids and u['role'] == 'patient']

def assign_patient_to_doctor(patient_id, doctor_id, data):
    existing = [r for r in data.get('doctor_patient_relationships', []) 
               if r['doctor_id'] == doctor_id and r['patient_id'] == patient_id]
    if not existing:
        relationship = {
            'id': str(uuid.uuid4()),
            'doctor_id': doctor_id,
            'patient_id': patient_id,
            'assigned_at': datetime.now().isoformat()
        }
        data['doctor_patient_relationships'].append(relationship)
        save_users(data)
        return True
    return False

def get_patient_doctor(patient_id, data):
    relationships = [r for r in data.get('doctor_patient_relationships', []) if r['patient_id'] == patient_id]
    if relationships:
        doctor_id = relationships[0]['doctor_id']
        return next((u for u in data['users'] if u['id'] == doctor_id), None)
    return None

def save_new_report(report_data, data):
    if 'reports' not in data:
        data['reports'] = []
    data['reports'].append(report_data)
    save_users(data)

def get_user_notifications(user_id, data):
    return [n for n in data.get('notifications', []) if n['user_id'] == user_id and not n.get('read', False)]

def mark_notification_read(notification_id, data):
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
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=50, leftMargin=50, topMargin=50, bottomMargin=50)
    
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('CustomTitle', parent=styles['Heading1'], fontSize=24, spaceAfter=30, alignment=1, textColor=colors.HexColor('#2E86AB'))
    bold_style = ParagraphStyle('BoldText', parent=styles['Normal'], fontName='Helvetica-Bold', fontSize=10)
    
    story = []
    
    # Header
    story.append(Paragraph("🦴 OrthoLens Medical Analysis", title_style))
    story.append(Spacer(1, 10))
    
    # Info Tables
    p_data = [[Paragraph('<b>Patient Name:</b>', bold_style), patient_info.get('name', 'N/A')],
              [Paragraph('<b>Age/Sex:</b>', bold_style), f"{patient_info.get('age', 'N/A')} / {patient_info.get('sex', 'N/A')}"],
              [Paragraph('<b>Report Date:</b>', bold_style), datetime.now().strftime('%Y-%m-%d %H:%M')]]
    
    t_style = TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#F0F7FB')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey),
        ('PADDING', (0, 0), (-1, -1), 6),
    ])
    
    story.append(Table(p_data, colWidths=[2*inch, 4*inch], style=t_style))
    story.append(Spacer(1, 20))
    
    if doctor_info:
        d_data = [[Paragraph('<b>Ref. Doctor:</b>', bold_style), f"Dr. {doctor_info.get('name', 'N/A')}"],
                  [Paragraph('<b>Email:</b>', bold_style), doctor_info.get('email', 'N/A')]]
        story.append(Table(d_data, colWidths=[2*inch, 4*inch], style=t_style))
        story.append(Spacer(1, 20))

    # Image
    if image_data_buffer:
        story.append(Paragraph("Radiological Findings", styles['Heading2']))
        image_data_buffer.seek(0)
        img = ReportImage(image_data_buffer)
        # Aspect ratio preservation
        im_w, im_h = img.drawWidth, img.drawHeight
        available_width = 6 * inch
        scale = available_width / im_w
        img.drawWidth = available_width
        img.drawHeight = im_h * scale
        story.append(img)
        story.append(Spacer(1, 15))

    # AI Findings
    story.append(Paragraph("AI Analysis Summary", styles['Heading2']))
    
    ai_summary = []
    if body_part: ai_summary.append([Paragraph('<b>Region:</b>', bold_style), body_part])
    if densenet_result: ai_summary.append([Paragraph('<b>Binary Detection:</b>', bold_style), densenet_result])
    overall = fracture_data.get('overall_grade', 'N/A')
    ai_summary.append([Paragraph('<b>Overall Severity:</b>', bold_style), Paragraph(f"<font color='red'>{overall}</font>", styles['Normal'])])
    
    story.append(Table(ai_summary, colWidths=[2*inch, 4*inch], style=t_style))
    story.append(Spacer(1, 15))

    # Detailed Findings
    if reports:
        story.append(Paragraph("Detected Abnormalities", styles['Heading3']))
        for idx, r in enumerate(reports):
            detail_data = [
                ['Finding #', str(idx + 1)],
                ['Confidence', f"{r['Detection Confidence (%)']}%"],
                ['Grade', f"{r['Grade']} ({r['Grade Text']})"],
                ['Suggestion', Paragraph(r['Treatment Suggestion'], styles['Normal'])]
            ]
            t = Table(detail_data, colWidths=[2*inch, 4*inch], style=TableStyle([
                ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
                ('BACKGROUND', (0,0), (0,-1), colors.whitesmoke)
            ]))
            story.append(t)
            story.append(Spacer(1, 10))
    else:
        story.append(Paragraph("No significant fractures detected by the AI model.", styles['Normal']))

    # Disclaimer
    story.append(Spacer(1, 40))
    disclaimer = Paragraph("<b>DISCLAIMER:</b> This report is AI-generated and intended as a supplementary diagnostic aid. It must be verified by a certified radiologist.", 
                           ParagraphStyle('Disclaimer', parent=styles['Normal'], fontSize=8, textColor=colors.grey))
    story.append(disclaimer)
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# ==============================
# 🤖 AI MODEL FUNCTIONS
# ==============================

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
        f = self.features(x)
        f = torch.nn.functional.relu(f, inplace=True)
        f = torch.nn.functional.adaptive_avg_pool2d(f, (1, 1)).flatten(1)
        x = self.fc(f)
        return self.fracture_head(x), self.region_head(x)

@st.cache_resource
def load_models():
    """Load both models efficiently"""
    models = {}
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # RetinaNet
    try:
        retina = retinanet_resnet50_fpn(num_classes=2, pretrained=False)
        path = "models/retinanet_trained.pth" 
        # Mock loading for demo if file missing - Remove this in production
        if os.path.exists(path):
            retina.load_state_dict(torch.load(path, map_location=device))
        retina.eval().to(device)
        models['retina'] = retina
    except Exception as e:
        st.error(f"RetinaNet Load Error: {e}")
        models['retina'] = None

    # DenseNet
    try:
        dense = DenseNetMURA()
        path = "models/densenet_mura_best.pth"
        if os.path.exists(path):
            state = torch.load(path, map_location=device)
            dense.load_state_dict(state['state_dict'] if 'state_dict' in state else state)
        dense.eval().to(device)
        models['dense'] = dense
    except Exception as e:
        st.warning(f"DenseNet Load Error: {e}")
        models['dense'] = None
        
    return models

def draw_annotations(image, boxes, labels, scores, threshold=0.5):
    """Draw professional bounding boxes on the image"""
    img_np = np.array(image)
    
    # Ensure RGB
    if len(img_np.shape) == 2:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_GRAY2RGB)
    elif img_np.shape[2] == 4:
        img_np = cv2.cvtColor(img_np, cv2.COLOR_RGBA2RGB)
        
    display_img = img_np.copy()
    
    for box, score in zip(boxes, scores):
        if score >= threshold:
            x1, y1, x2, y2 = map(int, box)
            
            # Color based on confidence
            color = (0, 255, 0) if score > 0.8 else (255, 165, 0)
            
            # Draw Box
            cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 3)
            
            # Draw Label Background
            label_text = f"Fracture: {score:.2f}"
            (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            cv2.rectangle(display_img, (x1, y1 - 20), (x1 + w, y1), color, -1)
            
            # Draw Text
            cv2.putText(display_img, label_text, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
            
    return Image.fromarray(display_img)

# Helper for logic (reused from original code)
def area_grade(area_ratio):
    if area_ratio < 0.1: return 1
    elif area_ratio < 0.25: return 2
    return 3

def get_analysis_results(boxes, img_size, scores):
    img_w, img_h = img_size
    reports = []
    overall_severity = 0
    
    for i, (box, conf) in enumerate(zip(boxes, scores)):
        x1, y1, x2, y2 = box
        area_ratio = ((x2-x1)*(y2-y1)) / (img_w*img_h)
        grade = area_grade(area_ratio)
        overall_severity = max(overall_severity, grade)
        
        # Simplified logic for demo
        reports.append({
            'Fracture Number': i+1,
            'Grade': grade,
            'Grade Text': ['Mild', 'Moderate', 'Severe'][grade-1],
            'Detection Confidence (%)': round(float(conf)*100, 1),
            'Treatment Suggestion': "Surgical Consult" if grade == 3 else "Cast/Splint",
            'Bounding Box': box.tolist()
        })
        
    return reports, ['Mild', 'Moderate', 'Severe'][max(0, overall_severity-1)] if overall_severity > 0 else "None"

# ==============================
# 🏥 MAIN APPLICATION
# ==============================

def main():
    st.set_page_config(page_title="OrthoLens AI", page_icon="🦴", layout="wide")
    setup_page_style()
    
    # State Init
    if 'user' not in st.session_state: st.session_state.user = None
    
    data = load_users()
    
    # ---------------- LOGIN SCREEN ----------------
    if not st.session_state.user:
        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("## 🦴 OrthoLens Medical")
            st.markdown("### AI-Powered Fracture Detection System")
            st.info("Please log in to access the medical dashboard.")
            
        with col2:
            tab1, tab2 = st.tabs(["Login", "Register"])
            with tab1:
                email = st.text_input("Email")
                pwd = st.text_input("Password", type="password")
                if st.button("Login", use_container_width=True):
                    user = authenticate_user(email, pwd, data)
                    if user:
                        st.session_state.user = user
                        st.rerun()
                    else:
                        st.error("Invalid credentials")
            
            with tab2:
                new_name = st.text_input("Full Name")
                new_email = st.text_input("Email Address")
                new_pwd = st.text_input("Create Password", type="password")
                new_role = st.selectbox("Role", ["patient", "doctor"])
                new_age = st.number_input("Age", 1, 100)
                
                if st.button("Create Account", use_container_width=True):
                    if check_user_exists(new_email, data):
                        st.error("Email exists")
                    else:
                        new_user = {
                            "id": str(uuid.uuid4()),
                            "name": new_name,
                            "email": new_email,
                            "password": hash_password(new_pwd),
                            "role": new_role,
                            "age": new_age,
                            "created_at": datetime.now().isoformat()
                        }
                        data['users'].append(new_user)
                        save_users(data)
                        st.success("Account created! Please login.")

    # ---------------- LOGGED IN DASHBOARD ----------------
    else:
        user = st.session_state.user
        models = load_models()
        
        # --- SIDEBAR ---
        with st.sidebar:
            st.image("https://img.icons8.com/color/96/x-ray.png", width=60)
            st.markdown(f"### Dr. {user['name']}" if user['role'] == 'doctor' else f"### {user['name']}")
            st.caption(user['email'])
            st.divider()
            
            menu_options = []
            if user['role'] == 'doctor':
                menu_options = ["Dashboard", "New Analysis", "My Patients", "Logout"]
            else:
                menu_options = ["My Reports", "Notifications", "Logout"]
                
            selected = st.radio("Navigation", menu_options, label_visibility="collapsed")
            
            if selected == "Logout":
                st.session_state.user = None
                st.rerun()

        # --- HEADER ---
        st.markdown(f"""
        <div class="main-header">
            <h1>OrthoLens Dashboard</h1>
            <p>Current Session: {datetime.now().strftime('%B %d, %Y')}</p>
        </div>
        """, unsafe_allow_html=True)

        # ---------------- DOCTOR VIEWS ----------------
        if user['role'] == 'doctor':
            
            if selected == "Dashboard":
                st.subheader("📊 Overview")
                patients = get_doctor_patients(user['id'], data)
                reports = [r for r in data.get('reports', []) if r.get('doctor_id') == user['id']]
                
                c1, c2, c3 = st.columns(3)
                with c1: 
                    st.markdown(f"<div class='metric-card'><h3>{len(patients)}</h3><p>Assigned Patients</p></div>", unsafe_allow_html=True)
                with c2:
                    st.markdown(f"<div class='metric-card'><h3>{len(reports)}</h3><p>Total Analyses</p></div>", unsafe_allow_html=True)
                with c3:
                    pending = sum(1 for r in reports if not r.get('reviewed'))
                    st.markdown(f"<div class='metric-card'><h3>{pending}</h3><p>Pending Reviews</p></div>", unsafe_allow_html=True)
                
                st.subheader("Recent Activity")
                if reports:
                    # Show last 5 reports
                    for r in reports[-5:][::-1]:
                        with st.expander(f"{r['created_at'][:10]} - {r['patient_name']}"):
                            st.write(f"**Finding:** {r.get('overall_grade', 'N/A')}")
                            st.write(f"**Body Part:** {r.get('body_part', 'Unknown')}")

            elif selected == "New Analysis":
                st.subheader("🧬 New X-Ray Analysis")
                
                # 1. Select Patient
                patients = get_doctor_patients(user['id'], data)
                patient_map = {p['name']: p for p in patients}
                selected_patient_name = st.selectbox("Select Patient", list(patient_map.keys()))
                
                # 2. Upload
                uploaded_file = st.file_uploader("Upload X-Ray Image", type=['png', 'jpg', 'jpeg'])
                
                if uploaded_file and selected_patient_name:
                    image = Image.open(uploaded_file).convert("RGB")
                    st.image(image, caption="Original Image", width=400)
                    
                    if st.button("Run AI Diagnosis", type="primary"):
                        with st.spinner("Analyzing Image Structures..."):
                            
                            # Preprocessing
                            img_tensor = transforms.ToTensor()(image).unsqueeze(0)
                            if torch.cuda.is_available(): img_tensor = img_tensor.cuda()
                            
                            # Inference: RetinaNet (Fractures)
                            model = models['retina']
                            if model:
                                with torch.no_grad():
                                    preds = model(img_tensor)
                                    
                                boxes = preds[0]['boxes'].cpu().numpy()
                                scores = preds[0]['scores'].cpu().numpy()
                                
                                # Filter
                                threshold = 0.5
                                keep = scores >= threshold
                                final_boxes = boxes[keep]
                                final_scores = scores[keep]
                            else:
                                final_boxes, final_scores = [], []

                            # Inference: DenseNet (Body Part)
                            densenet = models['dense']
                            body_part_res = "Unknown"
                            binary_res = "N/A"
                            
                            if densenet:
                                d_input = transforms.Compose([
                                    transforms.Resize((224, 224)),
                                    transforms.ToTensor(),
                                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
                                ])(image).unsqueeze(0)
                                if torch.cuda.is_available(): d_input = d_input.cuda()
                                
                                frac_out, reg_out = densenet(d_input)
                                regions = ["Elbow", "Finger", "Forearm", "Hand", "Humerus", "Shoulder", "Wrist"]
                                body_part_res = regions[torch.argmax(reg_out).item()]
                                binary_res = "Fracture" if torch.sigmoid(frac_out).item() > 0.5 else "Normal"

                            # Results Processing
                            report_details, overall_grade = get_analysis_results(final_boxes, image.size, final_scores)
                            
                            # Visual Output
                            annotated_img = draw_annotations(image, final_boxes, [], final_scores, threshold)
                            
                            st.divider()
                            c1, c2 = st.columns([1, 1])
                            with c1:
                                st.subheader("AI Visualization")
                                st.image(annotated_img, use_container_width=True)
                            with c2:
                                st.subheader("Clinical Findings")
                                st.info(f"**Anatomical Region:** {body_part_res}")
                                st.warning(f"**Overall Severity:** {overall_grade}")
                                st.write(f"**Detections:** {len(final_boxes)}")
                                
                                # Generate PDF Logic
                                patient_obj = patient_map[selected_patient_name]
                                
                                # Buffer image for PDF
                                img_buffer = BytesIO()
                                annotated_img.save(img_buffer, format="PNG")
                                
                                pdf_buffer = generate_pdf_report(
                                    patient_obj,
                                    {'overall_grade': overall_grade},
                                    report_details,
                                    img_buffer,
                                    user,
                                    body_part_res,
                                    binary_res
                                )
                                
                                # Save Data Logic
                                report_id = str(uuid.uuid4())
                                report_entry = {
                                    "id": report_id,
                                    "user_id": patient_obj['id'],
                                    "doctor_id": user['id'],
                                    "patient_name": patient_obj['name'],
                                    "created_at": datetime.now().isoformat(),
                                    "body_part": body_part_res,
                                    "overall_grade": overall_grade,
                                    "fracture_count": len(final_boxes),
                                    "reviewed": True # Auto-reviewed if generated by doctor
                                }
                                
                                save_new_report(report_entry, data)
                                
                                st.success("Report Saved to Database!")
                                st.download_button(
                                    "Download Official PDF Report",
                                    data=pdf_buffer,
                                    file_name=f"OrthoLens_Report_{patient_obj['name']}.pdf",
                                    mime="application/pdf"
                                )

            elif selected == "My Patients":
                st.subheader("👥 Patient Management")
                
                # Add new patient
                with st.expander("Add Existing Patient by Email"):
                    p_email = st.text_input("Patient Email")
                    if st.button("Assign Patient"):
                        target = next((u for u in data['users'] if u['email'] == p_email and u['role'] == 'patient'), None)
                        if target:
                            if assign_patient_to_doctor(target['id'], user['id'], data):
                                st.success(f"Added {target['name']}")
                                st.rerun()
                            else:
                                st.warning("Already assigned")
                        else:
                            st.error("Patient not found")

                # List patients
                patients = get_doctor_patients(user['id'], data)
                if patients:
                    for p in patients:
                        with st.container():
                            c1, c2 = st.columns([3, 1])
                            c1.write(f"**{p['name']}** ({p['age']} yrs) - {p['email']}")
                            c2.button("View History", key=p['id'])
                else:
                    st.info("No patients assigned yet.")

        # ---------------- PATIENT VIEWS ----------------
        elif user['role'] == 'patient':
            
            if selected == "Notifications":
                st.subheader("🔔 Notifications")
                notifs = get_user_notifications(user['id'], data)
                if notifs:
                    for n in notifs:
                        st.markdown(f"""
                        <div class="notification-box">
                            <b>{n['title']}</b><br>
                            {n['message']}<br>
                            <small>{n['created_at'][:10]}</small>
                        </div>
                        """, unsafe_allow_html=True)
                        if st.button("Mark Read", key=n['id']):
                            mark_notification_read(n['id'], data)
                            st.rerun()
                else:
                    st.info("No new notifications.")

            elif selected == "My Reports":
                st.subheader("📁 Medical Records")
                my_reports = [r for r in data.get('reports', []) if r['user_id'] == user['id']]
                
                if my_reports:
                    for r in my_reports:
                        status_class = "status-reviewed" if r.get('reviewed') else "status-pending"
                        status_text = "Reviewed" if r.get('reviewed') else "Pending Review"
                        
                        with st.container():
                            st.markdown(f"""
                            <div style="background:white; padding:15px; border-radius:10px; margin-bottom:10px; border:1px solid #eee;">
                                <div style="display:flex; justify-content:space-between; align-items:center;">
                                    <div>
                                        <h4 style="margin:0;">{r.get('body_part', 'X-Ray')} Analysis</h4>
                                        <p style="margin:0; color:grey; font-size:0.9em;">{r['created_at'][:10]}</p>
                                    </div>
                                    <span class="{status_class}">{status_text}</span>
                                </div>
                                <p><b>Result:</b> {r.get('overall_grade', 'Pending')}</p>
                            </div>
                            """, unsafe_allow_html=True)
                else:
                    st.info("No reports available yet.")

if __name__ == "__main__":
    main()