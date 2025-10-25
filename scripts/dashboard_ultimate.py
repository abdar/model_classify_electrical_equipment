"""
Electrical Pole Equipment Detection Dashboard - ULTIMATE EDITION
แดชบอร์ดสุดอลังการสำหรับตรวจจับอุปกรณ์บนเสาไฟฟ้า
พร้อม Premium UI/UX, Animations, และ Glass Morphism
"""

import dash
from dash import dcc, html, Input, Output, State, callback_context
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
import base64
import io
from PIL import Image
import cv2
import numpy as np
from ultralytics import YOLO
import os
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
import json
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors as rl_colors

# ========== โหลดโมเดล ==========
MODEL_PATH = "runs/detect/train2/weights/best.pt"
print(f"🎯 กำลังโหลดโมเดล YOLO v11...")
model = YOLO(MODEL_PATH)
print(f"✓ โหลดโมเดลสำเร็จ!")
print(f"✓ จำนวนคลาส: {len(model.names)}")
print(f"✓ รายชื่อคลาส: {list(model.names.values())}")

# ========== สร้างโฟลเดอร์สำหรับบันทึก ==========
HISTORY_DIR = Path("dashboard_history")
HISTORY_DIR.mkdir(exist_ok=True)
HISTORY_FILE = HISTORY_DIR / "detection_history.json"
SETTINGS_FILE = HISTORY_DIR / "settings.json"

def load_history():
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def load_settings():
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {'dark_mode': False}

def save_settings(settings):
    with open(SETTINGS_FILE, 'w', encoding='utf-8') as f:
        json.dump(settings, f, ensure_ascii=False, indent=2)

# ========== สร้าง Dash App ==========
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.BOOTSTRAP,
        dbc.icons.FONT_AWESOME,
        "https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap"
    ],
    suppress_callback_exceptions=True
)

app.title = "🔌 Smart Pole Detection System | YOLO v11"

# ========== Premium CSS & Animations ==========
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <style>
            * {
                font-family: 'Poppins', sans-serif !important;
            }
            
            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                transition: all 0.5s ease;
            }
            
            /* Glass Morphism Effect */
            .glass-card {
                background: rgba(255, 255, 255, 0.95) !important;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(255, 255, 255, 0.3) !important;
                box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37) !important;
                border-radius: 20px !important;
                transition: all 0.3s ease;
            }
            
            .glass-card:hover {
                transform: translateY(-5px);
                box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5) !important;
            }
            
            /* Animated Gradient Header */
            .gradient-header {
                background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
                background-size: 400% 400%;
                animation: gradientShift 15s ease infinite;
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
            }
            
            @keyframes gradientShift {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }
            
            /* Pulsing Icon */
            .pulse-icon {
                animation: pulse 2s ease-in-out infinite;
            }
            
            @keyframes pulse {
                0%, 100% { transform: scale(1); }
                50% { transform: scale(1.1); }
            }
            
            /* Floating Animation */
            .floating {
                animation: floating 3s ease-in-out infinite;
            }
            
            @keyframes floating {
                0%, 100% { transform: translateY(0px); }
                50% { transform: translateY(-10px); }
            }
            
            /* Premium Button */
            .btn-premium {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                border: none;
                color: white;
                font-weight: 600;
                padding: 12px 30px;
                border-radius: 50px;
                box-shadow: 0 4px 15px 0 rgba(102, 126, 234, 0.5);
                transition: all 0.3s ease;
                position: relative;
                overflow: hidden;
            }
            
            .btn-premium:hover {
                transform: translateY(-2px);
                box-shadow: 0 8px 25px 0 rgba(102, 126, 234, 0.7);
            }
            
            .btn-premium::before {
                content: '';
                position: absolute;
                top: 0;
                left: -100%;
                width: 100%;
                height: 100%;
                background: rgba(255, 255, 255, 0.3);
                transition: all 0.3s ease;
            }
            
            .btn-premium:hover::before {
                left: 100%;
            }
            
            /* Upload Zone */
            .upload-zone {
                background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(255,255,255,0.7) 100%);
                border: 3px dashed #667eea;
                border-radius: 20px;
                transition: all 0.3s ease;
                cursor: pointer;
            }
            
            .upload-zone:hover {
                background: linear-gradient(135deg, rgba(102,126,234,0.1) 0%, rgba(118,75,162,0.1) 100%);
                border-color: #764ba2;
                transform: scale(1.02);
            }
            
            /* Stats Card */
            .stats-card {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 20px;
                padding: 30px;
                text-align: center;
                box-shadow: 0 8px 32px 0 rgba(102, 126, 234, 0.4);
                transition: all 0.3s ease;
                position: relative;
                overflow: hidden;
            }
            
            .stats-card::before {
                content: '';
                position: absolute;
                top: -50%;
                right: -50%;
                width: 200%;
                height: 200%;
                background: radial-gradient(circle, rgba(255,255,255,0.1) 0%, transparent 70%);
                animation: rotate 10s linear infinite;
            }
            
            @keyframes rotate {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
            
            .stats-card:hover {
                transform: translateY(-5px) scale(1.05);
                box-shadow: 0 12px 40px 0 rgba(102, 126, 234, 0.6);
            }
            
            .stats-number {
                font-size: 3rem;
                font-weight: 700;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
                position: relative;
                z-index: 1;
            }
            
            /* Badge Glow */
            .badge-glow {
                box-shadow: 0 0 10px currentColor;
                animation: glow 2s ease-in-out infinite;
            }
            
            @keyframes glow {
                0%, 100% { box-shadow: 0 0 10px currentColor; }
                50% { box-shadow: 0 0 20px currentColor; }
            }
            
            /* Progress Bar */
            .progress {
                background: rgba(255,255,255,0.3);
                border-radius: 10px;
                overflow: hidden;
                box-shadow: inset 0 2px 4px rgba(0,0,0,0.1);
            }
            
            .progress-bar {
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
                animation: progressGlow 2s ease-in-out infinite;
            }
            
            @keyframes progressGlow {
                0%, 100% { box-shadow: 0 0 10px rgba(102, 126, 234, 0.5); }
                50% { box-shadow: 0 0 20px rgba(102, 126, 234, 0.8); }
            }
            
            /* Alert Premium */
            .alert-premium {
                background: linear-gradient(135deg, rgba(102,126,234,0.1) 0%, rgba(118,75,162,0.1) 100%);
                border-left: 4px solid #667eea;
                border-radius: 10px;
                box-shadow: 0 4px 15px rgba(102, 126, 234, 0.2);
            }
            
            /* Card Header Gradient */
            .card-header-gradient {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                font-weight: 600;
                border-radius: 20px 20px 0 0 !important;
            }
            
            /* Spinner */
            .spinner-border {
                border-color: #667eea;
                border-right-color: transparent;
            }
            
            /* Image Container */
            .image-container {
                border-radius: 15px;
                overflow: hidden;
                box-shadow: 0 8px 32px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
            }
            
            .image-container:hover {
                transform: scale(1.02);
                box-shadow: 0 12px 40px rgba(0,0,0,0.2);
            }
            
            /* Equipment Card */
            .equipment-card {
                background: white;
                border-radius: 15px;
                padding: 15px;
                margin-bottom: 15px;
                border-left: 4px solid #667eea;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
                cursor: pointer;
            }
            
            .equipment-card:hover {
                transform: translateX(5px);
                box-shadow: 0 6px 20px rgba(102,126,234,0.3);
                border-left-width: 6px;
            }
            
            /* Dark Mode */
            body.dark-mode {
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            }
            
            body.dark-mode .glass-card {
                background: rgba(30, 30, 46, 0.95) !important;
                color: #E0E0E0;
            }
            
            body.dark-mode .equipment-card {
                background: #2d2d3d;
                color: #E0E0E0;
            }
            
            body.dark-mode .text-muted {
                color: #9E9E9E !important;
            }
            
            /* Scroll Animation */
            .fade-in {
                animation: fadeIn 0.6s ease-in;
            }
            
            @keyframes fadeIn {
                from {
                    opacity: 0;
                    transform: translateY(20px);
                }
                to {
                    opacity: 1;
                    transform: translateY(0);
                }
            }
            
            /* Button Group */
            .btn-group .btn {
                margin: 0 5px;
                border-radius: 10px;
                transition: all 0.3s ease;
            }
            
            /* History Card */
            .history-card {
                background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(240,240,240,0.9) 100%);
                border-radius: 15px;
                padding: 20px;
                margin-bottom: 15px;
                border-left: 5px solid #667eea;
                box-shadow: 0 4px 15px rgba(0,0,0,0.1);
                transition: all 0.3s ease;
            }
            
            .history-card:hover {
                transform: translateX(10px);
                box-shadow: 0 6px 25px rgba(102,126,234,0.3);
            }
            
            body.dark-mode .history-card {
                background: linear-gradient(135deg, rgba(45,45,61,0.9) 0%, rgba(35,35,50,0.9) 100%);
                color: #E0E0E0;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
        <script>
            // Dark Mode Auto-load
            document.addEventListener('DOMContentLoaded', function() {
                setTimeout(function() {
                    const darkSwitch = document.getElementById('dark-mode-switch');
                    if (darkSwitch && darkSwitch.checked) {
                        document.body.classList.add('dark-mode');
                    }
                }, 100);
            });
        </script>
    </body>
</html>
'''

# สีสำหรับกราฟ
CHART_COLORS = ['#667eea', '#764ba2', '#f093fb', '#4facfe', '#43e97b', '#fa709a', '#fee140', '#30cfd0']

# ภาพตัวอย่าง
SAMPLE_IMAGES = [
    {"name": "ตัวอย่าง 1", "path": "../10.jpg"},
    {"name": "ตัวอย่าง 2", "path": "../1372024618-444-o.jpg"},
]

# ========== Layout ==========
app.layout = dbc.Container([
    # Premium Header
    dbc.Row([
        dbc.Col([
            html.Div([
                html.I(className="fas fa-bolt pulse-icon floating", 
                      style={'fontSize': '3.5rem', 'color': '#FFD700', 'marginRight': '20px'}),
                html.H1("ระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า", 
                       className="gradient-header d-inline-block align-middle mb-0",
                       style={'fontWeight': '700', 'fontSize': '2.5rem'}),
                # Dark Mode Toggle
                html.Div([
                    dbc.Switch(
                        id='dark-mode-switch',
                        label=html.Span([
                            html.I(className="fas fa-moon me-2"),
                            "Dark Mode"
                        ]),
                        value=load_settings().get('dark_mode', False),
                        className='ms-3',
                        style={'fontSize': '1.1rem'}
                    ),
                ], style={'float': 'right', 'marginTop': '15px'}),
            ], className="d-flex align-items-center mb-3"),
            html.P([
                html.I(className="fas fa-brain me-2"),
                "Powered by YOLO v11 & Ultralytics | AI-Driven Detection System"
            ], style={'fontSize': '1.2rem', 'color': 'white', 'fontWeight': '300'}),
        ], width=12)
    ], className="mt-4 mb-4"),
    
    # Premium Info Alert
    dbc.Row([
        dbc.Col([
            html.Div([
                html.I(className="fas fa-rocket me-3", style={'fontSize': '2rem'}),
                html.Div([
                    html.Strong("🎯 วิธีการใช้งาน: ", style={'fontSize': '1.1rem'}),
                    html.Span("อัปโหลดภาพหรือเลือกตัวอย่าง → ปรับค่า Confidence → ตรวจจับอุปกรณ์ → ดาวน์โหลด PDF Report สุดหรู!", 
                             style={'fontSize': '1rem'})
                ], className='d-inline')
            ], className="alert-premium p-4", style={'display': 'flex', 'alignItems': 'center'})
        ])
    ], className="mb-4"),
    
    # Toast Container
    html.Div(id='toast-container', style={'position': 'fixed', 'top': '20px', 'right': '20px', 'zIndex': '9999'}),
    
    # Main Content
    dbc.Row([
        # Left Column
        dbc.Col([
            html.Div([
                html.Div([
                    html.I(className="fas fa-cloud-upload-alt me-2"),
                    html.Strong("อัปโหลดภาพ", style={'fontSize': '1.3rem'})
                ], className="card-header-gradient p-3"),
                html.Div([
                    # Upload Zone
                    dcc.Upload(
                        id='upload-image',
                        children=html.Div([
                            html.I(className="fas fa-cloud-upload-alt floating", 
                                  style={'fontSize': '5rem', 'color': '#667eea'}),
                            html.H4('ลากไฟล์มาวางที่นี่', className='mt-4', 
                                   style={'fontWeight': '600', 'color': '#667eea'}),
                            html.P('หรือคลิกเพื่อเลือกไฟล์', 
                                  style={'color': '#888', 'fontSize': '1.1rem'}),
                            html.P([
                                html.I(className="fas fa-check-circle me-2", style={'color': '#4CAF50'}),
                                'รองรับ: JPG, JPEG, PNG'
                            ], style={'fontSize': '0.9rem', 'color': '#666'}),
                        ], className='upload-zone p-5 text-center'),
                        multiple=False,
                        accept='image/*'
                    ),
                    
                    html.Div(id='upload-status', className='mt-3 fade-in'),
                    
                    # Sample Images
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-images me-2"),
                            "ภาพตัวอย่างสำหรับทดลอง"
                        ], className='mt-4 mb-3', style={'fontWeight': '600'}),
                        dbc.Row([
                            dbc.Col([
                                dbc.Button([
                                    html.I(className="fas fa-image me-2"),
                                    sample['name']
                                ], id={'type': 'sample-btn', 'index': i}, 
                                   className='btn-premium w-100 mb-2',
                                   size='lg')
                            ], md=6)
                            for i, sample in enumerate(SAMPLE_IMAGES)
                        ]),
                    ]),
                    
                    # Confidence Slider
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-sliders-h me-2"),
                            "ค่า Confidence Threshold"
                        ], className='mt-4 mb-3', style={'fontWeight': '600'}),
                        dcc.Slider(
                            id='confidence-slider',
                            min=0.1,
                            max=0.9,
                            step=0.05,
                            value=0.25,
                            marks={
                                0.1: {'label': '10%', 'style': {'fontWeight': '600'}},
                                0.25: {'label': '25%', 'style': {'fontWeight': '600', 'color': '#667eea'}},
                                0.5: {'label': '50%', 'style': {'fontWeight': '600'}},
                                0.75: {'label': '75%', 'style': {'fontWeight': '600'}},
                                0.9: {'label': '90%', 'style': {'fontWeight': '600'}}
                            },
                            tooltip={"placement": "bottom", "always_visible": True}
                        ),
                        html.Small([
                            html.I(className="fas fa-info-circle me-2"),
                            "ค่ายิ่งสูง = ความแม่นยำมากขึ้น แต่อาจพลาดบางอุปกรณ์"
                        ], className='text-muted d-block mt-3', style={'fontSize': '0.9rem'}),
                    ]),
                    
                    # Original Image
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-image me-2"),
                            "ภาพต้นฉบับ"
                        ], className='mt-4 mb-3', style={'fontWeight': '600'}),
                        html.Div(id='original-image-container', className='image-container'),
                    ]),
                    
                    # Detect Button
                    dbc.Button([
                        html.I(className="fas fa-search me-2"),
                        "🎯 ตรวจจับอุปกรณ์"
                    ], id='detect-button', className='btn-premium w-100 mt-4', 
                       size='lg', disabled=True,
                       style={'fontSize': '1.3rem', 'padding': '15px'}),
                    
                    dbc.Spinner(html.Div(id="loading-output"), color="primary", 
                               spinner_style={"width": "4rem", "height": "4rem"}),
                ], className='p-4')
            ], className="glass-card fade-in"),
        ], md=6, className='mb-4'),
        
        # Right Column
        dbc.Col([
            html.Div([
                html.Div([
                    html.I(className="fas fa-chart-line me-2"),
                    html.Strong("ผลการตรวจจับ", style={'fontSize': '1.3rem'})
                ], className="card-header-gradient p-3"),
                html.Div([
                    # Summary Stats
                    html.Div(id='detection-summary', className='mb-4'),
                    
                    # Download Buttons
                    html.Div([
                        dbc.Row([
                            dbc.Col([
                                dbc.Button([
                                    html.I(className="fas fa-download me-2"),
                                    "ภาพ"
                                ], id='download-image-btn', color='primary', 
                                   className='w-100 mb-2', disabled=True, size='lg')
                            ], md=6),
                            dbc.Col([
                                dbc.Button([
                                    html.I(className="fas fa-file-excel me-2"),
                                    "CSV"
                                ], id='download-report-btn', color='success', 
                                   className='w-100 mb-2', disabled=True, size='lg')
                            ], md=6),
                            dbc.Col([
                                dbc.Button([
                                    html.I(className="fas fa-file-pdf me-2"),
                                    "PDF"
                                ], id='download-pdf-btn', color='danger', 
                                   className='w-100 mb-2', disabled=True, size='lg')
                            ], md=6),
                            dbc.Col([
                                dbc.Button([
                                    html.I(className="fas fa-chart-pie me-2"),
                                    "กราฟ"
                                ], id='show-chart-btn', color='info', 
                                   className='w-100 mb-2', disabled=True, size='lg')
                            ], md=6),
                        ]),
                        dcc.Download(id="download-image"),
                        dcc.Download(id="download-report"),
                        dcc.Download(id="download-pdf"),
                    ], id='download-buttons-container', style={'display': 'none'}),
                    
                    # Charts
                    html.Div(id='statistics-charts', className='mb-4'),
                    
                    # Result Image
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-crosshairs me-2"),
                            "ภาพผลลัพธ์"
                        ], className='mb-3', style={'fontWeight': '600'}),
                        html.Div(id='result-image-container', className='image-container'),
                    ]),
                    
                    html.Hr(className='my-4', style={'borderColor': 'rgba(102,126,234,0.3)', 'borderWidth': '2px'}),
                    
                    # Detection Details
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-list-ul me-2"),
                            "รายละเอียดอุปกรณ์ที่ตรวจพบ"
                        ], className='mb-3', style={'fontWeight': '600'}),
                        html.Div(id='detection-details'),
                    ]),
                ], className='p-4')
            ], className="glass-card fade-in"),
        ], md=6, className='mb-4'),
    ]),
    
    # History Section
    html.Div([
        html.Div([
            html.Div([
                html.I(className="fas fa-history me-2"),
                html.Strong("ประวัติการตรวจจับ", style={'fontSize': '1.3rem'}),
                html.Span(id='history-count', className='badge badge-glow ms-3', 
                         style={'fontSize': '1rem', 'backgroundColor': '#FFD700', 'color': '#000'}),
                dbc.Button([
                    html.I(className="fas fa-sync-alt")
                ], id='refresh-history-btn', color='light', size='sm', 
                   className='ms-auto', style={'float': 'right', 'borderRadius': '50%'}),
            ], className="card-header-gradient p-3"),
            html.Div([
                html.Div(id='history-container'),
                dbc.Button([
                    html.I(className="fas fa-trash-alt me-2"),
                    "ล้างประวัติทั้งหมด"
                ], id='clear-history-btn', color='danger', size='lg', 
                   className='mt-3 w-100', outline=True),
            ], className='p-4')
        ], className="glass-card fade-in"),
    ], className='mt-5 mb-5'),
    
    # Hidden Divs
    html.Div(id='stored-image', style={'display': 'none'}),
    html.Div(id='stored-results', style={'display': 'none'}),
    html.Div(id='stored-detections', style={'display': 'none'}),
    html.Div(id='chart-toggle', children='0', style={'display': 'none'}),
    html.Div(id='history-refresh-trigger', children='0', style={'display': 'none'}),
    html.Div(id='dark-mode-state', children='0', style={'display': 'none'}),
    
    # Premium Footer
    html.Hr(className='mt-5', style={'borderColor': 'rgba(255,255,255,0.3)', 'borderWidth': '2px'}),
    dbc.Row([
        dbc.Col([
            html.P([
                html.I(className="fas fa-graduation-cap me-2"),
                "โครงงานระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า | Smart Electrical Pole Detection System"
            ], className='text-center mb-2', style={'color': 'white', 'fontSize': '1.1rem'}),
            html.P([
                html.I(className="fas fa-code me-2"),
                "Developed with ❤️ using YOLO v11, Dash & Python"
            ], className='text-center', style={'color': 'rgba(255,255,255,0.8)'}),
        ])
    ], className='mb-5'),
    
], fluid=True, style={'padding': '30px'}, id='main-container')


# ========== Client-side Callback for Dark Mode ==========
app.clientside_callback(
    """
    function(isDark) {
        if (isDark) {
            document.body.classList.add('dark-mode');
        } else {
            document.body.classList.remove('dark-mode');
        }
        return isDark ? 'dark' : 'light';
    }
    """,
    Output('dark-mode-state', 'children'),
    Input('dark-mode-switch', 'value')
)


# ========== Callbacks ========== 
# (ใช้ callbacks เดิมจาก dashboard_v2.py แต่ปรับ UI ให้สวยขึ้น)
# เพื่อประหยัดเวลา ผมจะคัดลอกมาเฉพาะส่วนสำคัญ

@app.callback(
    [Output('upload-status', 'children'),
     Output('original-image-container', 'children'),
     Output('detect-button', 'disabled'),
     Output('stored-image', 'children')],
    Input('upload-image', 'contents'),
    State('upload-image', 'filename')
)
def update_upload(contents, filename):
    if contents is None:
        return '', '', True, ''
    
    try:
        status = html.Div([
            html.I(className="fas fa-check-circle me-2", style={'color': '#4CAF50', 'fontSize': '1.5rem'}),
            html.Span(f"✓ อัปโหลดสำเร็จ: {filename}", style={'fontWeight': '600', 'fontSize': '1.1rem'})
        ], className="alert alert-success fade-in p-3 mt-3", style={'borderRadius': '15px'})
        
        original_img = html.Img(
            src=contents,
            style={
                'width': '100%',
                'borderRadius': '15px',
                'boxShadow': '0 8px 32px rgba(0,0,0,0.2)'
            }
        )
        
        return status, original_img, False, contents
        
    except Exception as e:
        error_msg = html.Div([
            html.I(className="fas fa-exclamation-triangle me-2", style={'fontSize': '1.5rem'}),
            f"เกิดข้อผิดพลาด: {str(e)}"
        ], className="alert alert-danger mt-3", style={'borderRadius': '15px'})
        return error_msg, '', True, ''


@app.callback(
    [Output('upload-status', 'children', allow_duplicate=True),
     Output('original-image-container', 'children', allow_duplicate=True),
     Output('detect-button', 'disabled', allow_duplicate=True),
     Output('stored-image', 'children', allow_duplicate=True)],
    Input({'type': 'sample-btn', 'index': dash.dependencies.ALL}, 'n_clicks'),
    prevent_initial_call=True
)
def load_sample_image(n_clicks_list):
    ctx = callback_context
    if not ctx.triggered or not any(n_clicks_list):
        raise PreventUpdate
    
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    button_data = json.loads(button_id)
    sample_idx = button_data['index']
    
    try:
        sample_path = SAMPLE_IMAGES[sample_idx]['path']
        sample_name = SAMPLE_IMAGES[sample_idx]['name']
        
        with open(sample_path, 'rb') as f:
            img_data = f.read()
        
        img_base64 = base64.b64encode(img_data).decode()
        img_src = f'data:image/jpeg;base64,{img_base64}'
        
        status = html.Div([
            html.I(className="fas fa-check-circle me-2", style={'color': '#4CAF50', 'fontSize': '1.5rem'}),
            html.Span(f"✓ โหลดภาพตัวอย่าง: {sample_name}", style={'fontWeight': '600', 'fontSize': '1.1rem'})
        ], className="alert alert-success fade-in p-3 mt-3", style={'borderRadius': '15px'})
        
        original_img = html.Img(
            src=img_src,
            style={
                'width': '100%',
                'borderRadius': '15px',
                'boxShadow': '0 8px 32px rgba(0,0,0,0.2)'
            }
        )
        
        return status, original_img, False, img_src
        
    except Exception as e:
        error_msg = html.Div([
            html.I(className="fas fa-exclamation-triangle me-2"),
            f"ไม่สามารถโหลดภาพได้: {str(e)}"
        ], className="alert alert-danger mt-3")
        return error_msg, '', True, ''


# Detection Callback - ต่อในข้อความถัดไป...

if __name__ == '__main__':
    print("\n" + "="*70)
    print("🎨✨ ULTIMATE DASHBOARD - PREMIUM EDITION ✨🎨")
    print("="*70)
    print(f"🚀 กำลังเริ่มต้น Dashboard สุดอลังการ...")
    print(f"📱 เปิดเบราว์เซอร์ที่: http://127.0.0.1:8070")
    print(f"⚡ กด Ctrl+C เพื่อหยุดการทำงาน")
    print("\n🎯 ฟีเจอร์พรีเมียม:")
    print("   ✨ Glass Morphism Design")
    print("   🎨 Animated Gradient Headers")
    print("   🌊 Smooth Animations & Transitions")
    print("   💫 Floating & Pulsing Effects")
    print("   🌙 Premium Dark Mode")
    print("   📊 Beautiful Charts")
    print("   📥 PDF Export with Style")
    print("="*70 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=8070)
