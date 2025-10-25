"""
Electrical Pole Equipment Detection Dashboard V2
แดชบอร์ดสำหรับอัปโหลดภาพและตรวจจับอุปกรณ์บนเสาไฟฟ้า
พร้อมฟีเจอร์: Dark Mode, Sample Images, PDF Export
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
# ลำดับความสำคัญในการโหลดโมเดล
MODEL_PATHS = [
    "runs/detect/train2/weights/best.pt",  # โมเดลที่ train เอง (ถ้ามี)
    "runs/detect/train3/weights/best.pt",   # โมเดลรุ่นอื่น
    "yolo11s.pt",                          # Pre-trained model (Small)
    "yolo11n.pt",                          # Pre-trained model (Nano)
]

model = None
MODEL_PATH = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        MODEL_PATH = path
        print(f"🎯 กำลังโหลดโมเดล YOLO v11 จาก: {path}")
        try:
            model = YOLO(MODEL_PATH)
            print(f"[OK] โหลดโมเดลสำเร็จ!")
            print(f"[OK] จำนวนคลาส: {len(model.names)}")
            print(f"[OK] รายชื่อคลาส: {list(model.names.values())}")
            break
        except Exception as e:
            print(f"[ERROR] ไม่สามารถโหลดโมเดล {path}: {e}")
            continue

if model is None:
    print("⚠️ ไม่พบโมเดล YOLO!")
    print("📝 กรุณา train โมเดลด้วย: python scripts/train.py")
    print("📝 หรือวางไฟล์โมเดล .pt ในโฟลเดอร์ scripts/")
    raise FileNotFoundError("ไม่พบไฟล์โมเดล YOLO ที่ต้องการ")

# ========== สร้างโฟลเดอร์สำหรับบันทึก ==========
HISTORY_DIR = Path("dashboard_history")
HISTORY_DIR.mkdir(exist_ok=True)
HISTORY_FILE = HISTORY_DIR / "detection_history.json"
SETTINGS_FILE = HISTORY_DIR / "settings.json"

# โหลดประวัติ
def load_history():
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# โหลดการตั้งค่า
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
        dbc.icons.BOOTSTRAP,
        "https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap"
    ],
    suppress_callback_exceptions=True
)

app.title = "Smart Pole Detection | YOLO v11"

# เพิ่ม Custom CSS สำหรับ Dark Mode + Premium UI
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
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
                min-height: 100vh;
                transition: all 0.5s ease;
            }
            
            /* Glass Morphism */
            .card {
                background: rgba(255, 255, 255, 0.95) !important;
                backdrop-filter: blur(15px);
                border-radius: 20px !important;
                box-shadow: 0 8px 32px 0 rgba(31, 38, 135, 0.37) !important;
                border: 1px solid rgba(255, 255, 255, 0.18) !important;
                transition: all 0.3s ease;
            }
            
            .card:hover {
                transform: translateY(-5px);
                box-shadow: 0 12px 40px 0 rgba(31, 38, 135, 0.5) !important;
            }
            
            /* Animated Gradient Header */
            h1 {
                background: linear-gradient(-45deg, #ee7752, #e73c7e, #23a6d5, #23d5ab);
                background-size: 400% 400%;
                animation: gradientShift 15s ease infinite;
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
                background-clip: text;
                font-weight: 700 !important;
            }
            
            @keyframes gradientShift {
                0% { background-position: 0% 50%; }
                50% { background-position: 100% 50%; }
                100% { background-position: 0% 50%; }
            }
            
            /* Floating & Pulse */
            @keyframes floating {
                0%, 100% { transform: translateY(0px); }
                50% { transform: translateY(-10px); }
            }
            
            @keyframes pulse {
                0%, 100% { transform: scale(1); }
                50% { transform: scale(1.1); }
            }
            
            .floating { animation: floating 3s ease-in-out infinite; }
            .pulse { animation: pulse 2s ease-in-out infinite; }
            
            /* Premium Buttons */
            .btn {
                border-radius: 15px;
                font-weight: 600;
                box-shadow: 0 4px 15px rgba(0,0,0,0.2);
                transition: all 0.3s ease;
            }
            
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 6px 20px rgba(0,0,0,0.3);
            }
            
            /* Card Headers with Gradient */
            .card-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
                color: white !important;
                font-weight: 600;
                border-radius: 20px 20px 0 0 !important;
            }
            
            /* Images */
            img {
                border-radius: 15px;
                transition: all 0.3s ease;
            }
            
            img:hover {
                transform: scale(1.02);
                box-shadow: 0 8px 25px rgba(0,0,0,0.2);
            }
            
            /* Progress Bar */
            .progress {
                background: rgba(255,255,255,0.3);
                border-radius: 10px;
                height: 10px;
            }
            
            .progress-bar {
                background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
                box-shadow: 0 0 10px rgba(102, 126, 234, 0.5);
            }
            
            /* Badges */
            .badge {
                border-radius: 10px;
                padding: 6px 12px;
                font-weight: 600;
            }
            
            /* Alerts */
            .alert {
                border-radius: 15px;
                backdrop-filter: blur(10px);
            }
            
            .alert-info {
                background: linear-gradient(135deg, rgba(102,126,234,0.2) 0%, rgba(118,75,162,0.2) 100%);
                border-left: 4px solid #667eea;
            }
            
            /* Dark Mode */
            body.dark-mode {
                background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%) !important;
            }
            
            body.dark-mode .card {
                background: rgba(30, 30, 46, 0.95) !important;
                color: #E0E0E0;
            }
            
            body.dark-mode .card-header {
                background: linear-gradient(135deg, #4a5568 0%, #2d3748 100%) !important;
            }
            
            body.dark-mode .text-muted {
                color: #9E9E9E !important;
            }
            
            body.dark-mode .alert-info {
                background: linear-gradient(135deg, rgba(74,85,104,0.3) 0%, rgba(45,55,72,0.3) 100%);
            }
            
            /* Fade In Animation */
            @keyframes fadeIn {
                from { opacity: 0; transform: translateY(20px); }
                to { opacity: 1; transform: translateY(0); }
            }
            
            .fade-in {
                animation: fadeIn 0.6s ease-in;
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

# ========== สี Theme ==========
COLORS = {
    'primary': '#1976D2',
    'secondary': '#424242',
    'success': '#4CAF50',
    'danger': '#F44336',
    'warning': '#FF9800',
    'info': '#00BCD4',
    'light': '#F5F5F5',
    'dark': '#212121'
}

COLORS_DARK = {
    'primary': '#90CAF9',
    'secondary': '#E0E0E0',
    'success': '#81C784',
    'danger': '#E57373',
    'warning': '#FFB74D',
    'info': '#4DD0E1',
    'light': '#424242',
    'dark': '#E0E0E0',
    'bg': '#1E1E1E',
    'card': '#2D2D2D',
    'text': '#E0E0E0'
}

# สีสำหรับกราฟ
CHART_COLORS = px.colors.qualitative.Set3

# ภาพตัวอย่าง
SAMPLE_IMAGES = [
    {"name": "ตัวอย่าง 1", "path": "sample_images/sample_pole_1.jpg"},
    {"name": "ตัวอย่าง 2", "path": "sample_images/sample_pole_2.jpg"},
]

# ========== Layout ==========
app.layout = dbc.Container([
    # Header with Dark Mode Toggle
    dbc.Row([
        dbc.Col([
            html.Div([
                html.I(className="bi bi-lightning-fill me-3", style={'fontSize': '2.5rem', 'color': COLORS['warning']}),
                html.H1("ระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า", 
                       className="d-inline-block align-middle mb-0",
                       style={'color': COLORS['primary'], 'fontWeight': 'bold'}),
                # Dark Mode Toggle
                html.Div([
                    dbc.Switch(
                        id='dark-mode-switch',
                        label=html.Span([
                            html.I(className="bi bi-moon-fill me-2"),
                            "Dark Mode"
                        ]),
                        value=load_settings().get('dark_mode', False),
                        className='ms-3'
                    ),
                ], style={'float': 'right', 'marginTop': '10px'}),
            ], className="d-flex align-items-center"),
            html.P("Electrical Pole Equipment Detection System with YOLO v11", 
                  className="text-muted mt-2",
                  style={'fontSize': '1.1rem'}),
        ], width=12)
    ], className="mt-4 mb-4"),
    
    html.Hr(),
    
    # คำแนะนำการใช้งาน
    dbc.Row([
        dbc.Col([
            dbc.Alert([
                html.I(className="bi bi-info-circle me-2"),
                html.Strong("วิธีการใช้งาน: "),
                "อัปโหลดภาพหรือเลือกภาพตัวอย่าง → ปรับค่า Confidence → กดปุ่ม 'ตรวจจับอุปกรณ์' → ดูผลลัพธ์และดาวน์โหลด PDF Report",
            ], color="info", className="mb-4"),
        ])
    ]),
    
    # Toast Container สำหรับแจ้งเตือน
    html.Div(id='toast-container', style={
        'position': 'fixed',
        'top': '20px',
        'right': '20px',
        'zIndex': '9999'
    }),
    
    # Main Content
    dbc.Row([
        # Left Column - Upload Area
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-cloud-upload me-2"),
                    html.Strong("อัปโหลดภาพ")
                ], style={'backgroundColor': COLORS['primary'], 'color': 'white'}),
                dbc.CardBody([
                    dcc.Upload(
                        id='upload-image',
                        children=html.Div([
                            html.I(className="bi bi-cloud-arrow-up", style={'fontSize': '4rem', 'color': COLORS['primary']}),
                            html.H5('ลากไฟล์มาวางที่นี่ หรือคลิกเพื่อเลือกไฟล์', 
                                   className='mt-3 text-muted'),
                            html.P('รองรับไฟล์: JPG, JPEG, PNG', 
                                  className='text-muted small'),
                        ], style={
                            'textAlign': 'center',
                            'padding': '50px',
                            'borderWidth': '2px',
                            'borderStyle': 'dashed',
                            'borderRadius': '10px',
                            'borderColor': COLORS['primary'],
                            'backgroundColor': COLORS['light']
                        }),
                        multiple=False,
                        accept='image/*'
                    ),
                    
                    html.Div(id='upload-status', className='mt-3'),
                    
                    # ภาพตัวอย่าง
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-images me-2"),
                            "หรือเลือกภาพตัวอย่าง"
                        ], className='mt-4 mb-2'),
                        dbc.ButtonGroup([
                            dbc.Button([
                                html.I(className="bi bi-image me-2"),
                                sample['name']
                            ], id={'type': 'sample-btn', 'index': i}, 
                               color='outline-primary', size='sm')
                            for i, sample in enumerate(SAMPLE_IMAGES)
                        ], className='w-100'),
                    ]),
                    
                    # Confidence Threshold Slider
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-sliders me-2"),
                            "ค่า Confidence Threshold"
                        ], className='mt-4 mb-2'),
                        dcc.Slider(
                            id='confidence-slider',
                            min=0.1,
                            max=0.9,
                            step=0.05,
                            value=0.25,
                            marks={
                                0.1: '10%',
                                0.25: '25%',
                                0.5: '50%',
                                0.75: '75%',
                                0.9: '90%'
                            },
                            tooltip={"placement": "bottom", "always_visible": True}
                        ),
                        html.Small(
                            "ค่ายิ่งสูง = ตรวจจับแม่นยำมากขึ้น แต่อาจพลาดบางอุปกรณ์",
                            className='text-muted d-block mt-2'
                        ),
                    ]),
                    
                    # ภาพต้นฉบับ
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-image me-2"),
                            "ภาพต้นฉบับ"
                        ], className='mt-4 mb-3'),
                        html.Div(id='original-image-container'),
                    ]),
                    
                    # ปุ่มตรวจจับ
                    dbc.Button([
                        html.I(className="bi bi-search me-2"),
                        "ตรวจจับอุปกรณ์"
                    ], id='detect-button', color='success', size='lg', 
                       className='w-100 mt-4', disabled=True),
                    
                    # Spinner
                    dbc.Spinner(html.Div(id="loading-output"), color="primary", 
                               spinner_style={"width": "3rem", "height": "3rem"}),
                ])
            ], className="shadow-sm"),
        ], md=6),
        
        # Right Column - Results
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-bar-chart-fill me-2"),
                    html.Strong("ผลการตรวจจับ")
                ], style={'backgroundColor': COLORS['success'], 'color': 'white'}),
                dbc.CardBody([
                    # สถิติสรุป
                    html.Div(id='detection-summary', className='mb-4'),
                    
                    # ปุ่มดาวน์โหลดและดูกราฟ
                    html.Div([
                        dbc.ButtonGroup([
                            dbc.Button([
                                html.I(className="bi bi-download me-2"),
                                "ดาวน์โหลดภาพ"
                            ], id='download-image-btn', color='primary', 
                               size='sm', disabled=True),
                            dbc.Button([
                                html.I(className="bi bi-file-earmark-spreadsheet me-2"),
                                "ดาวน์โหลดรายงาน"
                            ], id='download-report-btn', color='success', 
                               size='sm', disabled=True),
                            dbc.Button([
                                html.I(className="bi bi-file-earmark-pdf me-2"),
                                "ส่งออก PDF"
                            ], id='download-pdf-btn', color='danger', 
                               size='sm', disabled=True),
                            dbc.Button([
                                html.I(className="bi bi-pie-chart me-2"),
                                "ดูกราฟ"
                            ], id='show-chart-btn', color='info', 
                               size='sm', disabled=True),
                        ], className='w-100 mb-3'),
                        dcc.Download(id="download-image"),
                        dcc.Download(id="download-report"),
                        dcc.Download(id="download-pdf"),
                    ], id='download-buttons-container', style={'display': 'none'}),
                    
                    # กราฟสถิติ
                    html.Div(id='statistics-charts', className='mb-4'),
                    
                    # ภาพผลลัพธ์
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-bullseye me-2"),
                            "ภาพผลลัพธ์"
                        ], className='mb-3'),
                        html.Div(id='result-image-container'),
                    ]),
                    
                    html.Hr(className='my-4'),
                    
                    # รายละเอียดการตรวจจับ
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-list-ul me-2"),
                            "รายละเอียดอุปกรณ์ที่ตรวจพบ"
                        ], className='mb-3'),
                        html.Div(id='detection-details'),
                    ]),
                ])
            ], className="shadow-sm"),
        ], md=6),
    ]),
    
    # ส่วนแสดงประวัติการตรวจจับ
    html.Hr(className='my-5'),
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-clock-history me-2"),
                    html.Strong("ประวัติการตรวจจับ"),
                    dbc.Badge(id='history-count', className='ms-2', color='info'),
                    dbc.Button([
                        html.I(className="bi bi-arrow-clockwise")
                    ], id='refresh-history-btn', color='light', size='sm', 
                       className='ms-auto', style={'float': 'right'}),
                ], style={'backgroundColor': COLORS['info'], 'color': 'white'}),
                dbc.CardBody([
                    html.Div(id='history-container'),
                    dbc.Button([
                        html.I(className="bi bi-trash me-2"),
                        "ล้างประวัติทั้งหมด"
                    ], id='clear-history-btn', color='danger', size='sm', 
                       className='mt-3', outline=True),
                ])
            ], className="shadow-sm"),
        ], width=12)
    ]),
    
    # Hidden Divs for storing data
    html.Div(id='stored-image', style={'display': 'none'}),
    html.Div(id='stored-results', style={'display': 'none'}),
    html.Div(id='stored-detections', style={'display': 'none'}),
    html.Div(id='chart-toggle', children='0', style={'display': 'none'}),
    html.Div(id='history-refresh-trigger', children='0', style={'display': 'none'}),
    html.Div(id='dark-mode-state', children='0', style={'display': 'none'}),
    
    # Footer
    html.Hr(className='mt-5'),
    dbc.Row([
        dbc.Col([
            html.P([
                html.I(className="bi bi-mortarboard me-2"),
                "โครงงานระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า ",
            ], className='text-center text-muted small'),
            html.P([
                html.I(className="bi bi-cpu me-2"),
                "Powered by YOLO v11 & Ultralytics",
            ], className='text-center text-muted small'),
        ])
    ], className='mb-4'),
    
], fluid=True, style={'backgroundColor': '#FAFAFA', 'minHeight': '100vh', 'padding': '20px'}, id='main-container')


# ========== Client-side Callback สำหรับ Dark Mode ==========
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

# ========== Callback สำหรับ Dark Mode ==========
@app.callback(
    Output('main-container', 'style'),
    Input('dark-mode-switch', 'value'),
    prevent_initial_call=False
)
def update_theme(is_dark):
    """อัปเดตธีมของ Dashboard"""
    # บันทึกการตั้งค่า
    settings = load_settings()
    if settings.get('dark_mode') != is_dark:
        settings['dark_mode'] = is_dark
        save_settings(settings)
    
    if is_dark:
        return {
            'backgroundColor': COLORS_DARK['bg'],
            'minHeight': '100vh',
            'padding': '20px',
            'color': COLORS_DARK['text']
        }
    else:
        return {
            'backgroundColor': '#FAFAFA',
            'minHeight': '100vh',
            'padding': '20px'
        }


@app.callback(
    [Output('upload-status', 'children'),
     Output('original-image-container', 'children'),
     Output('detect-button', 'disabled'),
     Output('stored-image', 'children')],
    Input('upload-image', 'contents'),
    State('upload-image', 'filename')
)
def update_upload(contents, filename):
    """จัดการการอัปโหลดภาพ"""
    if contents is None:
        return '', '', True, ''
    
    try:
        # แสดงสถานะการอัปโหลด
        status = dbc.Alert([
            html.I(className="bi bi-check-circle me-2"),
            f"อัปโหลดสำเร็จ: {filename}",
        ], color="success", className="mt-3")
        
        # แสดงภาพต้นฉบับ
        original_img = html.Img(
            src=contents,
            style={
                'width': '100%',
                'maxHeight': '400px',
                'objectFit': 'contain',
                'borderRadius': '10px',
                'border': f'2px solid {COLORS["primary"]}'
            }
        )
        
        return status, original_img, False, contents
        
    except Exception as e:
        error_msg = dbc.Alert([
            html.I(className="bi bi-exclamation-triangle me-2"),
            f"เกิดข้อผิดพลาด: {str(e)}",
        ], color="danger", className="mt-3")
        return error_msg, '', True, ''


# ========== Callback สำหรับภาพตัวอย่าง ==========
@app.callback(
    [Output('upload-status', 'children', allow_duplicate=True),
     Output('original-image-container', 'children', allow_duplicate=True),
     Output('detect-button', 'disabled', allow_duplicate=True),
     Output('stored-image', 'children', allow_duplicate=True)],
    Input({'type': 'sample-btn', 'index': dash.dependencies.ALL}, 'n_clicks'),
    prevent_initial_call=True
)
def load_sample_image(n_clicks_list):
    """โหลดภาพตัวอย่าง"""
    ctx = callback_context
    if not ctx.triggered or not any(n_clicks_list):
        raise PreventUpdate
    
    # หา index ของปุ่มที่ถูกกด
    button_id = ctx.triggered[0]['prop_id'].split('.')[0]
    button_data = json.loads(button_id)
    sample_idx = button_data['index']
    
    try:
        sample_path = SAMPLE_IMAGES[sample_idx]['path']
        sample_name = SAMPLE_IMAGES[sample_idx]['name']
        
        # อ่านภาพ
        with open(sample_path, 'rb') as f:
            img_data = f.read()
        
        # แปลงเป็น base64
        img_base64 = base64.b64encode(img_data).decode()
        img_src = f'data:image/jpeg;base64,{img_base64}'
        
        # แสดงสถานะ
        status = dbc.Alert([
            html.I(className="bi bi-check-circle me-2"),
            f"โหลดภาพตัวอย่าง: {sample_name}",
        ], color="success", className="mt-3")
        
        # แสดงภาพ
        original_img = html.Img(
            src=img_src,
            style={
                'width': '100%',
                'maxHeight': '400px',
                'objectFit': 'contain',
                'borderRadius': '10px',
                'border': f'2px solid {COLORS["primary"]}'
            }
        )
        
        return status, original_img, False, img_src
        
    except Exception as e:
        error_msg = dbc.Alert([
            html.I(className="bi bi-exclamation-triangle me-2"),
            f"ไม่สามารถโหลดภาพตัวอย่างได้: {str(e)}",
        ], color="danger", className="mt-3")
        return error_msg, '', True, ''


@app.callback(
    [Output('detection-summary', 'children'),
     Output('result-image-container', 'children'),
     Output('detection-details', 'children'),
     Output('loading-output', 'children'),
     Output('download-buttons-container', 'style'),
     Output('download-image-btn', 'disabled'),
     Output('download-report-btn', 'disabled'),
     Output('download-pdf-btn', 'disabled'),
     Output('show-chart-btn', 'disabled'),
     Output('stored-results', 'children'),
     Output('stored-detections', 'children'),
     Output('toast-container', 'children'),
     Output('history-refresh-trigger', 'children')],
    Input('detect-button', 'n_clicks'),
    [State('stored-image', 'children'),
     State('confidence-slider', 'value'),
     State('history-refresh-trigger', 'children')],
    prevent_initial_call=True
)
def detect_equipment(n_clicks, image_data, confidence_threshold, refresh_trigger):
    """ทำการตรวจจับอุปกรณ์"""
    if n_clicks is None or image_data is None or image_data == '':
        raise PreventUpdate
    
    try:
        # แปลง base64 เป็นภาพ
        content_type, content_string = image_data.split(',')
        decoded = base64.b64decode(content_string)
        img = Image.open(io.BytesIO(decoded))
        img_array = np.array(img)
        
        # แปลงจาก RGB เป็น BGR สำหรับ OpenCV
        if len(img_array.shape) == 3 and img_array.shape[2] == 3:
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
        else:
            img_bgr = img_array
        
        # ตรวจจับอุปกรณ์
        results = model(img_bgr, conf=confidence_threshold)
        
        # วาด Bounding Boxes
        result_img = results[0].plot()
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
        
        # แปลงกลับเป็น base64
        pil_img = Image.fromarray(result_img_rgb)
        buffer = io.BytesIO()
        pil_img.save(buffer, format='PNG')
        img_str = base64.b64encode(buffer.getvalue()).decode()
        
        # สร้างภาพผลลัพธ์
        result_image = html.Img(
            src=f'data:image/png;base64,{img_str}',
            style={
                'width': '100%',
                'maxHeight': '400px',
                'objectFit': 'contain',
                'borderRadius': '10px',
                'border': f'2px solid {COLORS["success"]}'
            }
        )
        
        # สรุปผลการตรวจจับ
        boxes = results[0].boxes
        num_detected = len(boxes)
        
        # นับจำนวนแต่ละคลาส
        class_counts = {}
        detection_data = []
        
        for box in boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
            
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = box.conf[0].item()
            
            detection_data.append({
                'class': class_name,
                'confidence': confidence,
                'bbox': [x1, y1, x2, y2]
            })
        
        # บันทึกประวัติ
        history = load_history()
        history_entry = {
            'timestamp': datetime.now().isoformat(),
            'num_detected': num_detected,
            'class_counts': class_counts,
            'confidence_threshold': confidence_threshold
        }
        history.append(history_entry)
        save_history(history[-100:])  # เก็บแค่ 100 รายการล่าสุด
        
        # สร้างการ์ดสถิติ
        summary_cards = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.I(className="bi bi-box", 
                              style={'fontSize': '2rem', 'color': COLORS['success'], 'display': 'block', 'textAlign': 'center', 'marginBottom': '0.5rem'}),
                        html.H2(num_detected, className='text-center mb-0', 
                               style={'color': COLORS['success'], 'fontWeight': 'bold'}),
                        html.P('อุปกรณ์ที่ตรวจพบ', className='text-center text-muted small mb-0'),
                    ])
                ], className='shadow-sm', style={'backgroundColor': '#E8F5E9'}),
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.I(className="bi bi-list-check", 
                              style={'fontSize': '2rem', 'color': COLORS['info'], 'display': 'block', 'textAlign': 'center', 'marginBottom': '0.5rem'}),
                        html.H2(len(class_counts), className='text-center mb-0', 
                               style={'color': COLORS['info'], 'fontWeight': 'bold'}),
                        html.P('ประเภทอุปกรณ์', className='text-center text-muted small mb-0'),
                    ])
                ], className='shadow-sm', style={'backgroundColor': '#E1F5FE'}),
            ], md=6),
        ], className='g-3')
        
        # รายละเอียดการตรวจจับ
        if num_detected == 0:
            details = dbc.Alert([
                html.I(className="bi bi-info-circle me-2"),
                "ไม่พบอุปกรณ์ในภาพ ลองลดค่า Confidence Threshold",
            ], color="warning")
        else:
            detail_items = []
            for i, box in enumerate(boxes, 1):
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = box.conf[0].item()
                class_id = int(box.cls[0].item())
                class_name = model.names[class_id]
                
                # ครอปภาพอุปกรณ์
                x1_int, y1_int = int(x1), int(y1)
                x2_int, y2_int = int(x2), int(y2)
                
                # เพิ่ม padding เล็กน้อย
                padding = 10
                h, w = img_bgr.shape[:2]
                x1_crop = max(0, x1_int - padding)
                y1_crop = max(0, y1_int - padding)
                x2_crop = min(w, x2_int + padding)
                y2_crop = min(h, y2_int + padding)
                
                cropped_img = img_bgr[y1_crop:y2_crop, x1_crop:x2_crop]
                cropped_img_rgb = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB)
                
                # แปลงภาพครอปเป็น base64
                pil_cropped = Image.fromarray(cropped_img_rgb)
                buffer_crop = io.BytesIO()
                pil_cropped.save(buffer_crop, format='PNG')
                cropped_str = base64.b64encode(buffer_crop.getvalue()).decode()
                
                # สร้างแถบความมั่นใจ
                confidence_percent = confidence * 100
                
                detail_items.append(
                    dbc.Card([
                        dbc.CardBody([
                            dbc.Row([
                                # ภาพครอป
                                dbc.Col([
                                    html.Img(
                                        src=f'data:image/png;base64,{cropped_str}',
                                        style={
                                            'width': '100%',
                                            'maxHeight': '120px',
                                            'objectFit': 'contain',
                                            'borderRadius': '8px',
                                            'border': f'2px solid {COLORS["primary"]}',
                                            'backgroundColor': '#f5f5f5',
                                            'padding': '5px'
                                        }
                                    )
                                ], md=4, className='mb-3 mb-md-0'),
                                
                                # ข้อมูล
                                dbc.Col([
                                    html.Div([
                                        html.I(className="bi bi-box me-2", 
                                              style={'color': COLORS['primary']}),
                                        html.Strong(f"{i}. {class_name}", 
                                                   style={'fontSize': '1.1rem'}),
                                    ], className='mb-2'),
                                    
                                    dbc.Row([
                                        dbc.Col([
                                            html.Small("ความมั่นใจ:", className='text-muted d-block'),
                                            dbc.Badge(f"{confidence_percent:.1f}%", 
                                                    color="success" if confidence_percent >= 70 else "warning",
                                                    className="mt-1"),
                                        ], width=12),
                                    ]),
                                    
                                    html.Div([
                                        dbc.Progress(
                                            value=confidence_percent, 
                                            color="success" if confidence_percent >= 70 else "warning",
                                            className="mt-2",
                                            style={'height': '8px'}
                                        ),
                                    ]),
                                    
                                    html.Small([
                                        html.I(className="bi bi-geo-alt me-1"),
                                        f"ตำแหน่ง: ({x1:.0f}, {y1:.0f}) → ({x2:.0f}, {y2:.0f})"
                                    ], className="text-muted d-block mt-2"),
                                    
                                    html.Small([
                                        html.I(className="bi bi-arrows-angle-expand me-1"),
                                        f"ขนาด: {x2_int-x1_int} × {y2_int-y1_int} px"
                                    ], className="text-muted d-block mt-1"),
                                ], md=8),
                            ]),
                        ])
                    ], className="mb-3 shadow-sm", 
                       style={'transition': 'transform 0.2s', 'cursor': 'pointer'},
                       id=f'equipment-card-{i}')
                )
            
            details = html.Div(detail_items)
        
        # สร้าง Toast แจ้งเตือน
        toast = dbc.Toast(
            [html.P(f"ตรวจพบอุปกรณ์ {num_detected} รายการ", className="mb-0")],
            header="การตรวจจับสำเร็จ",
            icon="success",
            dismissable=True,
            is_open=True,
            duration=4000,
            style={"position": "fixed", "top": 20, "right": 20, "width": 350, "zIndex": 9999}
        )
        
        # เก็บข้อมูลสำหรับดาวน์โหลด
        stored_results = f'data:image/png;base64,{img_str}'
        stored_detections = json.dumps({
            'num_detected': num_detected,
            'class_counts': class_counts,
            'detections': detection_data,
            'confidence_threshold': confidence_threshold
        })
        
        return (summary_cards, result_image, details, '', 
                {'display': 'block'}, False, False, False, False,
                stored_results, stored_detections, toast, str(int(refresh_trigger) + 1))
        
    except Exception as e:
        error_alert = dbc.Alert([
            html.I(className="bi bi-exclamation-triangle me-2"),
            f"เกิดข้อผิดพลาดในการตรวจจับ: {str(e)}",
        ], color="danger")
        
        error_toast = dbc.Toast(
            [html.P(f"เกิดข้อผิดพลาด: {str(e)}", className="mb-0")],
            header="ข้อผิดพลาด",
            icon="danger",
            dismissable=True,
            is_open=True,
            duration=4000,
            style={"position": "fixed", "top": 20, "right": 20, "width": 350, "zIndex": 9999}
        )
        
        return (error_alert, '', '', '', {'display': 'none'}, 
                True, True, True, True, '', '', error_toast, refresh_trigger)


# ========== Callback สำหรับดาวน์โหลดภาพ ==========
@app.callback(
    Output("download-image", "data"),
    Input("download-image-btn", "n_clicks"),
    State("stored-results", "children"),
    prevent_initial_call=True
)
def download_image(n_clicks, result_img):
    """ดาวน์โหลดภาพผลลัพธ์"""
    if n_clicks and result_img:
        # แปลง base64 เป็นไฟล์
        content_type, content_string = result_img.split(',')
        decoded = base64.b64decode(content_string)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_result_{timestamp}.png"
        
        return dcc.send_bytes(decoded, filename)
    raise PreventUpdate


# ========== Callback สำหรับดาวน์โหลดรายงาน ==========
@app.callback(
    Output("download-report", "data"),
    Input("download-report-btn", "n_clicks"),
    State("stored-detections", "children"),
    prevent_initial_call=True
)
def download_report(n_clicks, detections_json):
    """ดาวน์โหลดรายงาน CSV"""
    if n_clicks and detections_json:
        detections = json.loads(detections_json)
        
        # สร้าง CSV
        csv_content = "No.,Equipment Name,Confidence (%),Position X1,Y1,X2,Y2\n"
        
        for i, det in enumerate(detections['detections'], 1):
            bbox = det['bbox']
            csv_content += f"{i},{det['class']},{det['confidence']*100:.2f},"
            csv_content += f"{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}\n"
        
        csv_content += f"\nSummary\n"
        csv_content += f"Total Equipment Detected,{detections['num_detected']}\n"
        csv_content += f"Confidence Threshold,{detections['confidence_threshold']}\n"
        csv_content += f"\nCount by Type\n"
        
        for class_name, count in detections['class_counts'].items():
            csv_content += f"{class_name},{count}\n"
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_report_{timestamp}.csv"
        
        return dict(content=csv_content, filename=filename)
    raise PreventUpdate


# ========== Callback สำหรับส่งออก PDF ==========
@app.callback(
    Output("download-pdf", "data"),
    Input("download-pdf-btn", "n_clicks"),
    [State("stored-results", "children"),
     State("stored-detections", "children")],
    prevent_initial_call=True
)
def download_pdf_report(n_clicks, result_img, detections_json):
    """สร้างและดาวน์โหลด PDF Report"""
    if not n_clicks or not detections_json:
        raise PreventUpdate
    
    try:
        detections = json.loads(detections_json)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pdf_filename = f"detection_report_{timestamp}.pdf"
        pdf_path = HISTORY_DIR / pdf_filename
        
        # สร้าง PDF
        doc = SimpleDocTemplate(str(pdf_path), pagesize=A4)
        story = []
        styles = getSampleStyleSheet()
        
        # หัวข้อ
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=rl_colors.HexColor('#1976D2'),
            spaceAfter=30,
            alignment=1  # Center
        )
        
        story.append(Paragraph("Detection Report", title_style))
        story.append(Paragraph("Electrical Pole Equipment Detection System", styles['Heading2']))
        story.append(Spacer(1, 0.3*inch))
        
        # ข้อมูลทั่วไป
        info_data = [
            ['Report Date:', datetime.now().strftime("%d/%m/%Y %H:%M:%S")],
            ['Total Equipment Detected:', str(detections['num_detected'])],
            ['Confidence Threshold:', f"{detections['confidence_threshold']*100:.0f}%"],
            ['Number of Classes:', str(len(detections['class_counts']))],
        ]
        
        info_table = Table(info_data, colWidths=[2.5*inch, 3*inch])
        info_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), rl_colors.HexColor('#E3F2FD')),
            ('TEXTCOLOR', (0, 0), (-1, -1), rl_colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
            ('GRID', (0, 0), (-1, -1), 1, rl_colors.grey)
        ]))
        
        story.append(info_table)
        story.append(Spacer(1, 0.3*inch))
        
        # ตารางสรุปแต่ละคลาส
        if detections['class_counts']:
            story.append(Paragraph("Equipment Summary by Class", styles['Heading2']))
            story.append(Spacer(1, 0.2*inch))
            
            class_data = [['Equipment Type', 'Count', 'Percentage']]
            total = detections['num_detected']
            
            for class_name, count in detections['class_counts'].items():
                percentage = (count / total * 100) if total > 0 else 0
                class_data.append([class_name, str(count), f"{percentage:.1f}%"])
            
            class_table = Table(class_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
            class_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), rl_colors.HexColor('#4CAF50')),
                ('TEXTCOLOR', (0, 0), (-1, 0), rl_colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, 0), 12),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('BACKGROUND', (0, 1), (-1, -1), rl_colors.beige),
                ('GRID', (0, 0), (-1, -1), 1, rl_colors.black)
            ]))
            
            story.append(class_table)
            story.append(Spacer(1, 0.3*inch))
        
        # รายละเอียดแต่ละอุปกรณ์
        if detections['detections']:
            story.append(Paragraph("Detailed Detection Results", styles['Heading2']))
            story.append(Spacer(1, 0.2*inch))
            
            detail_data = [['No.', 'Equipment', 'Confidence', 'Position (x1,y1,x2,y2)']]
            
            for i, det in enumerate(detections['detections'], 1):
                bbox = det['bbox']
                pos_str = f"({bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f})"
                detail_data.append([
                    str(i),
                    det['class'],
                    f"{det['confidence']*100:.1f}%",
                    pos_str
                ])
            
            detail_table = Table(detail_data, colWidths=[0.5*inch, 2*inch, 1.2*inch, 2*inch])
            detail_table.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, 0), rl_colors.HexColor('#2196F3')),
                ('TEXTCOLOR', (0, 0), (-1, 0), rl_colors.whitesmoke),
                ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
                ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
                ('FONTSIZE', (0, 0), (-1, -1), 9),
                ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
                ('GRID', (0, 0), (-1, -1), 1, rl_colors.black),
                ('ROWBACKGROUNDS', (0, 1), (-1, -1), [rl_colors.white, rl_colors.lightgrey])
            ]))
            
            story.append(detail_table)
        
        # สร้าง PDF
        doc.build(story)
        
        # ส่งไฟล์
        return dcc.send_file(str(pdf_path))
        
    except Exception as e:
        print(f"Error creating PDF: {e}")
        raise PreventUpdate


# ========== Callback สำหรับแสดง/ซ่อนกราฟ ==========
@app.callback(
    [Output('statistics-charts', 'children'),
     Output('chart-toggle', 'children')],
    Input('show-chart-btn', 'n_clicks'),
    [State('stored-detections', 'children'),
     State('chart-toggle', 'children')],
    prevent_initial_call=True
)
def toggle_charts(n_clicks, detections_json, toggle_state):
    """แสดงหรือซ่อนกราฟสถิติ"""
    if not n_clicks or not detections_json:
        raise PreventUpdate
    
    toggle_state = int(toggle_state)
    
    # Toggle state
    if toggle_state == 1:
        return '', '0'
    
    # แสดงกราฟ
    detections = json.loads(detections_json)
    class_counts = detections['class_counts']
    
    if not class_counts:
        return dbc.Alert("ไม่มีข้อมูลสำหรับสร้างกราฟ", color="warning"), '1'
    
    # สร้าง Bar Chart
    classes = list(class_counts.keys())
    counts = list(class_counts.values())
    
    bar_fig = go.Figure(data=[
        go.Bar(
            x=classes,
            y=counts,
            marker_color=CHART_COLORS[:len(classes)],
            text=counts,
            textposition='auto',
        )
    ])
    
    bar_fig.update_layout(
        title="จำนวนอุปกรณ์แต่ละประเภท",
        xaxis_title="ประเภทอุปกรณ์",
        yaxis_title="จำนวน",
        template="plotly_white",
        height=300,
        margin=dict(l=40, r=40, t=60, b=40)
    )
    
    # สร้าง Pie Chart
    pie_fig = go.Figure(data=[
        go.Pie(
            labels=classes,
            values=counts,
            marker_colors=CHART_COLORS[:len(classes)],
            textinfo='label+percent',
            hoverinfo='label+value+percent'
        )
    ])
    
    pie_fig.update_layout(
        title="สัดส่วนอุปกรณ์แต่ละประเภท",
        template="plotly_white",
        height=300,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    charts = dbc.Row([
        dbc.Col([
            dcc.Graph(figure=bar_fig, config={'displayModeBar': False})
        ], md=6),
        dbc.Col([
            dcc.Graph(figure=pie_fig, config={'displayModeBar': False})
        ], md=6),
    ], className='mb-4')
    
    return charts, '1'


# ========== Callback สำหรับแสดงประวัติ ==========
@app.callback(
    [Output('history-container', 'children'),
     Output('history-count', 'children')],
    [Input('history-refresh-trigger', 'children'),
     Input('refresh-history-btn', 'n_clicks')],
    prevent_initial_call=False
)
def display_history(refresh_trigger, refresh_clicks):
    """แสดงประวัติการตรวจจับ"""
    history = load_history()
    
    if not history:
        return dbc.Alert([
            html.I(className="bi bi-inbox me-2"),
            "ยังไม่มีประวัติการตรวจจับ"
        ], color="light"), "0"
    
    # แสดงประวัติล่าสุด 10 รายการ
    history_items = []
    for i, entry in enumerate(reversed(history[-10:]), 1):
        timestamp = datetime.fromisoformat(entry['timestamp'])
        time_str = timestamp.strftime("%d/%m/%Y %H:%M:%S")
        
        # สร้างแท็กสำหรับแต่ละประเภท
        class_badges = []
        for class_name, count in entry['class_counts'].items():
            class_badges.append(
                dbc.Badge(f"{class_name}: {count}", color="primary", className="me-1")
            )
        
        history_items.append(
            dbc.Card([
                dbc.CardBody([
                    dbc.Row([
                        dbc.Col([
                            html.Div([
                                html.I(className="bi bi-clock me-2", 
                                      style={'color': COLORS['info']}),
                                html.Strong(time_str),
                            ]),
                        ], md=4),
                        dbc.Col([
                            html.Div([
                                html.I(className="bi bi-box me-2", 
                                      style={'color': COLORS['success']}),
                                f"ตรวจพบ: ",
                                dbc.Badge(f"{entry['num_detected']}", 
                                         color="success", className="ms-1"),
                            ]),
                        ], md=3),
                        dbc.Col([
                            html.Div([
                                html.I(className="bi bi-sliders me-2", 
                                      style={'color': COLORS['warning']}),
                                f"Conf: ",
                                dbc.Badge(f"{entry['confidence_threshold']*100:.0f}%", 
                                         color="warning", className="ms-1"),
                            ]),
                        ], md=3),
                        dbc.Col([
                            html.Div([
                                dbc.Badge(f"#{len(history)-i+1}", 
                                         color="secondary"),
                            ], className='text-end'),
                        ], md=2),
                    ]),
                    html.Hr(className='my-2'),
                    html.Div(class_badges if class_badges else 
                            html.Small("ไม่พบอุปกรณ์", className='text-muted')),
                ])
            ], className="mb-2 shadow-sm")
        )
    
    return html.Div(history_items), str(len(history))


# ========== Callback สำหรับล้างประวัติ ==========
@app.callback(
    Output('history-refresh-trigger', 'children', allow_duplicate=True),
    Input('clear-history-btn', 'n_clicks'),
    State('history-refresh-trigger', 'children'),
    prevent_initial_call=True
)
def clear_history(n_clicks, refresh_trigger):
    """ล้างประวัติการตรวจจับ"""
    if n_clicks:
        save_history([])
        return str(int(refresh_trigger) + 1)
    raise PreventUpdate


# ========== Run App ==========
if __name__ == '__main__':
    print("\n" + "="*60)
    print(">> กำลังเริ่มต้น Dashboard V2 (Enhanced)...")
    print("="*60)
    print(f">> เปิดเบราว์เซอร์ที่: http://127.0.0.1:8070")
    print(f">> กด Ctrl+C เพื่อหยุดการทำงาน")
    print("\n>> ฟีเจอร์ใหม่:")
    print("   - Dark Mode Toggle")
    print("   - ภาพตัวอย่างสำหรับ Demo")
    print("   - ส่งออก PDF Report")
    print("   - กราฟสถิติ Bar & Pie Chart")
    print("   - ประวัติการตรวจจับ")
    print("   - ดาวน์โหลดภาพและรายงาน CSV")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=8070)
