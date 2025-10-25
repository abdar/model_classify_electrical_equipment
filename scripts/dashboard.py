"""
Electrical Pole Equipment Detection Dashboard
แดชบอร์ดสำหรับอัปโหลดภาพและตรวจจับอุปกรณ์บนเสาไฟฟ้า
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

# ========== โหลดโมเดล ==========
MODEL_PATH = "runs/detect/train2/weights/best.pt"
print(f"กำลังโหลดโมเดล YOLO v11...")
model = YOLO(MODEL_PATH)
print(f"✓ โหลดโมเดลสำเร็จ!")
print(f"✓ จำนวนคลาส: {len(model.names)}")
print(f"✓ รายชื่อคลาส: {list(model.names.values())}")

# ========== สร้างโฟลเดอร์สำหรับบันทึก ==========
HISTORY_DIR = Path("dashboard_history")
HISTORY_DIR.mkdir(exist_ok=True)
HISTORY_FILE = HISTORY_DIR / "detection_history.json"

# โหลดประวัติ
def load_history():
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w', encoding='utf-8') as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

# ========== สร้าง Dash App ==========
app = dash.Dash(
    __name__,
    external_stylesheets=[dbc.themes.BOOTSTRAP, dbc.icons.FONT_AWESOME],
    suppress_callback_exceptions=True
)

app.title = "ระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า | YOLO v11"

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

# สีสำหรับกราฟ
CHART_COLORS = px.colors.qualitative.Set3

# ========== Layout ==========
app.layout = dbc.Container([
    # Header
    dbc.Row([
        dbc.Col([
            html.Div([
                html.I(className="fas fa-bolt me-3", style={'fontSize': '2.5rem', 'color': COLORS['warning']}),
                html.H1("ระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า", 
                       className="d-inline-block align-middle mb-0",
                       style={'color': COLORS['primary'], 'fontWeight': 'bold'}),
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
                html.I(className="fas fa-info-circle me-2"),
                html.Strong("วิธีการใช้งาน: "),
                "อัปโหลดภาพเสาไฟฟ้า → ปรับค่า Confidence → กดปุ่ม 'ตรวจจับอุปกรณ์' → ดูผลลัพธ์และดาวน์โหลดรายงาน",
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
                    html.I(className="fas fa-upload me-2"),
                    html.Strong("อัปโหลดภาพ")
                ], style={'backgroundColor': COLORS['primary'], 'color': 'white'}),
                dbc.CardBody([
                    dcc.Upload(
                        id='upload-image',
                        children=html.Div([
                            html.I(className="fas fa-cloud-upload-alt", 
                                  style={'fontSize': '4rem', 'color': COLORS['primary']}),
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
                    
                    # Confidence Threshold Slider
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-sliders-h me-2"),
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
                            html.I(className="fas fa-image me-2"),
                            "ภาพต้นฉบับ"
                        ], className='mt-4 mb-3'),
                        html.Div(id='original-image-container'),
                    ]),
                    
                    # ปุ่มตรวจจับ
                    dbc.Button([
                        html.I(className="fas fa-search me-2"),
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
                    html.I(className="fas fa-chart-bar me-2"),
                    html.Strong("ผลการตรวจจับ")
                ], style={'backgroundColor': COLORS['success'], 'color': 'white'}),
                dbc.CardBody([
                    # สถิติสรุป
                    html.Div(id='detection-summary', className='mb-4'),
                    
                    # ปุ่มดาวน์โหลดและดูกราฟ
                    html.Div([
                        dbc.ButtonGroup([
                            dbc.Button([
                                html.I(className="fas fa-download me-2"),
                                "ดาวน์โหลดภาพ"
                            ], id='download-image-btn', color='primary', 
                               size='sm', disabled=True),
                            dbc.Button([
                                html.I(className="fas fa-file-excel me-2"),
                                "ดาวน์โหลดรายงาน"
                            ], id='download-report-btn', color='success', 
                               size='sm', disabled=True),
                            dbc.Button([
                                html.I(className="fas fa-chart-pie me-2"),
                                "ดูกราฟ"
                            ], id='show-chart-btn', color='info', 
                               size='sm', disabled=True),
                        ], className='w-100 mb-3'),
                        dcc.Download(id="download-image"),
                        dcc.Download(id="download-report"),
                    ], id='download-buttons-container', style={'display': 'none'}),
                    
                    # กราฟสถิติ
                    html.Div(id='statistics-charts', className='mb-4'),
                    
                    # ภาพผลลัพธ์
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-crosshairs me-2"),
                            "ภาพผลลัพธ์"
                        ], className='mb-3'),
                        html.Div(id='result-image-container'),
                    ]),
                    
                    html.Hr(className='my-4'),
                    
                    # รายละเอียดการตรวจจับ
                    html.Div([
                        html.H6([
                            html.I(className="fas fa-list me-2"),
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
                    html.I(className="fas fa-history me-2"),
                    html.Strong("ประวัติการตรวจจับ"),
                    dbc.Badge(id='history-count', className='ms-2', color='info'),
                    dbc.Button([
                        html.I(className="fas fa-sync-alt")
                    ], id='refresh-history-btn', color='light', size='sm', 
                       className='ms-auto', style={'float': 'right'}),
                ], style={'backgroundColor': COLORS['info'], 'color': 'white'}),
                dbc.CardBody([
                    html.Div(id='history-container'),
                    dbc.Button([
                        html.I(className="fas fa-trash me-2"),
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
    
    # Footer
    html.Hr(className='mt-5'),
    dbc.Row([
        dbc.Col([
            html.P([
                html.I(className="fas fa-graduation-cap me-2"),
                "โครงงานระบบตรวจจับอุปกรณ์บนเสาไฟฟ้า ",
            ], className='text-center text-muted small'),
            html.P([
                html.I(className="fas fa-brain me-2"),
                "Powered by YOLO v11 & Ultralytics",
            ], className='text-center text-muted small'),
        ])
    ], className='mb-4'),
    
], fluid=True, style={'backgroundColor': '#FAFAFA', 'minHeight': '100vh', 'padding': '20px'})


# ========== Callbacks ==========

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
            html.I(className="fas fa-check-circle me-2"),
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
            html.I(className="fas fa-exclamation-triangle me-2"),
            f"เกิดข้อผิดพลาด: {str(e)}",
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
                        html.I(className="fas fa-cube fa-2x mb-2", 
                              style={'color': COLORS['success']}),
                        html.H2(num_detected, className='text-center mb-0', 
                               style={'color': COLORS['success'], 'fontWeight': 'bold'}),
                        html.P('อุปกรณ์ที่ตรวจพบ', className='text-center text-muted small mb-0'),
                    ])
                ], className='shadow-sm', style={'backgroundColor': '#E8F5E9'}),
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.I(className="fas fa-list fa-2x mb-2", 
                              style={'color': COLORS['info']}),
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
                html.I(className="fas fa-info-circle me-2"),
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
                                        html.I(className="fas fa-cube me-2", 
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
                                        html.I(className="fas fa-map-marker-alt me-1"),
                                        f"ตำแหน่ง: ({x1:.0f}, {y1:.0f}) → ({x2:.0f}, {y2:.0f})"
                                    ], className="text-muted d-block mt-2"),
                                    
                                    html.Small([
                                        html.I(className="fas fa-ruler-combined me-1"),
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
            [html.P(f"✓ ตรวจพบอุปกรณ์ {num_detected} รายการ", className="mb-0")],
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
                {'display': 'block'}, False, False, False,
                stored_results, stored_detections, toast, str(int(refresh_trigger) + 1))
        
    except Exception as e:
        error_alert = dbc.Alert([
            html.I(className="fas fa-exclamation-triangle me-2"),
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
                True, True, True, '', '', error_toast, refresh_trigger)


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
        csv_content = "ลำดับ,ชื่ออุปกรณ์,ความมั่นใจ (%),ตำแหน่ง X1,Y1,X2,Y2\n"
        
        for i, det in enumerate(detections['detections'], 1):
            bbox = det['bbox']
            csv_content += f"{i},{det['class']},{det['confidence']*100:.2f},"
            csv_content += f"{bbox[0]:.0f},{bbox[1]:.0f},{bbox[2]:.0f},{bbox[3]:.0f}\n"
        
        csv_content += f"\nสรุป\n"
        csv_content += f"จำนวนอุปกรณ์ทั้งหมด,{detections['num_detected']}\n"
        csv_content += f"Confidence Threshold,{detections['confidence_threshold']}\n"
        csv_content += f"\nจำนวนแต่ละประเภท\n"
        
        for class_name, count in detections['class_counts'].items():
            csv_content += f"{class_name},{count}\n"
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"detection_report_{timestamp}.csv"
        
        return dict(content=csv_content, filename=filename)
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
            html.I(className="fas fa-inbox me-2"),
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
                                html.I(className="fas fa-clock me-2", 
                                      style={'color': COLORS['info']}),
                                html.Strong(time_str),
                            ]),
                        ], md=4),
                        dbc.Col([
                            html.Div([
                                html.I(className="fas fa-cube me-2", 
                                      style={'color': COLORS['success']}),
                                f"ตรวจพบ: ",
                                dbc.Badge(f"{entry['num_detected']}", 
                                         color="success", className="ms-1"),
                            ]),
                        ], md=3),
                        dbc.Col([
                            html.Div([
                                html.I(className="fas fa-sliders-h me-2", 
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
    print("🚀 กำลังเริ่มต้น Dashboard...")
    print("="*60)
    print(f"📱 เปิดเบราว์เซอร์ที่: http://127.0.0.1:8070")
    print(f"⚡ กด Ctrl+C เพื่อหยุดการทำงาน")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=8070)
