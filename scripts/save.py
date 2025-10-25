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

# ========== โหลดโมเดล ==========
MODEL_PATH = "runs/detect/train2/weights/best.pt"
print(f"กำลังโหลดโมเดล YOLO v11...")
model = YOLO(MODEL_PATH)
print(f"✓ โหลดโมเดลสำเร็จ!")
print(f"✓ จำนวนคลาส: {len(model.names)}")
print(f"✓ รายชื่อคลาส: {list(model.names.values())}")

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
                "อัปโหลดภาพเสาไฟฟ้า → กดปุ่ม 'ตรวจจับอุปกรณ์' → ดูผลลัพธ์ที่ตรวจจับได้",
            ], color="info", className="mb-4"),
        ])
    ]),
    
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
    
    # Hidden Divs for storing data
    html.Div(id='stored-image', style={'display': 'none'}),
    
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
     Output('loading-output', 'children')],
    Input('detect-button', 'n_clicks'),
    State('stored-image', 'children'),
    prevent_initial_call=True
)
def detect_equipment(n_clicks, image_data):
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
        results = model(img_bgr, conf=0.25)
        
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
        for box in boxes:
            class_id = int(box.cls[0].item())
            class_name = model.names[class_id]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        # สร้างการ์ดสถิติ
        summary_cards = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H2(num_detected, className='text-center mb-0', 
                               style={'color': COLORS['success'], 'fontWeight': 'bold'}),
                        html.P('อุปกรณ์ที่ตรวจพบ', className='text-center text-muted small mb-0'),
                    ])
                ], className='shadow-sm', style={'backgroundColor': '#E8F5E9'}),
            ], md=6),
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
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
                "ไม่พบอุปกรณ์ในภาพ",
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
        
        return summary_cards, result_image, details, ''
        
    except Exception as e:
        error_alert = dbc.Alert([
            html.I(className="fas fa-exclamation-triangle me-2"),
            f"เกิดข้อผิดพลาดในการตรวจจับ: {str(e)}",
        ], color="danger")
        return error_alert, '', '', ''


# ========== Run App ==========
if __name__ == '__main__':
    print("\n" + "="*60)
    print("🚀 กำลังเริ่มต้น Dashboard...")
    print("="*60)
    print(f"📱 เปิดเบราว์เซอร์ที่: http://127.0.0.1:8060")
    print(f"⚡ กด Ctrl+C เพื่อหยุดการทำงาน")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=8060)
