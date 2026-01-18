from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import cv2
import asyncio
import base64
from processing import Processor

app = FastAPI()
templates = Jinja2Templates(directory="templates")
processor = Processor()

# Global params
params = {"canny_low": 0.1, "canny_high": 0.2}

@app.get("/", response_class=HTMLResponse)
async def get(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

async def receive_params(websocket: WebSocket):
    try:
        while True:
            data = await websocket.receive_json()
            if data.get('type') == 'update_params':
                params['canny_low'] = float(data.get('canny_low', 0.1))
                params['canny_high'] = float(data.get('canny_high', 0.2))
    except Exception as e:
        print(f"Receive params error: {e}")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open video device.")
        await websocket.close()
        return

    # Set capture resolution (try 640x480, will resize later)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    receive_task = asyncio.create_task(receive_params(websocket))
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Resize for processing speed
            frame_small = cv2.resize(frame, (320, 240))
            
            # Process
            try:
                res, metrics = processor.process_frame(frame_small, params["canny_low"], params["canny_high"])
                
                # Encode JPEG
                _, buffer = cv2.imencode('.jpg', res)
                b64_img = base64.b64encode(buffer).decode('utf-8')
                
                # Calculate simple FPS
                total_ms = sum(metrics.values())
                fps_pipeline = 1000.0 / total_ms if total_ms > 0 else 0
                
                h, w = res.shape[:2]
                data = {
                    "image": b64_img,
                    "fps": fps_pipeline,
                    "resolution": f"{w}x{h}",
                    "metrics": metrics # Breakdown in ms
                }
                
                await websocket.send_json(data)
            except Exception as e:
                print(f"Processing/Sending error: {e}")
                break
            
            # Allow other tasks to run
            await asyncio.sleep(0.001)
            
            if receive_task.done():
                break
                
    except WebSocketDisconnect:
        print("Client disconnected")
    except Exception as e:
        print(f"Websocket error: {e}")
    finally:
        cap.release()
        receive_task.cancel()
