from ultralytics import YOLO
import torch


if __name__ == '__main__':
    model = YOLO('yolov8n-seg.pt') 

    
    model.train(
        data='data.yaml',    
        epochs=50,           
        imgsz=640,           
        batch=2,            
        device=0,            
        workers=0,           
        project='runs/segment', 
        name='maskeleme_projesi',
        exist_ok=True
    )