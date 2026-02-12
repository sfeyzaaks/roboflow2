from ultralytics import YOLO
import cv2

model_yolu = 'runs/segment/runs/segment/maskeleme_projesi/weights/best.pt'
model = YOLO(model_yolu)


resim_yolu = 'indir2.jpg' 
img = cv2.imread(resim_yolu)

results = model.predict(
    source=resim_yolu,
    conf=0.2,      
    save=True,     
    line_width=2,  
    show=True      
)
cv2.imshow("sonuç", results[0].plot())
cv2.waitKey(0)
