from ultralytics import YOLO
import cv2
from mss import mss
import numpy as np

# Load a model
model = YOLO("best.pt")  # load trained YOLO model 

#vid = cv2.VideoCapture("Monster Hunter Wilds_2026.03.19-03.52.mp4")
#fps = vid.get(cv2.CAP_PROP_FPS)
#total_frames = vid.get(cv2.CAP_PROP_FRAME_COUNT)

bounding_box = {'top': 0, 'left': 0, 'width': 2560, 'height': 1440} # define boundaries of the screen capture

sct = mss() # create screen capture object


while True:
    #ret, frame = vid.read()

    #if not ret:
    #    break
    frame = sct.grab(bounding_box) # capture frame from screen capture 
    frame = np.array(frame) # convert to numPy array to use with openCV and YOLO
    frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR) # Convert from BGRA to BGR for openCV and YOLO
    contrast = 2
    brightness = -60
    augmented_frame = cv2.addWeighted(frame, contrast, np.zeros(frame.shape, frame.dtype), 0, brightness) #adjust brightness and contrast 
     
    results = model(augmented_frame, imgsz=640) # predict object id

    annotated_frame = results[0].plot() # convert result output to annotated frame with bounding box

    cv2.imshow("frame", annotated_frame) # show result

    if (cv2.waitKey(1) & 0xFF)== ord('q'): # wait for Q press in case the user wants to exit
        break

#vid.release()
cv2.destroyAllWindows()





