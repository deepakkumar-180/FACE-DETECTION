# EXP12- Face Detection using Haar Cascades with OpenCV and Matplotlib
# NAME : DEEPAKKUMAR S
# REG NO : 212225230042
## Aim

To write a Python program using OpenCV to perform the following image manipulations:  
i) Extract ROI from an image.  
ii) Perform face detection using Haar Cascades in static images.  
iii) Perform eye detection in images.  
iv) Perform face detection with label in real-time video from webcam.

## Software Required

- Anaconda - Python 3.7 or above  
- OpenCV library (`opencv-python`)  
- Matplotlib library (`matplotlib`)  
- Jupyter Notebook or any Python IDE (e.g., VS Code, PyCharm)

## Algorithm

### I) Load and Display Images

- Step 1: Import necessary packages: `numpy`, `cv2`, `matplotlib.pyplot`  
- Step 2: Load grayscale images using `cv2.imread()` with flag `0`  
- Step 3: Display images using `plt.imshow()` with `cmap='gray'`

### II) Load Haar Cascade Classifiers

- Step 1: Load face and eye cascade XML files 
### III) Perform Face Detection in Images

- Step 1: Define a function `detect_face()` that copies the input image  
- Step 2: Use `face_cascade.detectMultiScale()` to detect faces  
- Step 3: Draw white rectangles around detected faces with thickness 10  
- Step 4: Return the processed image with rectangles  

### IV) Perform Eye Detection in Images

- Step 1: Define a function `detect_eyes()` that copies the input image  
- Step 2: Use `eye_cascade.detectMultiScale()` to detect eyes  
- Step 3: Draw white rectangles around detected eyes with thickness 10  
- Step 4: Return the processed image with rectangles  

### V) Display Detection Results on Images

- Step 1: Call `detect_face()` or `detect_eyes()` on loaded images  
- Step 2: Use `plt.imshow()` with `cmap='gray'` to display images with detected regions highlighted  

### VI) Perform Face Detection on Real-Time Webcam Video

- Step 1: Capture video from webcam using `cv2.VideoCapture(0)`  
- Step 2: Loop to continuously read frames from webcam  
- Step 3: Apply `detect_face()` function on each frame  
- Step 4: Display the video frame with rectangles around detected faces  
- Step 5: Exit loop and close windows when ESC key (key code 27) is pressed  
- Step 6: Release video capture and destroy all OpenCV windows  
# PROGRAM
```

import cv2
import numpy as np
import matplotlib.pyplot as plt

# Load the images
img = cv2.imread('face.png', 0)
eye_img = cv2.imread('face.png', 0)

# Display original image
plt.figure(figsize=(6, 6))
plt.imshow(img, cmap='gray')
plt.title("Original Image")
plt.axis('off')
plt.show()

# Extract ROI
roi = img[100:300, 100:300]

plt.imshow(roi, cmap='gray')
plt.title("ROI Image")
plt.axis('off')
plt.show()

# Load Haar Cascade classifiers
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_eye.xml'
)

# Face detection function
def detect_face(image):
    image = image.copy()
    faces = face_cascade.detectMultiScale(image, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x+w, y+h), 255, 10)

    return image

# Eye detection function
def detect_eyes(image):
    image = image.copy()
    eyes = eye_cascade.detectMultiScale(image, 1.3, 5)

    for (x, y, w, h) in eyes:
        cv2.rectangle(image, (x, y), (x+w, y+h), 255, 10)

    return image

# Display face detection
face_result = detect_face(img)

plt.imshow(face_result, cmap='gray')
plt.title("Face Detection")
plt.axis('off')
plt.show()

# Display eye detection
eye_result = detect_eyes(eye_img)

plt.imshow(eye_result, cmap='gray')
plt.title("Eye Detection")
plt.axis('off')
plt.show()

# Real-time face detection using webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    if not ret:
        print("Camera Not Available")
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) > 0:
        message = "FACE DETECTED SUCCESSFULLY"
    else:
        message = "NO FACE DETECTED"

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h),
                      (0, 255, 0), 2)

        cv2.putText(frame, message, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)

    cv2.imshow("Real-Time Face Detection", frame)

    # Press ESC to exit webcam
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
print("Face Detection Program Completed Successfully")

```
# OUTPUT
<img width="481" height="504" alt="download" src="https://github.com/user-attachments/assets/8f0ffe7d-8a75-4369-ae3f-f4bfdf2f9573" />
<img width="389" height="411" alt="download" src="https://github.com/user-attachments/assets/edb4591a-8bef-4274-9837-7845a05e4583" />
<img width="389" height="411" alt="download" src="https://github.com/user-attachments/assets/581efa26-ee60-42eb-b95b-2b1b024f1677" />
<img width="389" height="411" alt="download" src="https://github.com/user-attachments/assets/e4da142b-c8e9-4f93-98aa-0fcdd15372ab" />


# RESULT
Face Detection Program Completed Successfully
