import cv2
import pytesseract
import re
import numpy as np
import firebase_admin
from firebase_admin import credentials
from firebase_admin import firestore
import uuid 
from datetime import datetime

# Configure the path to the Tesseract executable
# Windows example:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# Linux/macOS: Usually not needed if Tesseract is installed in the system path

cred = credentials.Certificate("serviceAccountKey.json")
firebase_admin.initialize_app(cred)

db = firestore.client()

def get_date():
    today = datetime.now()
    month = today.month
    year = today.year
    date = today.day
    return f"{month}/{date}/{year}"

def preprocess_image_for_ocr(image_path):
    """
    Preprocess the image to improve handwriting recognition.
    """
    # Load the image
    img = cv2.imread(image_path)
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Apply Gaussian blur to reduce noise and improve OCR accuracy
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    # Apply adaptive thresholding to make the text stand out
    thresh = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    return thresh

def convert_handwriting_to_text(image_path):
    """
    Convert handwriting in an image to text using Tesseract OCR.
    """
    processed_img = preprocess_image_for_ocr(image_path)
    # Use Tesseract to convert image to string
    custom_config = r'--oem 1 --psm 6'
    text = pytesseract.image_to_string(processed_img, config=custom_config)
    return text

def clean_task_list(task_list):
    # Define the pattern to match special characters (you can adjust it as needed)
    pattern = re.compile(r'[^\w\s]', re.UNICODE)
    
    # Clean each string in the list
    cleaned_list = [pattern.sub('', task).strip() for task in task_list]
    
    return cleaned_list

def create_mask_and_crop_around_blue_border(image_path):
    # Load the image
    img = cv2.imread(image_path)
    
    # Convert BGR to HSV
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    
    # Define the range for blue color in HSV
    lower_blue = np.array([100, 100, 100])
    upper_blue = np.array([140, 255, 255])
    
    # Threshold the HSV image to get only blue colors
    mask_blue = cv2.inRange(hsv, lower_blue, upper_blue)
    
    # Find contours in the blue mask
    contours, _ = cv2.findContours(mask_blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Create an empty mask for the final result
    mask_final = np.zeros(img.shape[:2], np.uint8)
    
    if contours:
        # Find the largest contour, assuming it represents the blue border
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Find the convex hull of the largest contour to ensure the shape is closed
        hull = cv2.convexHull(largest_contour)
        
        # Draw the filled convex hull on the mask_final
        cv2.drawContours(mask_final, [hull], -1, (255), thickness=cv2.FILLED)
    
        # Use the final mask to crop the area inside the blue border
        final_img = cv2.bitwise_and(img, img, mask=mask_final)
        
        # Optionally, find the bounding rectangle of the convex hull to crop the image further
        x, y, w, h = cv2.boundingRect(hull)
        cropped_img = final_img[y:y+h, x:x+w]
        
        return cropped_img, mask_final

    return None, None

image_path = 'dataset\WIN_20240304_15_38_07_Pro.jpg'
cropped_image, mask = create_mask_and_crop_around_blue_border(image_path)

if cropped_image is not None and mask is not None:
    # Display the cropped image and the mask
    gray_img = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)

    # Apply threshold to get a harsh contrast
    # 127 is the threshold value, 255 is the max value, cv2.THRESH_BINARY is the thresholding type
    _, high_contrast_img = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)

    # Save the high contrast image
    cv2.imwrite('res.jpg', high_contrast_img)
    # cv2.imshow("Cropped Image", high_contrast_img)

    # Optionally, display the high contrast image
    # cv2.imshow("Mask", mask)
    # cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Object with blue border not found.")

# Path to the image containing handwritten notes
image_path = 'res.JPG'

# Convert handwriting to text
tasks = convert_handwriting_to_text(image_path)
tasks = tasks.split('\n')
cleaned_tasks = clean_task_list(tasks)
cleaned_tasks[:] = [x for x in cleaned_tasks if x]
    
print("Recognized Text:\n", cleaned_tasks)

for task in cleaned_tasks:
    uid = "python" + str(uuid.uuid1().int)
    task_desc = {
        'id': uid,
        'name': task,
        'completed': False,
        'timestamp': str(get_date())
    }
    update_task = db.collection("todoStorage/ja2PSZdmCOO9fXKeoYW04fJi7Ou2/tasks").document(uid)
    update_task.set(task_desc)
    
