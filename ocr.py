import cv2
import pytesseract
import re

# Configure the path to the Tesseract executable
# Windows example:
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
# Linux/macOS: Usually not needed if Tesseract is installed in the system path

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

# Path to the image containing handwritten notes
image_path = 'res.JPG'

# Convert handwriting to text
tasks = convert_handwriting_to_text(image_path)
tasks = tasks.split('\n')
cleaned_tasks = clean_task_list(tasks)
cleaned_tasks[:] = [x for x in cleaned_tasks if x]
    
print("Recognized Text:\n", cleaned_tasks)
