import cv2
import pytesseract
import numpy as np

# Configure the path to the Tesseract executable as needed
# pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

def is_rectangle(contour, approximation_accuracy=0.05, min_area=2000, max_area=50000):
    area = cv2.contourArea(contour)
    if min_area < area < max_area:
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, approximation_accuracy * peri, True)
        return len(approx) == 4
    return False

def process_frame_for_ocr(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY_INV)
    return thresh

def detect_rectangle_and_recognize_text(cap):
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame from webcam. Exiting...")
            break
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edged = cv2.Canny(gray, 50, 200)
        
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for c in contours:
            if is_rectangle(c):
                processed_frame = process_frame_for_ocr(frame)
                text = pytesseract.image_to_string(processed_frame, config='--psm 6')
                if text.strip():
                    print("Recognized Text:", text)
                # break  # Stop after the first recognized rectangle
        
        cv2.imshow("Edged Frame", edged)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

def main():
    cap = cv2.VideoCapture(0)
    try:
        detect_rectangle_and_recognize_text(cap)
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
