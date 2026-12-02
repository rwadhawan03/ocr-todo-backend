import cv2
import numpy as np

def crop_white_object(image_path):
    # Load the image
    img = cv2.imread(image_path)
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply binary thresholding to isolate the white object
    # Assuming the white object is very bright and the background is completely black
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    
    # Find contours from the thresholded image
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Assuming the white object forms the largest contour
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Get the bounding rectangle for the largest contour
        x, y, w, h = cv2.boundingRect(largest_contour)
        
        # Crop the image to this bounding box
        cropped_img = img[y:y+h, x:x+w]
        
        return cropped_img
    
    return None

# Path to your image
image_path = 'res.jpg'
cropped_image = crop_white_object(image_path)

if cropped_image is not None:
    # Display the cropped image
    cv2.imshow("Cropped Image", cropped_image)
    cv2.waitKey(0)
    cv2.imwrite('res.JPG', cropped_image)
    cv2.destroyAllWindows()
else:
    print("White object not found.")
