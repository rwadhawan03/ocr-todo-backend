import cv2
import numpy as np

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

# Path to your image
image_path = 'dataset\WIN_20240304_16_26_17_Pro.jpg'
cropped_image, mask = create_mask_and_crop_around_blue_border(image_path)

if cropped_image is not None and mask is not None:
    # Display the cropped image and the mask
    gray_img = cv2.cvtColor(cropped_image, cv2.COLOR_BGR2GRAY)

    # Apply threshold to get a harsh contrast
    # 127 is the threshold value, 255 is the max value, cv2.THRESH_BINARY is the thresholding type
    _, high_contrast_img = cv2.threshold(gray_img, 127, 255, cv2.THRESH_BINARY)

    # Save the high contrast image
    cv2.imwrite('res.jpg', high_contrast_img)
    cv2.imshow("Cropped Image", high_contrast_img)

    # Optionally, display the high contrast image
    cv2.imshow("Mask", mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("Object with blue border not found.")
