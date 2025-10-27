import cv2
import numpy as np

def demonstrate_color_spaces():
    """
    Demonstrate different color spaces and their effectiveness for color detection
    """
    cap = cv2.VideoCapture(0)
    
    print("Color Space Demonstration")
    print("=" * 30)
    print("This demo shows RGB vs HSV color spaces")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.resize(frame, (640, 480))
        
        # Convert to different color spaces
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Define blue color ranges
        # RGB range (less effective)
        lower_blue_bgr = np.array([100, 0, 0])
        upper_blue_bgr = np.array([255, 100, 100])
        
        # HSV range (more effective)
        lower_blue_hsv = np.array([100, 50, 50])
        upper_blue_hsv = np.array([130, 255, 255])
        
        # Create masks
        mask_bgr = cv2.inRange(frame, lower_blue_bgr, upper_blue_bgr)
        mask_hsv = cv2.inRange(hsv, lower_blue_hsv, upper_blue_hsv)
        
        # Apply masks
        result_bgr = cv2.bitwise_and(frame, frame, mask=mask_bgr)
        result_hsv = cv2.bitwise_and(frame, frame, mask=mask_hsv)
        
        # Create display layout
        top_row = np.hstack((frame, cv2.cvtColor(mask_bgr, cv2.COLOR_GRAY2BGR)))
        bottom_row = np.hstack((cv2.cvtColor(mask_hsv, cv2.COLOR_GRAY2BGR), result_hsv))
        display = np.vstack((top_row, bottom_row))
        
        # Add labels
        cv2.putText(display, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "BGR Mask", (650, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "HSV Mask", (10, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(display, "HSV Result", (650, 510), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Color Space Comparison", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

def demonstrate_morphological_operations():
    """
    Demonstrate the effect of morphological operations on masks
    """
    cap = cv2.VideoCapture(0)
    
    print("Morphological Operations Demo")
    print("=" * 30)
    print("Shows effect of erosion and dilation on color masks")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame = cv2.resize(frame, (640, 480))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Create mask for blue objects
        lower_blue = np.array([100, 50, 50])
        upper_blue = np.array([130, 255, 255])
        mask = cv2.inRange(hsv, lower_blue, upper_blue)
        
        # Apply morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask_eroded = cv2.erode(mask, kernel, iterations=1)
        mask_dilated = cv2.dilate(mask, kernel, iterations=1)
        mask_opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask_closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Create display
        row1 = np.hstack((mask, mask_eroded))
        row2 = np.hstack((mask_dilated, mask_opening))
        display = np.vstack((row1, row2))
        
        # Add labels
        cv2.putText(display, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, "Eroded", (330, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, "Dilated", (10, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, "Opening", (330, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        cv2.imshow("Morphological Operations", display)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Choose demonstration:")
    print("1. Color Spaces (RGB vs HSV)")
    print("2. Morphological Operations")
    
    choice = input("Enter choice (1 or 2): ")
    
    if choice == "1":
        demonstrate_color_spaces()
    elif choice == "2":
        demonstrate_morphological_operations()
    else:
        print("Invalid choice!")