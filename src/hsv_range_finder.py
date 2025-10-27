import cv2
import numpy as np

class HSVRangeFinder:
    def __init__(self):
        """Initialize HSV Range Finder"""
        self.setup_trackbars()
        
    def setup_trackbars(self):
        """Setup trackbars for HSV range adjustment"""
        cv2.namedWindow("HSV Range Finder")
        cv2.namedWindow("Controls")
        
        # Create trackbars for HSV range
        cv2.createTrackbar("Lower H", "Controls", 0, 179, lambda x: None)
        cv2.createTrackbar("Lower S", "Controls", 0, 255, lambda x: None)
        cv2.createTrackbar("Lower V", "Controls", 0, 255, lambda x: None)
        cv2.createTrackbar("Upper H", "Controls", 179, 179, lambda x: None)
        cv2.createTrackbar("Upper S", "Controls", 255, 255, lambda x: None)
        cv2.createTrackbar("Upper V", "Controls", 255, 255, lambda x: None)
        
        # Set initial values for common colors
        self.set_color_preset("blue")
        
    def set_color_preset(self, color):
        """Set trackbar values for common colors"""
        presets = {
            'blue': ([100, 50, 50], [130, 255, 255]),
            'green': ([40, 50, 50], [80, 255, 255]),
            'red': ([0, 50, 50], [10, 255, 255]),
            'yellow': ([20, 50, 50], [30, 255, 255]),
            'orange': ([10, 50, 50], [20, 255, 255]),
            'purple': ([130, 50, 50], [160, 255, 255])
        }
        
        if color in presets:
            lower, upper = presets[color]
            cv2.setTrackbarPos("Lower H", "Controls", lower[0])
            cv2.setTrackbarPos("Lower S", "Controls", lower[1])
            cv2.setTrackbarPos("Lower V", "Controls", lower[2])
            cv2.setTrackbarPos("Upper H", "Controls", upper[0])
            cv2.setTrackbarPos("Upper S", "Controls", upper[1])
            cv2.setTrackbarPos("Upper V", "Controls", upper[2])
    
    def get_hsv_range(self):
        """Get current HSV range from trackbars"""
        lower_h = cv2.getTrackbarPos("Lower H", "Controls")
        lower_s = cv2.getTrackbarPos("Lower S", "Controls")
        lower_v = cv2.getTrackbarPos("Lower V", "Controls")
        upper_h = cv2.getTrackbarPos("Upper H", "Controls")
        upper_s = cv2.getTrackbarPos("Upper S", "Controls")
        upper_v = cv2.getTrackbarPos("Upper V", "Controls")
        
        lower = np.array([lower_h, lower_s, lower_v])
        upper = np.array([upper_h, upper_s, upper_v])
        
        return lower, upper
    
    def run(self):
        """Run the HSV range finder"""
        cap = cv2.VideoCapture(0)
        
        print("HSV Range Finder")
        print("=" * 30)
        print("Instructions:")
        print("- Adjust trackbars to find optimal HSV range")
        print("- Press number keys (1-6) for color presets:")
        print("  1: Blue, 2: Green, 3: Red, 4: Yellow, 5: Orange, 6: Purple")
        print("- Press 'p' to print current HSV range")
        print("- Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            frame = cv2.resize(frame, (640, 480))
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            
            # Get current HSV range
            lower, upper = self.get_hsv_range()
            
            # Create mask
            mask = cv2.inRange(hsv, lower, upper)
            result = cv2.bitwise_and(frame, frame, mask=mask)
            
            # Stack images for display
            mask_3channel = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            display = np.hstack((frame, mask_3channel, result))
            display = cv2.resize(display, (1200, 400))
            
            # Add text
            cv2.putText(display, "Original", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, "Mask", (410, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display, "Result", (810, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Display current HSV range
            range_text = f"HSV: [{lower[0]},{lower[1]},{lower[2]}] - [{upper[0]},{upper[1]},{upper[2]}]"
            cv2.putText(display, range_text, (10, display.shape[0] - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            
            cv2.imshow("HSV Range Finder", display)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('p'):
                print(f"Current HSV Range: Lower = {lower}, Upper = {upper}")
            elif key == ord('1'):
                self.set_color_preset('blue')
            elif key == ord('2'):
                self.set_color_preset('green')
            elif key == ord('3'):
                self.set_color_preset('red')
            elif key == ord('4'):
                self.set_color_preset('yellow')
            elif key == ord('5'):
                self.set_color_preset('orange')
            elif key == ord('6'):
                self.set_color_preset('purple')
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    finder = HSVRangeFinder()
    finder.run()