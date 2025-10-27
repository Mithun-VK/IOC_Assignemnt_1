import cv2
import numpy as np
from collections import deque
import argparse

class ColorTracker:
    def __init__(self, buffer_size=64):
        """
        Initialize the color tracker
        
        Args:
            buffer_size (int): Size of the trajectory buffer
        """
        self.buffer_size = buffer_size
        self.pts = deque(maxlen=buffer_size)
        self.counter = 0
        
        # Default HSV color ranges for different colors
        self.color_ranges = {
            'blue': ([100, 50, 50], [130, 255, 255]),
            'green': ([40, 50, 50], [80, 255, 255]),
            'red': ([0, 50, 50], [10, 255, 255]),
            'yellow': ([20, 50, 50], [30, 255, 255]),
            'orange': ([10, 50, 50], [20, 255, 255]),
            'purple': ([130, 50, 50], [160, 255, 255])
        }
        
    def detect_and_track(self, frame, color='blue'):
        """
        Detect and track colored objects in the frame
        
        Args:
            frame: Input frame from video
            color: Color to track ('blue', 'green', 'red', etc.)
            
        Returns:
            processed_frame: Frame with tracking visualization
            center: Center coordinates of tracked object
        """
        # Convert BGR to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Get color range
        if color in self.color_ranges:
            lower, upper = self.color_ranges[color]
        else:
            # Default to blue if color not found
            lower, upper = self.color_ranges['blue']
            
        lower = np.array(lower)
        upper = np.array(upper)
        
        # Create mask and remove noise
        mask = cv2.inRange(hsv, lower, upper)
        mask = cv2.erode(mask, None, iterations=2)
        mask = cv2.dilate(mask, None, iterations=2)
        
        # Find contours
        contours = cv2.findContours(mask.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = contours[0] if len(contours) == 2 else contours[1]
        center = None
        
        # Only proceed if at least one contour was found
        if len(contours) > 0:
            # Find the largest contour
            c = max(contours, key=cv2.contourArea)
            
            # Calculate minimum enclosing circle and centroid
            ((x, y), radius) = cv2.minEnclosingCircle(c)
            M = cv2.moments(c)
            
            if M["m00"] != 0:
                center = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"]))
                
                # Only proceed if the radius meets a minimum size
                if radius > 10:
                    # Draw the circle and centroid
                    cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)
                    cv2.circle(frame, center, 5, (0, 0, 255), -1)
                    
                    # Add center to trajectory
                    self.pts.appendleft(center)
                    
                    # Draw bounding rectangle
                    x, y, w, h = cv2.boundingRect(c)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    
                    # Add label
                    cv2.putText(frame, f'{color.capitalize()} Object', (x, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Update counter
        self.counter += 1
        
        return frame, center, mask
    
    def draw_trajectory(self, frame):
        """
        Draw the trajectory of the tracked object
        
        Args:
            frame: Frame to draw trajectory on
        """
        # Loop over the set of tracked points
        for i in range(1, len(self.pts)):
            # If either of the tracked points are None, ignore them
            if self.pts[i - 1] is None or self.pts[i] is None:
                continue
                
            # Compute the thickness of the line and draw the connecting lines
            thickness = int(np.sqrt(self.buffer_size / float(i + 1)) * 2.5)
            cv2.line(frame, self.pts[i - 1], self.pts[i], (0, 0, 255), thickness)
        
        return frame
    
    def reset_trajectory(self):
        """Reset the trajectory points"""
        self.pts.clear()
        self.counter = 0

def main():
    """Main function to run the color tracker"""
    # Construct argument parser
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--video", help="path to the (optional) video file")
    ap.add_argument("-b", "--buffer", type=int, default=64, help="max buffer size")
    ap.add_argument("-c", "--color", default="blue", help="color to track")
    args = vars(ap.parse_args())
    
    # Initialize the tracker
    tracker = ColorTracker(buffer_size=args["buffer"])
    
    # Initialize video capture
    if not args.get("video", False):
        vs = cv2.VideoCapture(0)  # Use webcam
    else:
        vs = cv2.VideoCapture(args["video"])  # Use video file
    
    print(f"Tracking {args['color']} objects...")
    print("Press 'q' to quit, 'r' to reset trajectory, 'c' to change color")
    
    # Available colors for switching
    colors = list(tracker.color_ranges.keys())
    current_color_idx = colors.index(args["color"]) if args["color"] in colors else 0
    current_color = colors[current_color_idx]
    
    while True:
        # Read frame
        ret, frame = vs.read()
        if not ret:
            break
            
        # Resize frame for better performance
        frame = cv2.resize(frame, (600, 450))
        
        # Detect and track objects
        frame, center, mask = tracker.detect_and_track(frame, current_color)
        
        # Draw trajectory
        frame = tracker.draw_trajectory(frame)
        
        # Add instructions
        cv2.putText(frame, f"Tracking: {current_color.upper()}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q':quit, 'r':reset, 'c':change color", (10, frame.shape[0] - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Show frames
        cv2.imshow("Color Tracking", frame)
        cv2.imshow("Mask", mask)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord("q"):
            break
        elif key == ord("r"):
            tracker.reset_trajectory()
            print("Trajectory reset!")
        elif key == ord("c"):
            current_color_idx = (current_color_idx + 1) % len(colors)
            current_color = colors[current_color_idx]
            tracker.reset_trajectory()
            print(f"Switched to tracking: {current_color}")
    
    # Cleanup
    vs.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()