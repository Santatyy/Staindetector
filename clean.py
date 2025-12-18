import cv2
import numpy as np
import matplotlib.pyplot as plt

class CleanlinessDetector:
    def __init__(self, image_path):
        self.image_path = image_path
        self.img = cv2.imread(image_path)
        if self.img is None:
            raise ValueError(f"Error: Image '{image_path}' not found. Please check the file name and folder.")
        
    def process(self):
        gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        binary_adaptive = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )
        
        kernel = np.ones((3,3), np.uint8)
        cleaned_mask = cv2.morphologyEx(binary_adaptive, cv2.MORPH_OPEN, kernel, iterations=1)
        
        return cleaned_mask

    def calculate_score(self, mask):
        dirty_pixels = cv2.countNonZero(mask)
        total_pixels = mask.shape[0] * mask.shape[1]
        
        dirty_percentage = (dirty_pixels / total_pixels) * 100
        clean_percentage = 100 - dirty_percentage
        
        return clean_percentage, dirty_percentage

    def visualize(self, mask):
        plt.figure(figsize=(10, 5))
        
        plt.subplot(1, 2, 1)
        plt.title("Original Image")
        plt.imshow(cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        
        plt.subplot(1, 2, 2)
        plt.title("Defect Detection Mask (Adaptive)")
        plt.imshow(mask, cmap='gray')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    try:
        target_image = "testimage2.png" 
        
        print(f"Processing image: {target_image}...")
        detector = CleanlinessDetector(target_image)
        result_mask = detector.process()
        clean_pct, dirty_pct = detector.calculate_score(result_mask)

        print(f"--- Analysis Result ---")
        print(f"Cleanliness Score: {clean_pct:.2f}%")
        print(f"Contamination: {dirty_pct:.2f}%")
        
        detector.visualize(result_mask)

    except Exception as e:
        print(f"Something went wrong: {e}")