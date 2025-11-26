import cv2
import os

# Create dataset folder if not exists
if not os.path.exists('dataset'):
    os.makedirs('dataset')

def capture_images():
    cam = cv2.VideoCapture(0)
    name = input("Enter your name: ").strip()
    
    # Create person folder
    person_path = f'dataset/{name}'
    if not os.path.exists(person_path):
        os.makedirs(person_path)
    
    print("Press SPACE to capture image, ESC to exit")
    count = 0
    
    while True:
        ret, frame = cam.read()
        if not ret:
            print("Error: Camera not found!")
            break
            
        # Show preview
        cv2.imshow("Capture Images - Press SPACE to click, ESC to exit", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == 32:  # SPACE key
            img_name = f"{person_path}/img_{count}.jpg"
            cv2.imwrite(img_name, frame)
            print(f"✅ Image {count+1} saved!")
            count += 1
            
        elif key == 27:  # ESC key
            break
            
        if count >= 30:  # 30 images enough for training
            print("🎉 30 images captured successfully!")
            break
    
    cam.release()
    cv2.destroyAllWindows()
    print(f"📁 Images saved in: {person_path}")

if __name__ == "__main__":
    capture_images()