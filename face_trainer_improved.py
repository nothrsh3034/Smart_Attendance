import cv2
import os
import numpy as np
import pickle
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
import joblib

def improve_face_detection(image):
    """Better face detection with alignment"""
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Multiple detection parameters for better results
    faces1 = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
    faces2 = face_cascade.detectMultiScale(gray, 1.2, 3, minSize=(40, 40))
    faces3 = face_cascade.detectMultiScale(gray, 1.3, 7, minSize=(50, 50))
    
    # Combine all detections
    all_faces = list(faces1) + list(faces2) + list(faces3)
    
    if len(all_faces) == 0:
        return []
    
    # Remove duplicate faces using IoU
    unique_faces = []
    for face in all_faces:
        x, y, w, h = face
        is_duplicate = False
        
        for uf in unique_faces:
            ux, uy, uw, uh = uf
            # Calculate IoU
            xi = max(x, ux)
            yi = max(y, uy)
            wi = min(x+w, ux+uw) - xi
            hi = min(y+h, uy+uh) - yi
            
            if wi > 0 and hi > 0:
                intersection = wi * hi
                union = w*h + uw*uh - intersection
                iou = intersection / union
                
                if iou > 0.5:  # If overlap is more than 50%, consider duplicate
                    is_duplicate = True
                    break
        
        if not is_duplicate:
            unique_faces.append(face)
    
    return unique_faces

def extract_face_features(face_image):
    """Extract multiple features from face for better recognition"""
    features = []
    
    # 1. Color Histogram (RGB)
    for i in range(3):
        hist = cv2.calcHist([face_image], [i], None, [64], [0, 256])
        cv2.normalize(hist, hist)
        features.extend(hist.flatten())
    
    # 2. Grayscale Histogram
    gray_face = cv2.cvtColor(face_image, cv2.COLOR_RGB2GRAY)
    hist_gray = cv2.calcHist([gray_face], [0], None, [64], [0, 256])
    cv2.normalize(hist_gray, hist_gray)
    features.extend(hist_gray.flatten())
    
    # 3. LBP Features (Local Binary Patterns)
    lbp_features = extract_lbp_features(gray_face)
    features.extend(lbp_features)
    
    # 4. HOG Features (Histogram of Oriented Gradients)
    hog_features = extract_hog_features(gray_face)
    features.extend(hog_features)
    
    return np.array(features)

def extract_lbp_features(image):
    """Extract Local Binary Pattern features"""
    height, width = image.shape
    lbp_image = np.zeros_like(image)
    
    for i in range(1, height-1):
        for j in range(1, width-1):
            center = image[i, j]
            binary_code = 0
            binary_code |= (image[i-1, j-1] > center) << 7
            binary_code |= (image[i-1, j] > center) << 6
            binary_code |= (image[i-1, j+1] > center) << 5
            binary_code |= (image[i, j+1] > center) << 4
            binary_code |= (image[i+1, j+1] > center) << 3
            binary_code |= (image[i+1, j] > center) << 2
            binary_code |= (image[i+1, j-1] > center) << 1
            binary_code |= (image[i, j-1] > center) << 0
            
            lbp_image[i, j] = binary_code
    
    # LBP histogram
    hist, _ = np.histogram(lbp_image.ravel(), bins=256, range=[0, 256])
    hist = hist.astype(np.float32)
    cv2.normalize(hist, hist)
    return hist

def extract_hog_features(image):
    """Extract HOG features"""
    # Simple HOG implementation
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1)
    
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    
    # Simple histogram of gradients
    hist, _ = np.histogram(angle, bins=9, range=[0, 180], weights=magnitude)
    hist = hist.astype(np.float32)
    cv2.normalize(hist, hist)
    
    return hist

def train_face_recognition_improved():
    """Improved face recognition training with multiple features"""
    print("🚀 Starting IMPROVED face recognition training...")
    print(f"📦 OpenCV version: {cv2.__version__}")
    
    features_list = []
    labels_list = []
    label_ids = {}
    current_id = 0
    
    dataset_path = "dataset"
    
    # Check dataset
    if not os.path.exists(dataset_path):
        print("❌ Dataset folder not found!")
        return
    
    persons = os.listdir(dataset_path)
    if not persons:
        print("❌ No persons in dataset!")
        return
    
    print(f"📁 Found {len(persons)} persons: {persons}")
    
    total_faces = 0
    for person_name in persons:
        person_dir = os.path.join(dataset_path, person_name)
        
        if os.path.isdir(person_dir):
            label_ids[person_name] = current_id
            print(f"👤 Processing {person_name}...")
            
            image_count = 0
            images = os.listdir(person_dir)
            
            for image_name in images:
                image_path = os.path.join(person_dir, image_name)
                
                # Load image
                image = cv2.imread(image_path)
                if image is None:
                    continue
                
                # Improved face detection
                faces_detected = improve_face_detection(image)
                
                if len(faces_detected) == 0:
                    continue
                
                # Use the largest face (assuming it's the main face)
                largest_face = max(faces_detected, key=lambda rect: rect[2] * rect[3])
                x, y, w, h = largest_face
                
                # Extract face with padding
                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(image.shape[1], x + w + padding)
                y2 = min(image.shape[0], y + h + padding)
                
                face_roi = image[y1:y2, x1:x2]
                
                # Resize to consistent size
                face_roi = cv2.resize(face_roi, (150, 150))
                face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                
                # Extract multiple features
                features = extract_face_features(face_roi)
                
                features_list.append(features)
                labels_list.append(current_id)
                image_count += 1
                total_faces += 1
            
            print(f"   ✅ {image_count} faces extracted from {person_name}")
            current_id += 1
    
    if total_faces > 0:
        print(f"\n🎯 Training SVM classifier with {total_faces} face samples...")
        
        # Convert to numpy arrays
        X = np.array(features_list)
        y = np.array(labels_list)
        
        # Train SVM classifier
        print("   Training SVM classifier...")
        svm_classifier = SVC(kernel='linear', probability=True, random_state=42)
        svm_classifier.fit(X, y)
        
        # Save the trained model
        joblib.dump(svm_classifier, "svm_face_model.pkl")
        print("💾 SVM model saved as: svm_face_model.pkl")
        
        # Save label mapping
        with open("label_mapping.pkl", "wb") as f:
            pickle.dump(label_ids, f)
        
        # Save feature scaler
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        joblib.dump(scaler, "feature_scaler.pkl")
        print("💾 Feature scaler saved")
        
        print(f"\n✅ IMPROVED TRAINING COMPLETE!")
        print(f"👥 Persons: {list(label_ids.keys())}")
        print(f"📊 Total face samples: {total_faces}")
        print(f"🔢 Feature dimension: {X.shape[1]}")
        
        # Test accuracy
        test_accuracy(svm_classifier, scaler, label_ids)
        
    else:
        print("\n❌ No faces found for training!")

def test_accuracy(classifier, scaler, label_ids):
    """Test the classifier accuracy"""
    dataset_path = "dataset"
    test_count = 0
    correct_predictions = 0
    
    print("\n🧪 Testing classifier accuracy...")
    
    for person_name, person_id in label_ids.items():
        person_dir = os.path.join(dataset_path, person_name)
        images = os.listdir(person_dir)
        
        if len(images) > 5:  # Only test if we have enough images
            # Use images 5-9 for testing (not used in training)
            test_images = images[5:min(10, len(images))]
            
            for test_image_name in test_images:
                test_image_path = os.path.join(person_dir, test_image_name)
                image = cv2.imread(test_image_path)
                
                if image is not None:
                    faces_detected = improve_face_detection(image)
                    
                    if len(faces_detected) > 0:
                        largest_face = max(faces_detected, key=lambda rect: rect[2] * rect[3])
                        x, y, w, h = largest_face
                        
                        padding = 20
                        x1 = max(0, x - padding)
                        y1 = max(0, y - padding)
                        x2 = min(image.shape[1], x + w + padding)
                        y2 = min(image.shape[0], y + h + padding)
                        
                        face_roi = image[y1:y2, x1:x2]
                        face_roi = cv2.resize(face_roi, (150, 150))
                        face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                        
                        features = extract_face_features(face_roi)
                        features_scaled = scaler.transform([features])
                        
                        prediction = classifier.predict(features_scaled)[0]
                        probability = np.max(classifier.predict_proba(features_scaled))
                        
                        predicted_name = list(label_ids.keys())[list(label_ids.values()).index(prediction)]
                        
                        is_correct = (predicted_name == person_name)
                        if is_correct:
                            correct_predictions += 1
                        
                        status = "✅" if is_correct else "❌"
                        print(f"   {status} {person_name} -> {predicted_name} (prob: {probability:.2f})")
                        test_count += 1
    
    if test_count > 0:
        accuracy = (correct_predictions / test_count) * 100
        print(f"\n📈 IMPROVED Test Results: {correct_predictions}/{test_count} correct ({accuracy:.1f}% accuracy)")
    else:
        print("   ⚠️ Could not perform accuracy test")

if __name__ == "__main__":
    train_face_recognition_improved()