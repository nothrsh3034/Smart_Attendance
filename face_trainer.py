import cv2
import os
import numpy as np
import pickle

def train_face_recognition():
    """Train face recognition using simple template matching"""
    print("🚀 Starting face recognition training...")
    print(f"📦 OpenCV version: {cv2.__version__}")
    
    # Use simple Haar cascade for face detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    
    faces = []
    labels = []
    label_ids = {}
    current_id = 0
    
    dataset_path = "dataset"
    
    # Check dataset
    if not os.path.exists(dataset_path):
        print("❌ Dataset folder not found!")
        print("💡 Please run: python data_collection.py")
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
                    print(f"   ⚠️ Cannot read: {image_name}")
                    continue
                
                # Convert to grayscale for face detection
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                
                # Detect faces using Haar cascade
                faces_detected = face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.1, 
                    minNeighbors=5, 
                    minSize=(30, 30)
                )
                
                if len(faces_detected) == 0:
                    print(f"   ⚠️ No face detected in: {image_name}")
                    continue
                
                for (x, y, w, h) in faces_detected:
                    # Extract face region from original color image
                    face_roi = image[y:y+h, x:x+w]
                    
                    # Resize to consistent size (important for matching)
                    face_roi = cv2.resize(face_roi, (100, 100))
                    
                    # Convert to RGB (better for display and processing)
                    face_roi = cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB)
                    
                    # Add to training data
                    faces.append(face_roi)
                    labels.append(current_id)
                    image_count += 1
                    total_faces += 1
            
            print(f"   ✅ {image_count} faces extracted from {person_name}")
            current_id += 1
    
    if total_faces > 0:
        print(f"\n🎯 Training completed!")
        print(f"📊 Total faces collected: {total_faces}")
        
        # Save training data
        training_data = {
            'faces': faces,
            'labels': labels,
            'label_mapping': label_ids
        }
        
        with open("face_training_data.pkl", "wb") as f:
            pickle.dump(training_data, f)
        
        print("💾 Training data saved as: face_training_data.pkl")
        
        # Save label mapping separately
        with open("label_mapping.pkl", "wb") as f:
            pickle.dump(label_ids, f)
        
        print("💾 Label mapping saved as: label_mapping.pkl")
        
        print(f"\n✅ TRAINING COMPLETE!")
        print(f"👥 Persons trained: {list(label_ids.keys())}")
        print(f"📊 Total face samples: {total_faces}")
        
        # Test the trained data
        print("\n🧪 Testing with sample images...")
        test_training(faces, labels, label_ids, face_cascade)
        
    else:
        print("\n❌ No faces found for training!")
        print("💡 Make sure:")
        print("   - Images contain clear, front-facing faces")
        print("   - Good lighting in images")
        print("   - Each person has 20+ images")

def test_training(faces, labels, label_ids, face_cascade):
    """Test the trained data with sample images"""
    dataset_path = "dataset"
    test_count = 0
    correct_predictions = 0
    
    print("   Testing recognition accuracy...")
    
    for person_name, person_id in label_ids.items():
        person_dir = os.path.join(dataset_path, person_name)
        images = os.listdir(person_dir)
        
        if images:
            # Test with a sample image (not the first one to avoid overfitting)
            test_image_idx = min(5, len(images) - 1)  # Use 5th image for testing
            test_image_path = os.path.join(person_dir, images[test_image_idx])
            image = cv2.imread(test_image_path)
            
            if image is not None:
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
                faces_detected = face_cascade.detectMultiScale(gray, 1.1, 5)
                
                if len(faces_detected) > 0:
                    x, y, w, h = faces_detected[0]
                    test_face = image[y:y+h, x:x+w]
                    test_face = cv2.resize(test_face, (100, 100))
                    test_face = cv2.cvtColor(test_face, cv2.COLOR_BGR2RGB)
                    
                    # Simple template matching
                    best_match = "Unknown"
                    best_similarity = 0
                    
                    for i, trained_face in enumerate(faces):
                        if labels[i] == person_id:  # Only compare with same person
                            # Calculate similarity (histogram comparison)
                            hist1 = cv2.calcHist([test_face], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                            hist2 = cv2.calcHist([trained_face], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
                            
                            similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
                            
                            if similarity > best_similarity:
                                best_similarity = similarity
                                best_match = list(label_ids.keys())[list(label_ids.values()).index(labels[i])]
                    
                    is_correct = (best_match == person_name)
                    if is_correct:
                        correct_predictions += 1
                    
                    status = "✅" if is_correct else "❌"
                    print(f"   {status} {person_name} -> {best_match} (similarity: {best_similarity:.2f})")
                    test_count += 1
    
    if test_count > 0:
        accuracy = (correct_predictions / test_count) * 100
        print(f"\n📈 Test Results: {correct_predictions}/{test_count} correct ({accuracy:.1f}% accuracy)")
    else:
        print("   ⚠️ Could not perform accuracy test")

if __name__ == "__main__":
    train_face_recognition()