import cv2
import flask
import sqlite3
import numpy as np
import pickle
import os
from datetime import datetime

app = flask.Flask(__name__)

# Load trained face data
print("🔄 Loading face recognition data...")
try:
    with open("face_training_data.pkl", "rb") as f:
        training_data = pickle.load(f)
    
    with open("label_mapping.pkl", "rb") as f:
        label_mapping = pickle.load(f)
    
    faces = training_data['faces']
    labels = training_data['labels']
    
    # Reverse mapping (id -> name)
    id_to_name = {v: k for k, v in label_mapping.items()}
    print(f"✅ Data loaded successfully!")
    print(f"👥 Persons: {list(id_to_name.values())}")
    print(f"📊 Total faces: {len(faces)}")
    
except Exception as e:
    print(f"❌ Data loading failed: {e}")
    print("💡 Please train the model first: http://localhost:5000/train")
    faces = []
    labels = []
    id_to_name = {}

# Face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Database setup
def init_db():
    conn = sqlite3.connect('attendance.db', check_same_thread=False)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS attendance
                 (id INTEGER PRIMARY KEY, name TEXT, timestamp TEXT)''')
    conn.commit()
    conn.close()

init_db()

def mark_attendance(name):
    """Mark attendance in database"""
    conn = sqlite3.connect('attendance.db', check_same_thread=False)
    c = conn.cursor()
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Check if already marked in last 2 minutes
    c.execute('''SELECT * FROM attendance 
                 WHERE name = ? AND timestamp > datetime('now', '-2 minutes')''', (name,))
    
    if not c.fetchone():
        c.execute("INSERT INTO attendance (name, timestamp) VALUES (?, ?)", (name, timestamp))
        conn.commit()
        print(f"✅ Attendance marked: {name} at {timestamp}")
    
    conn.close()

def recognize_face(face_image):
    """Face recognition using histogram comparison"""
    if not faces:
        return "Unknown (No Data)", 0
    
    try:
        # Resize and convert input face
        face_image = cv2.resize(face_image, (100, 100))
        face_image = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)
        
        best_match = "Unknown"
        best_similarity = 0
        
        # Calculate histogram for input face
        input_hist = cv2.calcHist([face_image], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        cv2.normalize(input_hist, input_hist, 0, 1, cv2.NORM_MINMAX)
        
        for i, trained_face in enumerate(faces):
            # Calculate histogram for trained face
            trained_hist = cv2.calcHist([trained_face], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            cv2.normalize(trained_hist, trained_hist, 0, 1, cv2.NORM_MINMAX)
            
            # Compare histograms (correlation method)
            similarity = cv2.compareHist(input_hist, trained_hist, cv2.HISTCMP_CORREL)
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = id_to_name.get(labels[i], "Unknown")
        
        # Convert similarity to percentage
        confidence = max(0, best_similarity * 100)
        
        return best_match, confidence
            
    except Exception as e:
        return f"Unknown (Error)", 0

def generate_frames():
    """Generate camera frames with face recognition"""
    camera = cv2.VideoCapture(0)
    
    if not camera.isOpened():
        print("❌ Error: Could not open camera")
        return
    
    print("📷 Smart Attendance Camera started!")
    print("🎯 Show your face to camera for recognition")
    
    while True:
        success, frame = camera.read()
        if not success:
            break
        
        # Flip frame for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces_detected = face_cascade.detectMultiScale(
            gray, 
            scaleFactor=1.1, 
            minNeighbors=5, 
            minSize=(30, 30)
        )
        
        for (x, y, w, h) in faces_detected:
            # Extract face region
            face_roi = frame[y:y+h, x:x+w]
            
            # Recognize face
            name, confidence = recognize_face(face_roi)
            
            # Draw rectangle and label
            color = (0, 255, 0) if confidence > 40 and "Unknown" not in name else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Display name and confidence
            display_text = f"{name} ({confidence:.1f}%)" if confidence > 40 and "Unknown" not in name else "Unknown"
            cv2.putText(frame, display_text, (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            
            # Mark attendance if recognized with good confidence
            if confidence > 40 and "Unknown" not in name:
                mark_attendance(name)
        
        # Add status information
        status_text = f"READY - {len(id_to_name)} persons" if faces else "TRAIN MODEL FIRST"
        status_color = (0, 255, 0) if faces else (0, 0, 255)
        cv2.putText(frame, f"Status: {status_text}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Encode frame for web streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    
    camera.release()

# ... (Rest of the Flask routes remain the same as previous version)

@app.route('/')
def index():
    trained_persons = list(id_to_name.values()) if id_to_name else []
    
    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Smart Attendance System</title>
        <style>
            body {{ 
                font-family: Arial, sans-serif; 
                margin: 40px;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                min-height: 100vh;
            }}
            .container {{ max-width: 1000px; margin: 0 auto; text-align: center; }}
            .camera-box {{ 
                background: white; 
                padding: 20px; 
                border-radius: 15px; 
                margin: 20px 0;
                box-shadow: 0 10px 30px rgba(0,0,0,0.3);
            }}
            img {{ 
                border: 3px solid #333; 
                border-radius: 10px; 
                max-width: 100%; 
            }}
            .btn {{ 
                background: #4CAF50; 
                color: white; 
                padding: 12px 24px; 
                text-decoration: none; 
                border-radius: 5px; 
                margin: 10px; 
                display: inline-block;
                transition: all 0.3s;
            }}
            .btn:hover {{ 
                background: #45a049; 
                transform: translateY(-2px);
            }}
            .info-box {{ 
                background: rgba(255,255,255,0.2); 
                padding: 20px; 
                border-radius: 10px; 
                margin: 20px 0;
                backdrop-filter: blur(10px);
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎯 Smart Attendance System</h1>
            <p>AI-powered Face Recognition (Histogram Matching)</p>
            
            <div class="info-box">
                <h3>System Status</h3>
                <p><strong>Trained Persons:</strong> {len(trained_persons)}</p>
                <p><strong>Names:</strong> {', '.join(trained_persons) if trained_persons else 'None - Please train model'}</p>
                <p><strong>Confidence Guide:</strong> Higher = Better ({"> 40%" if trained_persons else "N/A"})</p>
            </div>
            
            <div>
                <a href="/train" class="btn">🔄 Train Model</a>
                <a href="/add_person" class="btn">👤 Add Person</a>
                <a href="/attendance" class="btn">📊 View Attendance</a>
            </div>
            
            <div class="camera-box">
                <h3 style="color: #333;">📷 Live Face Recognition</h3>
                <img src="/video_feed" width="640" height="480" alt="Live Camera Feed">
                <p style="color: #666;">
                    <span style="color: green;">Green box = Recognized</span> | 
                    <span style="color: red;">Red box = Unknown</span>
                </p>
                <p style="color: #666;">Confidence percentage shown (higher = better match)</p>
            </div>
        </div>
    </body>
    </html>
    """

@app.route('/video_feed')
def video_feed():
    return flask.Response(generate_frames(), 
                         mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/train')
def train_model():
    """Train the face recognition model"""
    import subprocess
    print("🔄 Starting model training...")
    result = subprocess.run(["python", "face_trainer.py"], capture_output=True, text=True)
    
    output = result.stdout
    if result.returncode == 0:
        # Reload data after training
        global faces, labels, id_to_name
        try:
            with open("face_training_data.pkl", "rb") as f:
                training_data = pickle.load(f)
            with open("label_mapping.pkl", "rb") as f:
                label_mapping = pickle.load(f)
            
            faces = training_data['faces']
            labels = training_data['labels']
            id_to_name = {v: k for k, v in label_mapping.items()}
            output += f"\n\n✅ Data reloaded successfully! {len(faces)} faces, {len(id_to_name)} persons"
        except Exception as e:
            output += f"\n\n❌ Error reloading data: {e}"
            
        return f"""
        <html>
        <body style="font-family: Arial; margin: 40px; text-align: center; background: #f5f5f5;">
            <h2 style="color: #4CAF50;">✅ Training Completed!</h2>
            <pre style="text-align: left; background: white; padding: 20px; border-radius: 10px; border: 1px solid #ddd;">{output}</pre>
            <a href="/" class="btn">← Back to Camera</a>
        </body>
        </html>
        """
    else:
        return f"""
        <html>
        <body style="font-family: Arial; margin: 40px; text-align: center; background: #f5f5f5;">
            <h2 style="color: #f44336;">❌ Training Failed!</h2>
            <pre style="text-align: left; background: white; padding: 20px; border-radius: 10px; border: 1px solid #ddd;">{output}</pre>
            <a href="/" class="btn">← Back to Camera</a>
        </body>
        </html>
        """

@app.route('/add_person')
def add_person():
    return """
    <html>
    <head>
        <title>Add Person</title>
        <style>
            body { font-family: Arial; margin: 40px; text-align: center; background: #f5f5f5; }
            .box { background: white; padding: 30px; border-radius: 10px; margin: 20px auto; max-width: 500px; }
        </style>
    </head>
    <body>
        <div class="box">
            <h2>👤 Add New Person</h2>
            <p>To add a new person to the system:</p>
            <div style="background: #2d2d2d; color: #4CAF50; padding: 15px; border-radius: 5px; font-family: monospace; margin: 20px;">
                python data_collection.py
            </div>
            <p><strong>Steps:</strong></p>
            <ol style="text-align: left;">
                <li>Run the command above in terminal</li>
                <li>Enter the person's name when prompted</li>
                <li>Capture 30+ images with good lighting</li>
                <li>Train the model after adding all persons</li>
            </ol>
            <div style="margin-top: 20px;">
                <a href="/" style="background: #4CAF50; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; margin: 10px; display: inline-block;">← Back to Camera</a>
                <a href="/train" style="background: #2196F3; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; margin: 10px; display: inline-block;">🔄 Train Model</a>
            </div>
        </div>
    </body>
    </html>
    """

@app.route('/attendance')
def get_attendance():
    conn = sqlite3.connect('attendance.db', check_same_thread=False)
    c = conn.cursor()
    c.execute("SELECT * FROM attendance ORDER BY timestamp DESC LIMIT 20")
    records = c.fetchall()
    conn.close()
    
    html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Attendance Records</title>
        <style>
            body { font-family: Arial; margin: 40px; background: #f5f5f5; }
            .container { max-width: 800px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; }
            table { width: 100%; border-collapse: collapse; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 12px; text-align: left; }
            th { background: #4CAF50; color: white; }
            tr:nth-child(even) { background: #f2f2f2; }
            .btn { background: #4CAF50; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>📊 Attendance Records</h1>
    """
    
    if not records:
        html += "<p>No attendance records yet. Faces will be automatically recorded when recognized.</p>"
    else:
        html += """
            <table>
                <tr>
                    <th>ID</th>
                    <th>Name</th>
                    <th>Timestamp</th>
                </tr>
        """
        
        for record in records:
            html += f"""
                <tr>
                    <td>{record[0]}</td>
                    <td><strong>{record[1]}</strong></td>
                    <td>{record[2]}</td>
                </tr>
            """
        
        html += "</table>"
    
    html += """
            <br>
            <a href="/" class="btn">← Back to Camera</a>
        </div>
    </body>
    </html>
    """
    
    return html

if __name__ == '__main__':
    print("🚀 Starting Smart Attendance System...")
    print("📧 Open: http://localhost:5000")
    print("🔧 Using Histogram Matching for face recognition")
    app.run(debug=True, host='0.0.0.0', port=5000)