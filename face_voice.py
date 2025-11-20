import cv2
import pyttsx3
import threading

engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()




from deepface import DeepFace
# Load video from webcam
cap = cv2.VideoCapture(0)
last_emotion = None

while True:
    key, img = cap.read()
    # Analyze emotion
    results = DeepFace.analyze(img, actions=['emotion'], enforce_detection=False)

    # Display emotion on frame
    emotion = results[0]['dominant_emotion']
    cv2.putText(img, f'Emotion: {emotion}', (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    cv2.imshow("Emotion Recognition", img)
    
    emotion = results[0]['dominant_emotion']
    if emotion != last_emotion:
        threading.Thread(target=speak, args=(f'The detected emotion is {emotion}',)).start()
        last_emotion = emotion
    

    


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()