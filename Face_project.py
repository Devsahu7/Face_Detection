import cv2
import cv2.data
model = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
classifier = cv2.CascadeClassifier(model)


camera = cv2.VideoCapture(0)

while True:
    ret, image = camera.read()
    
    if not ret:
        print("Failed to grab frame")
        break

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 0, 255), 3)

    cv2.imshow("Face Detection", image)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
