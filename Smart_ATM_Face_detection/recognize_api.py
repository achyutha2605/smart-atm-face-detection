from flask import Flask
import cv2

app = Flask(__name__)

@app.route("/")
def home():
    return "Smart ATM Face Recognition API Running"

if __name__ == "__main__":
    app.run(debug=True)