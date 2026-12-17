import tkinter as tk
import cv2 as cv
from PIL import Image, ImageTk

# Read cascade file
Cascade_file = "/opt/anaconda3/lib/python3.13/site-packages/cv2/data/"
Face = "haarcascade_frontalface_default.xml"
Side = "haarcascade_profileface.xml"
Eyes = "haarcascade_eye_tree_eyeglasses.xml"
Smile = "haarcascade_smile.xml"


class FaceRecognition:
    def __init__(self, root):
        # print('cv:' + cv.__version__)
        self.root = root
        self.root.title('face recognition')
        self.root.geometry('1200x900')
        # Initialize capture setting
        self.ret = False
        self.cap = None
        self.detect = None
        # Set cascade file
        self.face_cascade = cv.CascadeClassifier(Cascade_file+Face)
        self.faceside_cascade = cv.CascadeClassifier(Cascade_file+Side)
        self.eyes_cascade = cv.CascadeClassifier(Cascade_file+Eyes)
        self.smile_cascade = cv.CascadeClassifier(Cascade_file+Smile)
        # Create widget
        self.create_widgets()
        self.root.protocol('WM_DELETE_WINDOW', self.close_window)

    def create_widgets(self):
        main_frame = tk.Frame(self.root)
        main_frame.pack(expand=True)
        # Set camera area widget
        self.video_frame = tk.Frame(
            main_frame, relief='groove', bd=5, width=800, height=600
        )
        self.video_frame.pack(side='left', padx=10, pady=70)
        self.video_frame.pack_propagate(False)
        self.videolabel = tk.Label(self.video_frame)
        self.videolabel.pack()
        # Set start button and start video capture if pressed
        start_button = tk.Button(
            self.video_frame, text='start camera',
            width=10, command=self.set_capture
        )
        start_button.pack(padx=20, pady=80, expand=True)
        # Set command area widget
        command_frame = tk.Frame(
            main_frame, relief='groove', bd=5, width=270, height=600
        )
        command_frame.pack(side='left', padx=5, pady=70, fill='y', expand=True)
        command_frame.pack_propagate(False)
        cvbutton_frame = tk.Frame(
            command_frame, relief='groove', bd=5, width=270, height=300
        )
        cvbutton_frame.pack(side='top', pady=5)
        cvbutton_frame.pack_propagate(False)
        # Set face button and set detect mode as "face" if pressed
        face_button = tk.Button(
            cvbutton_frame, text='Face', width=9, height=7,
            command=lambda: self.set_detectmode('face')
        )
        face_button.grid(column=0, row=0, padx=1, pady=5)
        # Set face button and set detect mode as "face side" if pressed
        face_sidebutton = tk.Button(
            cvbutton_frame, text='Face(side)', width=9, height=7,
            command=lambda: self.set_detectmode('face_side')
        )
        face_sidebutton.grid(column=1, row=0, padx=1, pady=5)
        # Set face button and set detect mode as "eyes" if pressed
        eyes_button = tk.Button(
            cvbutton_frame, text='Eyes', width=9, height=7,
            command=lambda: self.set_detectmode('eyes')
        )
        eyes_button.grid(column=0, row=1, padx=1, pady=5)
        # Set face button and set detect mode as "smile" if pressed
        smile = tk.Button(
            cvbutton_frame, text='Smile', width=9, height=7,
            command=lambda: self.set_detectmode('smile')
        )
        smile.grid(column=1, row=1, padx=1, pady=5)
        # Set stop button and close camera if pressed
        stop_button = tk.Button(
            command_frame, text='close camera',
            width=10, command=self.close_camera
        )
        stop_button.pack(side='top', pady=5)

    def set_detectmode(self, mode):
        # Set detect mode
        self.detect = mode

    def set_capture(self):
        # Start video capture
        self.cap = cv.VideoCapture(0)
        if self.cap.isOpened():
            self.ret = True
            self.start_capture()
        elif not self.cap.isOpened():
            print("Cannot open camera")
            return

    def start_capture(self):
        # Set frame and video capture as true
        self.ret, frame = self.cap.read()

        if self.ret:
            # Resize frame
            width = self.video_frame.winfo_width()
            height = self.video_frame.winfo_height()
            frame = cv.resize(frame, (width, height))

            # Detect selected face parts
            if self.detect == 'face':
                detect_img = self.set_facedetect(frame, self.face_cascade)
            elif self.detect == 'face_side':
                detect_img = self.set_facedetect(frame, self.faceside_cascade)
            elif self.detect == 'eyes':
                detect_img = self.set_partsdetect(
                    frame, self.face_cascade, self.eyes_cascade
                )
            elif self.detect == 'smile':
                detect_img = self.set_partsdetect(
                    frame, self.face_cascade, self.smile_cascade
                )
            elif self.detect is None:
                detect_img = frame

            # Convert video back into color
            img = cv.cvtColor(detect_img, cv.COLOR_BGR2RGB)
            # Capture frame
            self.photo = ImageTk.PhotoImage(image=Image.fromarray(img))
            self.videolabel.configure(image=self.photo)
            # Periodic update
            self.videolabel.after(10, self.start_capture)
        elif not self.ret:
            self.close_camera()
            return

    def set_facedetect(self, frame, cascade):
        if cascade.empty():
            self.close_camera()
            return frame

        # Convert video to glayscale
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        if self.detect == 'face':
            # Detect face and draw out the frame
            detect_rect = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=12, minSize=(50, 50)
            )
            for (x, y, w, h) in detect_rect:
                cv.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 10)
        elif self.detect == 'face_side':
            # Detect side of the face and draw out the frame
            detect_rect = cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
            )
            for (x2, y2, w2, h2) in detect_rect:
                cv.rectangle(frame, (x2, y2), (x2+w2, y2+h2), (0, 0, 255), 10)

        return frame

    def set_partsdetect(self, frame, face_cascade, cascade):
        if face_cascade.empty() or cascade.empty():
            print("Can not read cascade")

            return frame

        # Convert video to glayscale
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

        # Detect face
        detect_rect = face_cascade.detectMultiScale(
            gray, scaleFactor=1.2, minNeighbors=15, minSize=(50, 50)
        )

        for (x, y, w, h) in detect_rect:
            if self.detect == 'eyes':
                # Detect eyes and draw out the frame
                eyes = gray[y:int(y+h/2), x:x+w]
                eyes = cv.equalizeHist(eyes)
                eyes_rect = cascade.detectMultiScale(
                    eyes, scaleFactor=1.1, minNeighbors=15, minSize=(15, 15)
                )
                for (x2, y2, w2, h2) in eyes_rect:
                    cv.rectangle(
                        frame, (x+x2, y+y2), (x+x2+w2, y+y2+h2), (0, 0, 255), 5
                    )
            elif self.detect == 'smile':
                # Detect smile and draw out the frame
                mouth = gray[int(y+h/2):(y+h), x:x+w]
                smile_rect = cascade.detectMultiScale(
                    mouth, scaleFactor=1.2, minNeighbors=20, minSize=(15, 15)
                )
                for (x2, y2, w2, h2) in smile_rect:
                    cv.rectangle(
                        frame, (x+x2, int(y+h/2)+y2),
                        (x+x2+w2, int(y+h/2)+y2+h2), (0, 0, 255), 2
                    )

        return frame

    def close_camera(self):
        # close video
        self.cap.release()
        # Set detect mode as none
        self.detect = None
        self.videolabel.config(image='')

    def close_window(self):
        # close video
        if self.cap:
            self.cap.release()
        # Close window
        cv.destroyAllWindows()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = FaceRecognition(root)
    root.mainloop()
