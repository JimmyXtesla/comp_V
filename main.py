 import cv2
 import mediapiple as mp

mp_drawing = mp.solutions.drawinf_utils
mp_face_mesh = mp.solutions.facemesh


Video=cv2.VideoCapture(0)

While True:
    rect, image=Video.read()
    cv2.imsho("FACE MESH", image)
    k=cv2.waitkey(1)
    if k==ord('q'):
        break
 
video.release()
cv2.destroyAllWindows()
    