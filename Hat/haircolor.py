import cv2
import mediapipe as mp
import numpy as np

# Load Mediapipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=True)

# Load the hat image with alpha channel
hat = cv2.imread("hat.png", cv2.IMREAD_UNCHANGED)

# --------- Function to overlay transparent image ----------
def overlay_transparent(background, overlay, x, y, overlay_size=None):
    bg = background.copy()
    if overlay_size is not None:
        overlay = cv2.resize(overlay, overlay_size, interpolation=cv2.INTER_AREA)

    h, w, _ = overlay.shape
    rows, cols, _ = bg.shape

    if x >= cols or y >= rows:
        return bg

    if x < 0:
        overlay = overlay[:, -x:]
        w += x
        x = 0
    if y < 0:
        overlay = overlay[-y:, :]
        h += y
        y = 0

    h = min(h, rows - y)
    w = min(w, cols - x)

    if h <= 0 or w <= 0:
        return bg

    overlay = overlay[0:h, 0:w]
    overlay_img = overlay[..., :3]
    mask = overlay[..., 3:] / 255.0

    bg[y:y+h, x:x+w] = (1.0 - mask) * bg[y:y+h, x:x+w] + mask * overlay_img
    return bg

# --------- Function to get average hair color ----------
def get_average_hair_color(image, x, y):
    h, w, _ = image.shape
    size = 30  # increase sampling area
    x1 = max(0, x - size)
    x2 = min(w, x + size)
    y1 = max(0, y - size - 40)  # sample higher up on the head
    y2 = min(h, y - 10)

    roi = image[y1:y2, x1:x2]
    if roi.size == 0:
        return (0, 0, 0)

    avg_bgr = np.mean(roi.reshape(-1, 3), axis=0)
    return tuple(map(int, avg_bgr))

# --------- Function to get name of color ----------
def get_color_name(bgr):
    b, g, r = bgr
    hsv = cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0][0]
    h, s, v = hsv

    if v < 50:
        return "Black"
    elif s < 50 and v > 180:
        return "White"
    elif s < 50:
        return "Gray"
    elif h < 15 or h > 165:
        return "Red"
    elif 15 <= h < 35:
        return "Orange"
    elif 35 <= h < 85:
        return "Blonde/Brown"
    elif 85 <= h < 135:
        return "Green"
    elif 135 <= h < 165:
        return "Blue"
    else:
        return "Unknown"

# --------- Webcam loop ----------
cap = cv2.VideoCapture(1)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb)

    if results.multi_face_landmarks:
        for face_landmarks in results.multi_face_landmarks:
            h, w, _ = frame.shape
            x_min, x_max, y_min, y_max = w, 0, h, 0

            for lm in face_landmarks.landmark:
                x, y = int(lm.x * w), int(lm.y * h)
                x_min = min(x_min, x)
                x_max = max(x_max, x)
                y_min = min(y_min, y)
                y_max = max(y_max, y)

            face_width = x_max - x_min
            hat_width = int(2.0 * face_width)
            hat_height = int(hat_width * hat.shape[0] / hat.shape[1])
            x1 = x_min - (hat_width // 4)
            y1 = y_min - hat_height + 50  # reduced vertical gap

            frame = overlay_transparent(frame, hat, x1, y1, (hat_width, hat_height))

            # Hair color detection
            fx, fy = int(face_landmarks.landmark[10].x * w), int(face_landmarks.landmark[10].y * h)
            avg_bgr = get_average_hair_color(frame, fx, fy)
            hair_color_name = get_color_name(avg_bgr)

            # Show only text (no background box or color square)
            cv2.putText(frame, f"Hair: {hair_color_name}", (15, 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                        

    cv2.imshow("Hat & Hair Color", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
