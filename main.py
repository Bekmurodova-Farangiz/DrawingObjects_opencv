import cv2
import numpy as np

cap = cv2.VideoCapture(0)

# Color ranges
lower_blue = np.array([100, 180, 100])
upper_blue = np.array([130, 255, 255])

lower_red1 = np.array([0, 180, 120])
upper_red1 = np.array([8, 255, 255])

lower_red2 = np.array([172, 180, 120])
upper_red2 = np.array([180, 255, 255])

lower_green = np.array([40, 70, 50])
upper_green = np.array([80, 255, 255])

# Separate previous points for each color
prev_points = {
    "blue": (0, 0),
    "red": (0, 0),
    "green": (0, 0)
}

canvas = None

def clean(mask):
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    return mask

while True:
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    if canvas is None:
        canvas = np.zeros_like(frame)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Masks
    mask_blue = clean(cv2.inRange(hsv, lower_blue, upper_blue))

    mask_red1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask_red2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask_red = clean(cv2.bitwise_or(mask_red1, mask_red2))

    mask_green = clean(cv2.inRange(hsv, lower_green, upper_green))

    color_data = [
        ("blue", mask_blue, (255, 0, 0)),
        ("red", mask_red, (0, 0, 255)),
        ("green", mask_green, (0, 255, 0))
    ]

    for name, mask, color in color_data:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            c = max(contours, key=cv2.contourArea)
            ((x, y), radius) = cv2.minEnclosingCircle(c)

            if radius > 5:
                x, y = int(x), int(y)

                prev_x, prev_y = prev_points[name]

                if prev_x == 0 and prev_y == 0:
                    prev_points[name] = (x, y)
                else:
                    cv2.line(canvas, (prev_x, prev_y), (x, y), color, 5)
                    prev_points[name] = (x, y)

                cv2.circle(frame, (x, y), int(radius), color, 2)
        else:
            prev_points[name] = (0, 0)

    # Combine
    output = cv2.add(frame, canvas)

    # UI text
    cv2.putText(output, "Press C to clear", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Drawing", output)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        canvas = np.zeros_like(frame)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()