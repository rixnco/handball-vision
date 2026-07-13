# # Qt 6 wheels may not bundle fonts; point Qt to system DejaVu fonts.
# os.environ.setdefault("QT_QPA_FONTDIR", "/usr/share/fonts/truetype/dejavu")

import cv2
import numpy as np

img = np.zeros((600, 800, 3), dtype=np.uint8)
img[:] = (0, 150, 255)

cv2.putText(
    img,
    "OpenCV GUI OK",
    (80, 300),
    cv2.FONT_HERSHEY_SIMPLEX,
    2,
    (255, 255, 255),
    3,
)

cv2.imshow("Test", img)
print("Appuyez sur une touche dans la fenêtre...")
cv2.waitKey(0)
cv2.destroyAllWindows()
