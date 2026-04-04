
    cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

# Draw right eye
for (x, y) in r_pts:
    cv2.circle(frame, 