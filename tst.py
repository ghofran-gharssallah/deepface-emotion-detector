from deepface import DeepFace
import cv2
import sys

ANALYSIS_ACTIONS = ['emotion', 'age', 'gender']
cam = cv2.VideoCapture(0)
captured = False
captured_frame = None

print("Starting camera feed. Press 'C' to capture and analyze, or 'Q' to quit.")


while True:
    ret, frame = cam.read()

    if not ret:
        print("Error: Could not read frame from camera.")
        break
    cv2.putText(
        frame,
        "Press 'C' to Capture | 'Q' to Quit",
        (50, frame.shape[0] - 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA
    )

    cv2.imshow("DeepFace Live Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('c'):
        captured_frame = frame.copy()
        captured = True
        break

    elif key == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

if captured and captured_frame is not None:
    try:
        print("\nAnalyzing captured image...")

        results = DeepFace.analyze(
            img_path=captured_frame,
            actions=ANALYSIS_ACTIONS,
            enforce_detection=False
        )

        if isinstance(results, list) and results:
            result = results[0]
        else:
            result = results

        if not result:
            print("Error: No face detected in the captured image.")
            sys.exit()

   
        emotion = result.get('dominant_emotion', 'N/A')

     
        age = result.get('age', 'N/A')

   
        gender_data = result.get("gender", "N/A")

        if isinstance(gender_data, dict):
            gender_name = max(gender_data, key=gender_data.get)
        else:
            gender_name = gender_data

        
        print(f"--- Analysis Complete ---")
        print(f"Dominant Emotion: {emotion}")
        print(f"Estimated Age: {age}")
        print(f"Gender: {gender_name}")
        print("-------------------------")

    
        text_y_start = 40
        y_spacing = 40
        color = (0, 255, 0)
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 1
        thickness = 2

        cv2.putText(captured_frame, f"Emotion: {emotion.capitalize()}", (10, text_y_start),
                    font, scale, color, thickness, cv2.LINE_AA)

        cv2.putText(captured_frame, f"Age: {age}", (10, text_y_start + y_spacing),
                    font, scale, color, thickness, cv2.LINE_AA)

        cv2.putText(captured_frame, f"Gender: {gender_name}", (10, text_y_start + 2*y_spacing),
                    font, scale, color, thickness, cv2.LINE_AA)

        cv2.imshow("Captured Image with Analysis", captured_frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as e:
        print(f"\nAn error occurred during DeepFace analysis: {e}")
        if captured_frame is not None:
            cv2.imshow("Captured Image (Analysis Failed)", captured_frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
