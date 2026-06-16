from ultralytics import YOLO
import cv2

model = YOLO("yolo11n-pose.pt")

cap = cv2.VideoCapture(0)
d_maior = True
contador = 0
cor = (255, 255, 255)
limite = False

while True:
    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame)

    for result in results:
        if result.keypoints is not None:

            pontos = result.keypoints.xy.cpu().numpy()

            for pessoa in pontos:
                xe, altura_e = pessoa[9]
                xd, altura_d = pessoa[10]

                if altura_d > (altura_e + 10) and not d_maior:
                    d_maior = True
                    contador+=1
                elif altura_d < (altura_e - 10) and d_maior:
                    d_maior = False
                elif altura_d == altura_e:
                    pass


                cv2.putText(
                    frame,
                    f"Contador: {contador}",
                    (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    cor,
                    2
                )
                
                for x, y in pessoa:
                    cv2.circle(
                        frame,
                        (int(x), int(y)),
                        5,
                        cor,
                        -1,
                    )

    cv2.imshow("Pose", frame)


    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()