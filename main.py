import cv2
import face_recognition
import numpy as np
import os
from PIL import ImageFont, ImageDraw, Image

# =============================================================================
# БАЗА ДАННЫХ ИЗВЕСТНЫХ ЛИЦ И ИНФОРМАЦИИ О НИХ
# =============================================================================

people_info = {
    "Abay_Kunanbaev": {
        "name_kk": "Абай Құнанбаев",
        "birth_year": 1845,
        "death_year": 1904,
        "known_for": "Ақын, ойшыл, музыка композиторы",
        "little_known_fact": "Пушкин мен Лермонтовты аударған."
    },
    "Kanysh_Satbaev": {
        "name_kk": "Қаныш Сәтбаев",
        "birth_year": 1899,
        "death_year": 1964,
        "known_for": "Геолог, Академияның президенті",
        "little_known_fact": "Алгебра дәрісін қазақша жазған."
    },
    "Akhmet_Baitursynov": {
        "name_kk": "Ахмет Байтұрсынов",
        "birth_year": 1873,
        "death_year": 1937,
        "known_for": "Лингвист, ағартушы",
        "little_known_fact": "Алғашқы қазақ әліппесін жасаған."
    },
    "Mirzhakip_Dulatov": {
        "name_kk": "Міржақып Дулатов",
        "birth_year": 1885,
        "death_year": 1935,
        "known_for": "Жазушы, ақын, Алаш қозғалысының қайраткері",
        "little_known_fact": "Алғашқы қазақ романын жазған."
    }
}


# =============================================================================
# ФУНКЦИЯ ДЛЯ ЗАГРУЗКИ И КОДИРОВАНИЯ ИЗВЕСТНЫХ ЛИЦ
# =============================================================================

def load_known_faces(known_faces_dir="known_faces"):
    known_face_encodings = []
    known_face_names = []

    if not os.path.exists(known_faces_dir):
        print(f"Ошибка: Папка '{known_faces_dir}' не найдена!")
        return [], []

    print("Загружаю и кодирую известные лица...")

    for filename in os.listdir(known_faces_dir):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            name_key = os.path.splitext(filename)[0]
            display_name = name_key.replace('_', ' ')

            image_path = os.path.join(known_faces_dir, filename)
            image = face_recognition.load_image_file(image_path)
            face_encodings = face_recognition.face_encodings(image)

            if len(face_encodings) > 0:
                known_face_encodings.append(face_encodings[0])
                known_face_names.append(name_key)
                print(f"  - Загружено: {display_name}")
            else:
                print(f"  - Предупреждение: На фото {filename} не найдено лиц!")

    print(f"Успешно загружено {len(known_face_names)} лиц.\n")
    return known_face_encodings, known_face_names


# =============================================================================
# ОСНОВНАЯ ПРОГРАММА
# =============================================================================

def main():
    known_face_encodings, known_face_names = load_known_faces()

    if len(known_face_encodings) == 0:
        print(".")
        return

    video_capture = cv2.VideoCapture(0)
    face_locations = []
    face_encodings = []
    face_names = []
    process_this_frame = True
    font_path = "arial.ttf"
    font_size = 16
    font = ImageFont.truetype(font_path, font_size)

    print("Шыгу ушин q ды басыныз")

    while True:
        ret, frame = video_capture.read()
        small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
        rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        if process_this_frame:
            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
            face_names = []

            for face_encoding in face_encodings:
                matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
                name = "Адам"
                face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
                if len(face_distances) > 0:
                    best_match_index = np.argmin(face_distances)
                    if matches[best_match_index]:
                        name = known_face_names[best_match_index]
                face_names.append(name)

        process_this_frame = not process_this_frame

        # Отображение результатов
        for (top, right, bottom, left), name in zip(face_locations, face_names):
            top *= 4
            right *= 4
            bottom *= 4
            left *= 4

            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            display_name = name.replace('_', ' ') if name != "Адам" else name
            cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 255, 0), cv2.FILLED)
            cv2.putText(frame, display_name, (left + 6, bottom - 6),
                        cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

            if name != "Адам" and name in people_info:
                info = people_info[name]
                overlay = frame.copy()
                y_start = bottom + 10
                y_height = 180
                cv2.rectangle(overlay, (left, y_start), (right + 200, y_start + y_height), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

                # Используем Pillow для текста
                frame_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                draw = ImageDraw.Draw(frame_pil)

                texts = [
                    f"Аты: {info['name_kk']}",
                    f"Жылдары: {info['birth_year']}-{info['death_year']}",
                    f"Танымал: {info['known_for']}",
                    f"Қызық факт: {info['little_known_fact']}"
                ]

                y_offset = y_start + 30
                line_height = 25

                for i, text in enumerate(texts):
                    words = text.split(' ')
                    lines = []
                    current_line = ""
                    for word in words:
                        if len(current_line + word) <= 60:
                            current_line += word + " "
                        else:
                            lines.append(current_line)
                            current_line = word + " "
                    lines.append(current_line)

                    for j, line in enumerate(lines):
                        y_line = y_offset + (i * line_height) + (j * line_height)
                        draw.text((left + 6, y_line), line, font=font, fill=(255, 255, 255))

                frame = cv2.cvtColor(np.array(frame_pil), cv2.COLOR_RGB2BGR)
        cv2.namedWindow('Казах тұлғаларын тану', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Казах тұлғаларын тану', 1600, 900)
        cv2.imshow('Казах тұлғаларын тану', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    video_capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
