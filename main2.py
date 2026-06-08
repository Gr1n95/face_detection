import cv2
import os
import pickle
import time
import numpy as np
from ultralytics import YOLO
import supervision as sv
from insightface.app import FaceAnalysis

# ─── Настройки ─────────────────────────────────────────────────
MODEL_PATH = "best.pt"
CONFIDENCE = 0.4
WINDOW_NAME = "Face Detecti"

# Распознавание
KNOWN_FACES_DIR = "known_faces"      # папка с фото людей
FACE_DB_PATH = "face_db.pkl"         # кэш эмбеддингов
SIMILARITY_THRESHOLD = 0.45          # порог косинусного сходства (0..1)
RECOGNITION_CTX_ID = 0               # 0 = GPU, -1 = CPU
CROP_PADDING = 0.25                  # запас при вырезании лица (доля от bbox)

#  МОДУЛЬ РАСПОЗНАВАНИЯ
class FaceRecognizer:
    """Обёртка над InsightFace для извлечения 512-мерных эмбеддингов ArcFace."""

    def __init__(self, ctx_id: int = 0):
        print("[INFO] Загрузка модели распознавания...") #(InsightFace buffalo_l)
        # allowed_modules ускоряет инициализацию
        self.app = FaceAnalysis(
            name="buffalo_l",
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition']
        )
        # det_size небольшой, потому что мы подаём уже вырезанное лицо
        self.app.prepare(ctx_id=ctx_id, det_size=(320, 320))
        print("[OK] Модель распознавания загружена.")

    def embed(self, face_image: np.ndarray):
        """Возвращает нормализованный эмбеддинг для изображения с лицом, иначе None."""
        if face_image is None or face_image.size == 0:
            return None
        faces = self.app.get(face_image)
        if not faces:
            return None
        # Если вдруг детектор нашёл несколько — берём самое крупное
        face = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]))
        return face.normed_embedding


class FaceDatabase:
    """Хранилище эмбеддингов известных людей."""

    def __init__(self, db_path: str = FACE_DB_PATH):
        self.db_path = db_path
        self.embeddings = {}            # person_id -> [emb1, emb2, ...]
        self._matrix = None             # матрица всех эмбеддингов (N, 512)
        self._labels = None             # список меток размером N

    def add(self, person_id: str, embedding: np.ndarray):
        self.embeddings.setdefault(person_id, []).append(embedding)

    """Сканирует known_faces/<person_id>/*.jpg и строит базу."""
    def build_from_folder(self, folder: str, recognizer: FaceRecognizer):
        if not os.path.isdir(folder):
            print(f"[ОШИБКА] Папка {folder} не существует.")
            return
        for person_id in sorted(os.listdir(folder)):
            person_dir = os.path.join(folder, person_id)
            if not os.path.isdir(person_dir):
                continue
            for img_name in os.listdir(person_dir):
                img_path = os.path.join(person_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    print(f"  [WARN] Не прочитать: {img_path}")
                    continue
                emb = recognizer.embed(img)
                if emb is None:
                    print(f"  [WARN] Лицо не найдено: {img_path}")
                    continue
                self.add(person_id, emb)
                print(f"  [OK] {person_id} / {img_name}")
        self._rebuild_matrix()
        print(f"[INFO] База готова: {len(self.embeddings)} человек, "
              f"{0 if self._matrix is None else len(self._matrix)} эмбеддингов.")

    def _rebuild_matrix(self):
        labels, vectors = [], []
        for pid, embs in self.embeddings.items():
            for e in embs:
                labels.append(pid)
                vectors.append(e)
        self._labels = labels
        self._matrix = np.vstack(vectors) if vectors else None

    def search(self, query_emb: np.ndarray, threshold: float):
        """Возвращает (person_id или None, similarity)."""
        if self._matrix is None or query_emb is None:
            return None, 0.0
        sims = self._matrix @ query_emb       # все нормализованы → это косинусные сходства
        idx = int(np.argmax(sims))
        best = float(sims[idx])
        return (self._labels[idx] if best >= threshold else None), best

    def save(self):
        with open(self.db_path, "wb") as f:
            pickle.dump(self.embeddings, f)
        print(f"[INFO] База сохранена в {self.db_path}")

    def load(self) -> bool:
        if not os.path.exists(self.db_path):
            return False
        with open(self.db_path, "rb") as f:
            self.embeddings = pickle.load(f)
        self._rebuild_matrix()
        print(f"[INFO] База загружена из {self.db_path}: "
              f"{len(self.embeddings)} человек.")
        return True


def crop_face(frame: np.ndarray, bbox, padding: float = CROP_PADDING) -> np.ndarray:
    """Вырезает регион лица с запасом, чтобы InsightFace надёжнее нашёл лицо."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad_x, pad_y = int(bw * padding), int(bh * padding)
    x1 = max(0, int(x1) - pad_x)
    y1 = max(0, int(y1) - pad_y)
    x2 = min(w, int(x2) + pad_x)
    y2 = min(h, int(y2) + pad_y)
    return frame[y1:y2, x1:x2]

# Детекция лица
def load_model(path: str) -> YOLO:
    print(f"[INFO] Загрузка модели детекции: {path}")
    return YOLO(path)

def get_available_cameras(max_to_test=5):
    print("[INFO] Поиск доступных камер...")
    available_indices = []
    for i in range(max_to_test):
        cap = cv2.VideoCapture(i, cv2.CAP_ANY)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                available_indices.append(i)
                print(f"[OK] Камера найдена на индексе: {i}")
            cap.release()
    return available_indices

def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap

def draw_info_panel(frame, fps: float, cam_index: int, db_size: int):
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(frame, f"CAM: {cam_index}  |  DB: {db_size} persons", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

# Распознование
def run_detection(model: YOLO, cam_index: int,
                  recognizer: FaceRecognizer, db: FaceDatabase):
    cap = open_camera(cam_index)
    if not cap or not cap.isOpened():
        print(f"[ОШИБКА] Не удалось открыть камеру {cam_index}")
        return "NEXT"

    fps_timer = cv2.TickMeter()
    cv2.namedWindow(WINDOW_NAME)

    while True:
        fps_timer.start()
        ret, frame = cap.read()

        if not ret:
            print(f"[ВНИМАНИЕ] Потерян сигнал с камеры {cam_index}")
            cap.release()
            return "NEXT"

        # Детекция лиц
        results = model(frame, conf=CONFIDENCE, verbose=False)[0]
        detections = sv.Detections.from_ultralytics(results)

        # Для каждого найденного лица — распознавание + отрисовка
        for i, bbox in enumerate(detections.xyxy):
            x1, y1, x2, y2 = map(int, bbox)
            det_conf = float(detections.confidence[i]) if detections.confidence is not None else 0.0

            # Получае эмбеддинга
            face_crop = crop_face(frame, bbox)
            emb = recognizer.embed(face_crop)

            if emb is not None:
                person_id, sim = db.search(emb, SIMILARITY_THRESHOLD)
            else:
                person_id, sim = None, 0.0

            # Цвет рамки: зелёный — узнан, красный — неизвестен, жёлтый — не удалось получить эмбеддинг
            if emb is None:
                color = (0, 200, 200)
                label = f"no embed  {det_conf:.0%}"
            elif person_id is not None:
                color = (0, 255, 0)
                label = f"{person_id} {sim*100:.2f}%"
            else:
                color = (0, 0, 255)
                label = f"UNKNOWN"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            # Фон под текстом
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        fps_timer.stop()
        draw_info_panel(frame, fps_timer.getFPS(), cam_index, len(db.embeddings))
        fps_timer.reset()

        cv2.imshow(WINDOW_NAME, frame)
        key = cv2.waitKey(1) & 0xFF

        if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
            print("[INFO] Окно закрыто пользователем.")
            cap.release()
            return "EXIT"

        if key == ord('q'):
            cap.release()
            return "EXIT"
        if key == ord('\t'):
            cap.release()
            return "NEXT"
        # 'r' — пересобрать базу эмбеддингов (если добавили новых людей)
        if key == ord('r'):
            print("[INFO] Пересборка базы лиц...")
            db.embeddings = {}
            db.build_from_folder(KNOWN_FACES_DIR, recognizer)
            db.save()


def main():
    # Модель детекции
    model = load_model(MODEL_PATH)

    # Модель распознавания + база
    recognizer = FaceRecognizer(ctx_id=RECOGNITION_CTX_ID)
    db = FaceDatabase(FACE_DB_PATH)
    if not db.load():
        print("[INFO] Кэш базы не найден — строю с нуля...")
        db.build_from_folder(KNOWN_FACES_DIR, recognizer)
        db.save()

    if not db.embeddings:
        print("[ПРЕДУПРЕЖДЕНИЕ] База пуста. Положите фото в "
              f"{KNOWN_FACES_DIR}/<person_id>/*.jpg и нажмите 'r' в окне.")

    # Камеры
    cam_list = get_available_cameras()
    if not cam_list:
        print("[КРИТИЧЕСКАЯ ОШИБКА] Ни одной рабочей камеры не найдено!")
        return

    current_idx_in_list = 0
    while True:
        cam_id = cam_list[current_idx_in_list]
        print(f"[INFO] Запуск потока с камеры ID: {cam_id}")
        action = run_detection(model, cam_id, recognizer, db)

        if action == "EXIT":
            print("[INFO] Завершение программы...")
            break
        if action == "NEXT":
            current_idx_in_list = (current_idx_in_list + 1) % len(cam_list)
            cv2.destroyAllWindows()
            print("[INFO] Переключение на следующую камеру...")
            time.sleep(0.3)

    cv2.destroyAllWindows()
    print("[INFO] Программа успешно завершена.")


if __name__ == "__main__":
    main()