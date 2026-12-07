
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.scrolledtext import ScrolledText
import threading
import queue
import time
import math
import cv2
import numpy as np

from PIL import Image, ImageTk
from ultralytics import YOLO


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "yolo11n-pose.pt"
CAMERA_INDEX = 0
CONFIDENCE_THRESHOLD = 0.35

# COCO 17-keypoint pose model
JOINTS = {
    "Nose": 0,
    "Left Eye": 1,
    "Right Eye": 2,
    "Left Ear": 3,
    "Right Ear": 4,
    "Left Shoulder": 5,
    "Right Shoulder": 6,
    "Left Elbow": 7,
    "Right Elbow": 8,
    "Left Wrist": 9,
    "Right Wrist": 10,
    "Left Hip": 11,
    "Right Hip": 12,
    "Left Knee": 13,
    "Right Knee": 14,
    "Left Ankle": 15,
    "Right Ankle": 16,
}

SKELETON = [
    (5, 6),
    (5, 7), (7, 9),
    (6, 8), (8, 10),
    (5, 11), (6, 12),
    (11, 12),
    (11, 13), (13, 15),
    (12, 14), (14, 16),
]


# ============================================================
# ANGLE CALCULATOR
# ============================================================

def calculate_angle(a, b, c):
    """
    Calculates angle ABC, with B as the vertex.
    Returns None if points are missing or angle is approximately 0.
    """

    ba = np.array(a, dtype=float) - np.array(b, dtype=float)
    bc = np.array(c, dtype=float) - np.array(b, dtype=float)

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)

    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return None

    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = math.degrees(math.acos(cosine))

    # Ignore approximately zero-degree angles
    if angle < 1.0:
        return None

    return angle


def get_joint_angle(keypoints, confidences, triplet):
    """
    triplet = (A, B, C)
    B is the vertex.
    """

    a_name, b_name, c_name = triplet

    indexes = [
        JOINTS[a_name],
        JOINTS[b_name],
        JOINTS[c_name],
    ]

    # Ignore low-confidence or missing joints
    for index in indexes:
        if index >= len(keypoints):
            return None

        if confidences[index] < CONFIDENCE_THRESHOLD:
            return None

    a, b, c = [keypoints[i] for i in indexes]

    return calculate_angle(a, b, c)


# ============================================================
# ACTION ENGINE
# ============================================================

class ActionEngine:

    def __init__(self):
        self.actions = []
        self.lock = threading.Lock()

    def add_action(self, action):
        with self.lock:
            self.actions.append(action)

    def delete_action(self, index):
        with self.lock:
            if 0 <= index < len(self.actions):
                self.actions.pop(index)

    def get_actions(self):
        with self.lock:
            return [
                {
                    "name": action["name"],
                    "rules": [rule.copy() for rule in action["rules"]],
                }
                for action in self.actions
            ]

    @staticmethod
    def compare(value, operator, low, high=None):

        if operator == ">":
            return value > low

        if operator == "<":
            return value < low

        if operator == ">=":
            return value >= low

        if operator == "<=":
            return value <= low

        if operator == "Between":
            return low <= value <= high

        return False

    def detect_action(self, keypoints, confidences):

        actions = self.get_actions()

        for action in actions:

            rules = action["rules"]

            if not rules:
                continue

            valid_rule_count = 0
            action_matches = True

            for rule in rules:

                angle = get_joint_angle(
                    keypoints,
                    confidences,
                    rule["joints"]
                )

                # Ignore rules whose joints are unavailable
                # or whose angle is approximately zero.
                if angle is None:
                    continue

                valid_rule_count += 1

                if not self.compare(
                    angle,
                    rule["operator"],
                    rule["low"],
                    rule.get("high")
                ):
                    action_matches = False
                    break

            # At least one valid rule must match.
            if action_matches and valid_rule_count > 0:
                return action["name"]

        return "Unknown"


# ============================================================
# SHARED YOLO / CAMERA ENGINE
# ============================================================

class VisionEngine:

    def __init__(self, action_engine, output_queue):

        self.action_engine = action_engine
        self.output_queue = output_queue

        self.stop_event = threading.Event()
        self.worker = None
        self.running = False

        self.previous_actions = {}

    def start(self):

        if self.running:
            return

        self.stop_event.clear()

        self.worker = threading.Thread(
            target=self.camera_worker,
            daemon=True
        )

        self.worker.start()
        self.running = True

    def stop(self):

        self.stop_event.set()
        self.running = False

    def send(self, item):
        """Keep only the newest frame to avoid queue buildup."""
        try:
            self.output_queue.put_nowait(item)
        except queue.Full:
            try:
                self.output_queue.get_nowait()
            except queue.Empty:
                pass

            try:
                self.output_queue.put_nowait(item)
            except queue.Full:
                pass

    def camera_worker(self):

        camera = None

        try:
            self.send(("status", "Loading YOLO model..."))

            model = YOLO(MODEL_NAME)

            camera = cv2.VideoCapture(CAMERA_INDEX)

            if not camera.isOpened():
                self.send(("error", "Could not open webcam."))
                return

            self.send(("status", "Camera running"))

            while not self.stop_event.is_set():

                success, frame = camera.read()

                if not success:
                    self.send(("error", "Could not read webcam frame."))
                    break

                # Mirror the webcam preview
                frame = cv2.flip(frame, 1)

                results = model.track(
                    frame,
                    persist=True,
                    verbose=False,
                    conf=CONFIDENCE_THRESHOLD
                )

                result = results[0]

                people = []

                if result.keypoints is not None:

                    points = result.keypoints.xy.cpu().numpy()

                    if result.keypoints.conf is not None:
                        confidences = result.keypoints.conf.cpu().numpy()
                    else:
                        confidences = np.ones(
                            (len(points), 17),
                            dtype=float
                        )

                    boxes = result.boxes

                    track_ids = None

                    if boxes is not None and boxes.id is not None:
                        track_ids = boxes.id.int().cpu().tolist()

                    for person_index, keypoints in enumerate(points):

                        if track_ids is not None and person_index < len(track_ids):
                            person_id = int(track_ids[person_index])
                        else:
                            person_id = person_index + 1

                        person_conf = confidences[person_index]

                        action_name = self.action_engine.detect_action(
                            keypoints,
                            person_conf
                        )

                        people.append({
                            "id": person_id,
                            "action": action_name,
                            "keypoints": keypoints.copy(),
                            "confidences": person_conf.copy(),
                        })

                        previous = self.previous_actions.get(person_id)

                        if previous != action_name:
                            if action_name != "Unknown":
                                self.send((
                                    "log",
                                    f"Person {person_id}: {action_name}"
                                ))

                            self.previous_actions[person_id] = action_name

                # Remove people who are no longer present
                current_ids = {person["id"] for person in people}

                for old_id in list(self.previous_actions):
                    if old_id not in current_ids:
                        del self.previous_actions[old_id]

                annotated = self.draw_skeletons(frame, people)

                self.send(("frame", annotated, people))

                time.sleep(0.005)

        except Exception as error:
            self.send(("error", str(error)))

        finally:
            if camera is not None:
                camera.release()

            self.running = False
            self.send(("status", "Camera stopped"))

    @staticmethod
    def draw_skeletons(frame, people):

        output = frame.copy()

        for person in people:

            points = person["keypoints"]
            confidences = person["confidences"]

            for start, end in SKELETON:

                if (
                    confidences[start] >= CONFIDENCE_THRESHOLD
                    and confidences[end] >= CONFIDENCE_THRESHOLD
                ):

                    p1 = tuple(points[start].astype(int))
                    p2 = tuple(points[end].astype(int))

                    cv2.line(
                        output,
                        p1,
                        p2,
                        (0, 220, 255),
                        2
                    )

            for index, point in enumerate(points):

                if confidences[index] >= CONFIDENCE_THRESHOLD:

                    x, y = point.astype(int)

                    cv2.circle(
                        output,
                        (x, y),
                        4,
                        (255, 80, 220),
                        -1
                    )

            visible = points[5:7]
            visible_conf = confidences[5:7]

            if np.any(visible_conf >= CONFIDENCE_THRESHOLD):

                shoulder_points = visible[
                    visible_conf >= CONFIDENCE_THRESHOLD
                ]

                label_x = int(np.mean(shoulder_points[:, 0]))
                label_y = int(np.mean(shoulder_points[:, 1])) - 20

            else:
                label_x, label_y = 20, 30

            label = f"Person {person['id']}: {person['action']}"

            cv2.putText(
                output,
                label,
                (label_x, max(20, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 120),
                2
            )

        return output


# ============================================================
# ACTIVITY MONITOR WINDOW
# ============================================================

class ActivityMonitor:

    def __init__(self, parent, output_queue, vision_engine):

        self.window = tk.Toplevel(parent)
        self.window.title("Activity Monitor")
        self.window.geometry("1000x720")
        self.window.configure(bg="#10131c")

        self.output_queue = output_queue
        self.vision_engine = vision_engine

        self.current_image = None

        self.create_ui()

        self.window.protocol("WM_DELETE_WINDOW", self.hide_window)

    def create_ui(self):

        header = tk.Frame(
            self.window,
            bg="#171d2b",
            height=55
        )
        header.pack(fill="x")

        tk.Label(
            header,
            text="ACTIVITY MONITOR",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 17, "bold")
        ).pack(side="left", padx=20, pady=12)

        self.status_label = tk.Label(
            header,
            text="Camera stopped",
            bg="#171d2b",
            fg="#aaaaaa",
            font=("Segoe UI", 10)
        )
        self.status_label.pack(side="right", padx=20)

        content = tk.Frame(self.window, bg="#10131c")
        content.pack(fill="both", expand=True, padx=15, pady=15)

        # Webcam section
        video_frame = tk.Frame(content, bg="#171d2b")
        video_frame.pack(side="left", fill="both", expand=True, padx=(0, 10))

        tk.Label(
            video_frame,
            text="LIVE CAMERA",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=12, pady=10)

        self.video_label = tk.Label(
            video_frame,
            bg="#080b12",
            text="Start the camera from Action Studio",
            fg="#888888",
            font=("Segoe UI", 12)
        )
        self.video_label.pack(fill="both", expand=True, padx=10, pady=10)

        # Right side
        right = tk.Frame(content, bg="#10131c", width=310)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)

        tk.Label(
            right,
            text="DETECTED PEOPLE",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 11, "bold")
        ).pack(fill="x", pady=(0, 5))

        self.people_list = tk.Listbox(
            right,
            bg="#171d2b",
            fg="#eeeeee",
            selectbackground="#25465c",
            font=("Consolas", 10),
            height=8,
            relief="flat"
        )
        self.people_list.pack(fill="x", pady=(0, 15))

        tk.Label(
            right,
            text="EVENT TERMINAL",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 11, "bold")
        ).pack(fill="x", pady=(0, 5))

        self.terminal = ScrolledText(
            right,
            bg="#080b12",
            fg="#00ff9c",
            insertbackground="white",
            font=("Consolas", 9),
            relief="flat",
            wrap="word"
        )
        self.terminal.pack(fill="both", expand=True)

        self.terminal.configure(state="disabled")

        controls = tk.Frame(self.window, bg="#171d2b")
        controls.pack(fill="x")

        ttk.Button(
            controls,
            text="Start Camera",
            command=self.vision_engine.start
        ).pack(side="left", padx=10, pady=10)

        ttk.Button(
            controls,
            text="Stop Camera",
            command=self.vision_engine.stop
        ).pack(side="left", padx=5, pady=10)

    def log(self, message):

        timestamp = time.strftime("%H:%M:%S")

        self.terminal.configure(state="normal")
        self.terminal.insert(
            "end",
            f"[{timestamp}] {message}\n"
        )
        self.terminal.see("end")
        self.terminal.configure(state="disabled")

    def update_frame(self, frame):

        height, width = frame.shape[:2]

        max_width = 640
        max_height = 480

        scale = min(
            max_width / width,
            max_height / height
        )

        new_width = int(width * scale)
        new_height = int(height * scale)

        frame = cv2.resize(
            frame,
            (new_width, new_height)
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(rgb)
        photo = ImageTk.PhotoImage(image)

        self.video_label.configure(image=photo, text="")
        self.current_image = photo

    def update_people(self, people):

        self.people_list.delete(0, "end")

        for person in people:
            self.people_list.insert(
                "end",
                f"Person {person['id']}  |  {person['action']}"
            )

    def handle_message(self, message):

        kind = message[0]

        if kind == "frame":

            _, frame, people = message

            self.update_frame(frame)
            self.update_people(people)

        elif kind == "log":
            self.log(message[1])

        elif kind == "status":
            self.status_label.configure(text=message[1])
            self.log(message[1])

        elif kind == "error":
            self.status_label.configure(text="Error")
            self.log("ERROR: " + message[1])

    def hide_window(self):
        self.window.withdraw()

    def show_window(self):
        self.window.deiconify()
        self.window.lift()


# ============================================================
# ACTION STUDIO WINDOW
# ============================================================

class ActionStudio:

    def __init__(self, root):

        self.root = root
        self.root.title("Action Studio")
        self.root.geometry("850x650")
        self.root.configure(bg="#10131c")

        self.action_engine = ActionEngine()
        self.output_queue = queue.Queue(maxsize=3)

        self.vision_engine = VisionEngine(
            self.action_engine,
            self.output_queue
        )

        self.monitor = ActivityMonitor(
            root,
            self.output_queue,
            self.vision_engine
        )

        self.monitor.window.withdraw()

        self.create_ui()

        self.root.protocol("WM_DELETE_WINDOW", self.close_app)

        self.poll_queue()

    def create_ui(self):

        header = tk.Frame(
            self.root,
            bg="#171d2b",
            height=65
        )
        header.pack(fill="x")

        tk.Label(
            header,
            text="ACTION STUDIO",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 20, "bold")
        ).pack(side="left", padx=20, pady=15)

        ttk.Button(
            header,
            text="Open Activity Monitor",
            command=self.monitor.show_window
        ).pack(side="right", padx=15)

        main = tk.Frame(self.root, bg="#10131c")
        main.pack(fill="both", expand=True, padx=15, pady=15)

        # Left: actions
        left = tk.Frame(main, bg="#171d2b", width=280)
        left.pack(side="left", fill="y", padx=(0, 10))
        left.pack_propagate(False)

        tk.Label(
            left,
            text="YOUR ACTIONS",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", padx=12, pady=12)

        self.action_list = tk.Listbox(
            left,
            bg="#0b101a",
            fg="white",
            selectbackground="#20536a",
            font=("Segoe UI", 11),
            relief="flat"
        )
        self.action_list.pack(fill="both", expand=True, padx=10, pady=5)

        ttk.Button(
            left,
            text="Delete Selected",
            command=self.delete_action
        ).pack(fill="x", padx=10, pady=10)

        # Right: action creator
        right = tk.Frame(main, bg="#171d2b")
        right.pack(side="right", fill="both", expand=True)

        tk.Label(
            right,
            text="CREATE ACTION",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 12, "bold")
        ).pack(anchor="w", padx=15, pady=12)

        tk.Label(
            right,
            text="Action name",
            bg="#171d2b",
            fg="white"
        ).pack(anchor="w", padx=15)

        self.action_name = ttk.Entry(right)
        self.action_name.pack(fill="x", padx=15, pady=5)

        tk.Label(
            right,
            text="ANGLE RULE",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=15, pady=(15, 5))

        self.joint_a = tk.StringVar(value="Left Shoulder")
        self.joint_b = tk.StringVar(value="Left Elbow")
        self.joint_c = tk.StringVar(value="Left Wrist")

        self.operator = tk.StringVar(value="<")
        self.low_value = tk.StringVar(value="90")
        self.high_value = tk.StringVar(value="120")

        self.make_combo(right, "Point A", self.joint_a, list(JOINTS.keys()))
        self.make_combo(right, "Vertex B", self.joint_b, list(JOINTS.keys()))
        self.make_combo(right, "Point C", self.joint_c, list(JOINTS.keys()))

        self.make_combo(
            right,
            "Condition",
            self.operator,
            [">", "<", ">=", "<=", "Between"]
        )

        values = tk.Frame(right, bg="#171d2b")
        values.pack(fill="x", padx=15, pady=5)

        tk.Label(
            values,
            text="Threshold",
            bg="#171d2b",
            fg="white"
        ).pack(side="left")

        ttk.Entry(
            values,
            textvariable=self.low_value,
            width=8
        ).pack(side="left", padx=8)

        tk.Label(
            values,
            text="Second threshold (Between only)",
            bg="#171d2b",
            fg="white"
        ).pack(side="left", padx=5)

        ttk.Entry(
            values,
            textvariable=self.high_value,
            width=8
        ).pack(side="left", padx=5)

        ttk.Button(
            right,
            text="Add Rule",
            command=self.add_rule
        ).pack(anchor="w", padx=15, pady=10)

        tk.Label(
            right,
            text="RULES FOR THIS ACTION",
            bg="#171d2b",
            fg="#00e5ff",
            font=("Segoe UI", 11, "bold")
        ).pack(anchor="w", padx=15, pady=(10, 5))

        self.rule_list = tk.Listbox(
            right,
            bg="#0b101a",
            fg="white",
            selectbackground="#20536a",
            font=("Consolas", 9),
            height=7,
            relief="flat"
        )
        self.rule_list.pack(fill="both", expand=True, padx=15, pady=5)

        buttons = tk.Frame(right, bg="#171d2b")
        buttons.pack(fill="x", padx=15, pady=10)

        ttk.Button(
            buttons,
            text="Remove Rule",
            command=self.remove_rule
        ).pack(side="left")

        ttk.Button(
            buttons,
            text="Save Action",
            command=self.save_action
        ).pack(side="right")

        self.pending_rules = []

        footer = tk.Frame(self.root, bg="#171d2b")
        footer.pack(fill="x")

        ttk.Button(
            footer,
            text="Start Camera",
            command=self.vision_engine.start
        ).pack(side="left", padx=15, pady=10)

        ttk.Button(
            footer,
            text="Stop Camera",
            command=self.vision_engine.stop
        ).pack(side="left", padx=5, pady=10)

        tk.Label(
            footer,
            text="One camera • One YOLO engine • Two windows",
            bg="#171d2b",
            fg="#888888",
            font=("Segoe UI", 9)
        ).pack(side="right", padx=15)

    def make_combo(self, parent, label, variable, values):

        row = tk.Frame(parent, bg="#171d2b")
        row.pack(fill="x", padx=15, pady=4)

        tk.Label(
            row,
            text=label,
            width=15,
            anchor="w",
            bg="#171d2b",
            fg="white"
        ).pack(side="left")

        ttk.Combobox(
            row,
            textvariable=variable,
            values=values,
            state="readonly"
        ).pack(side="left", fill="x", expand=True)

    def add_rule(self):

        try:
            low = float(self.low_value.get())
            high = float(self.high_value.get())

            if not 0 <= low <= 180 or not 0 <= high <= 180:
                raise ValueError

            if self.operator.get() == "Between" and low > high:
                messagebox.showerror(
                    "Invalid range",
                    "The first threshold must be lower than the second."
                )
                return

        except ValueError:
            messagebox.showerror(
                "Invalid threshold",
                "Enter valid angles between 0 and 180."
            )
            return

        rule = {
            "joints": (
                self.joint_a.get(),
                self.joint_b.get(),
                self.joint_c.get()
            ),
            "operator": self.operator.get(),
            "low": low,
            "high": high
        }

        self.pending_rules.append(rule)

        description = (
            f"{rule['joints'][0]} -> "
            f"{rule['joints'][1]} -> "
            f"{rule['joints'][2]} | "
            f"{rule['operator']} {rule['low']}"
        )

        if rule["operator"] == "Between":
            description += f" and {rule['high']}"

        self.rule_list.insert("end", description)

    def remove_rule(self):

        selection = self.rule_list.curselection()

        if not selection:
            return

        index = selection[0]

        self.rule_list.delete(index)
        self.pending_rules.pop(index)

    def save_action(self):

        name = self.action_name.get().strip()

        if not name:
            messagebox.showerror(
                "Missing name",
                "Enter an action name."
            )
            return

        if not self.pending_rules:
            messagebox.showerror(
                "No rules",
                "Add at least one angle rule."
            )
            return

        action = {
            "name": name,
            "rules": [rule.copy() for rule in self.pending_rules]
        }

        self.action_engine.add_action(action)

        self.action_list.insert("end", name)

        self.action_name.delete(0, "end")
        self.pending_rules.clear()
        self.rule_list.delete(0, "end")

        messagebox.showinfo(
            "Action saved",
            f"'{name}' has been added."
        )

    def delete_action(self):

        selection = self.action_list.curselection()

        if not selection:
            return

        index = selection[0]

        self.action_engine.delete_action(index)
        self.action_list.delete(index)

    def poll_queue(self):

        try:
            while True:
                message = self.output_queue.get_nowait()
                self.monitor.handle_message(message)

        except queue.Empty:
            pass

        if self.root.winfo_exists():
            self.root.after(20, self.poll_queue)

    def close_app(self):

        self.vision_engine.stop()
        self.root.destroy()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ActionStudio(root)

    root.mainloop()
