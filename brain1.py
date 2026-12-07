
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import numpy as np
import threading
import queue
import time
import math

from PIL import Image, ImageTk
from ultralytics import YOLO


# =========================================================
# CONFIGURATION
# =========================================================

MODEL_NAME = "yolo11n-pose.pt"
CAMERA_ID = 0

KEYPOINTS = {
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

JOINT_NAMES = list(KEYPOINTS.keys())

# An angle at or below this value is ignored.
ZERO_ANGLE_EPSILON = 0.5

KEYPOINT_CONFIDENCE = 0.4


# =========================================================
# ANGLE CALCULATION
# =========================================================

def calculate_angle(a, b, c):
    """
    Calculate angle ABC.
    B is the vertex.

    Returns None for invalid or zero-degree angles.
    """

    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    if not all(np.all(np.isfinite(p)) for p in [a, b, c]):
        return None

    ba = a - b
    bc = c - b

    norm_a = np.linalg.norm(ba)
    norm_c = np.linalg.norm(bc)

    if norm_a < 1e-6 or norm_c < 1e-6:
        return None

    cosine = np.dot(ba, bc) / (norm_a * norm_c)
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = math.degrees(math.acos(cosine))

    if angle <= ZERO_ANGLE_EPSILON:
        return None

    return angle


# =========================================================
# RULE ENGINE
# =========================================================

def evaluate_rule(rule, points, confidences):

    indices = [
        KEYPOINTS[rule["a"]],
        KEYPOINTS[rule["b"]],
        KEYPOINTS[rule["c"]]
    ]

    # Ignore missing or low-confidence joints
    for index in indices:
        if index >= len(points):
            return None

        if not np.all(np.isfinite(points[index])):
            return None

        if confidences is not None:
            if confidences[index] < KEYPOINT_CONFIDENCE:
                return None

    a, b, c = [points[i] for i in indices]

    angle = calculate_angle(a, b, c)

    # Invalid or zero-degree angle: ignore
    if angle is None:
        return None

    op = rule["operator"]
    low = rule["low"]
    high = rule["high"]

    if op == "<":
        matched = angle < low

    elif op == ">":
        matched = angle > low

    elif op == "<=":
        matched = angle <= low

    elif op == ">=":
        matched = angle >= low

    elif op == "Between":
        matched = low <= angle <= high

    else:
        matched = False

    return {
        "angle": angle,
        "matched": matched,
        "description": (
            f"{rule['a']} - {rule['b']} - {rule['c']}: "
            f"{angle:.1f}°"
        )
    }


def evaluate_action(action, points, confidences):

    rules = action["rules"]

    if not rules:
        return False, []

    results = []

    for rule in rules:

        result = evaluate_rule(rule, points, confidences)

        # Missing or invalid angles do not count as a match.
        if result is None:
            return False, results

        results.append(result)

    # All rules must match
    matched = all(r["matched"] for r in results)

    return matched, results


def recognize_actions(actions, points, confidences):

    recognized = []
    angle_information = []

    for action in actions:

        matched, results = evaluate_action(
            action,
            points,
            confidences
        )

        if matched:
            recognized.append(action["name"])

        for result in results:
            angle_information.append(result["description"])

    return recognized, angle_information


# =========================================================
# TKINTER APPLICATION
# =========================================================

class ActionStudio:

    def __init__(self, root):

        self.root = root
        self.root.title("YOLO Action Recognition Studio")
        self.root.geometry("1250x800")
        self.root.minsize(1000, 650)

        self.root.configure(bg="#111827")

        self.running = False
        self.worker = None

        self.frame_queue = queue.Queue(maxsize=2)
        self.status_queue = queue.Queue()

        self.actions = []

        self.camera = None
        self.model = None

        self.create_interface()

        self.root.protocol("WM_DELETE_WINDOW", self.close)

    # -----------------------------------------------------
    # INTERFACE
    # -----------------------------------------------------

    def create_interface(self):

        style = ttk.Style()
        style.theme_use("clam")

        style.configure(
            "TCombobox",
            fieldbackground="#1f2937",
            background="#374151",
            foreground="white"
        )

        header = tk.Frame(
            self.root,
            bg="#0b1220",
            height=65
        )
        header.pack(fill="x")

        tk.Label(
            header,
            text="YOLO ACTION STUDIO",
            bg="#0b1220",
            fg="#38bdf8",
            font=("Arial", 20, "bold")
        ).pack(side="left", padx=20, pady=15)

        tk.Label(
            header,
            text="POSE TRACKING  /  CUSTOM ANGLE RULES",
            bg="#0b1220",
            fg="#94a3b8",
            font=("Arial", 9)
        ).pack(side="right", padx=20)

        main = tk.Frame(
            self.root,
            bg="#111827"
        )
        main.pack(fill="both", expand=True, padx=12, pady=12)

        # LEFT: CAMERA
        left = tk.Frame(
            main,
            bg="#1f2937",
            width=760
        )
        left.pack(
            side="left",
            fill="both",
            expand=True,
            padx=(0, 8)
        )

        tk.Label(
            left,
            text="LIVE CAMERA",
            bg="#1f2937",
            fg="white",
            font=("Arial", 12, "bold")
        ).pack(anchor="w", padx=12, pady=10)

        self.video_label = tk.Label(
            left,
            bg="#020617",
            text="Camera stopped",
            fg="#64748b",
            font=("Arial", 15)
        )
        self.video_label.pack(
            fill="both",
            expand=True,
            padx=10,
            pady=5
        )

        controls = tk.Frame(left, bg="#1f2937")
        controls.pack(fill="x", pady=10)

        self.start_button = tk.Button(
            controls,
            text="START CAMERA",
            command=self.start_camera,
            bg="#0284c7",
            fg="white",
            relief="flat",
            padx=20,
            pady=9
        )
        self.start_button.pack(side="left", padx=12)

        self.stop_button = tk.Button(
            controls,
            text="STOP",
            command=self.stop_camera,
            bg="#dc2626",
            fg="white",
            relief="flat",
            padx=20,
            pady=9
        )
        self.stop_button.pack(side="left")

        self.status_label = tk.Label(
            controls,
            text="OFFLINE",
            bg="#1f2937",
            fg="#f87171"
        )
        self.status_label.pack(side="right", padx=15)

        # RIGHT: RULE EDITOR
        right = tk.Frame(
            main,
            bg="#1e293b",
            width=390
        )
        right.pack(
            side="right",
            fill="y"
        )
        right.pack_propagate(False)

        tk.Label(
            right,
            text="ACTION CONFIGURATION",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Arial", 12, "bold")
        ).pack(anchor="w", padx=12, pady=12)

        # ACTION NAME
        self.action_name = tk.StringVar()

        tk.Label(
            right,
            text="Action name",
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12)

        tk.Entry(
            right,
            textvariable=self.action_name,
            bg="#334155",
            fg="white",
            insertbackground="white",
            relief="flat"
        ).pack(fill="x", padx=12, pady=5)

        tk.Button(
            right,
            text="+ CREATE ACTION",
            command=self.create_action,
            bg="#0369a1",
            fg="white",
            relief="flat"
        ).pack(fill="x", padx=12, pady=5)

        ttk.Separator(right).pack(fill="x", pady=10)

        # ACTION SELECTION
        tk.Label(
            right,
            text="Select action",
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12)

        self.action_selector = ttk.Combobox(
            right,
            state="readonly"
        )
        self.action_selector.pack(fill="x", padx=12, pady=5)

        # JOINT RULE EDITOR
        tk.Label(
            right,
            text="ANGLE RULE EDITOR",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Arial", 10, "bold")
        ).pack(anchor="w", padx=12, pady=(12, 5))

        self.joint_a = tk.StringVar(value="Left Shoulder")
        self.joint_b = tk.StringVar(value="Left Elbow")
        self.joint_c = tk.StringVar(value="Left Wrist")

        self.create_combo("Joint A", self.joint_a)
        self.create_combo("Vertex / Joint B", self.joint_b)
        self.create_combo("Joint C", self.joint_c)

        self.operator = tk.StringVar(value="<")

        tk.Label(
            right,
            text="Comparison",
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12)

        ttk.Combobox(
            right,
            textvariable=self.operator,
            values=["<", ">", "<=", ">=", "Between"],
            state="readonly"
        ).pack(fill="x", padx=12, pady=4)

        self.low_value = tk.StringVar(value="90")
        self.high_value = tk.StringVar(value="150")

        tk.Label(
            right,
            text="Angle threshold (degrees)",
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12)

        threshold_frame = tk.Frame(right, bg="#1e293b")
        threshold_frame.pack(fill="x", padx=12, pady=5)

        tk.Entry(
            threshold_frame,
            textvariable=self.low_value,
            width=10
        ).pack(side="left")

        tk.Label(
            threshold_frame,
            text="  To  ",
            bg="#1e293b",
            fg="white"
        ).pack(side="left")

        tk.Entry(
            threshold_frame,
            textvariable=self.high_value,
            width=10
        ).pack(side="left")

        tk.Button(
            right,
            text="+ ADD ANGLE RULE",
            command=self.add_rule,
            bg="#0891b2",
            fg="white",
            relief="flat"
        ).pack(fill="x", padx=12, pady=8)

        # RULE LIST
        tk.Label(
            right,
            text="Configured rules (AND logic)",
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12, pady=5)

        self.rule_list = tk.Listbox(
            right,
            bg="#0f172a",
            fg="#e2e8f0",
            selectbackground="#0369a1",
            height=8,
            relief="flat"
        )
        self.rule_list.pack(
            fill="both",
            expand=True,
            padx=12,
            pady=5
        )

        tk.Button(
            right,
            text="REMOVE SELECTED RULE",
            command=self.remove_rule,
            bg="#7f1d1d",
            fg="white",
            relief="flat"
        ).pack(fill="x", padx=12, pady=5)

        ttk.Separator(right).pack(fill="x", pady=10)

        tk.Label(
            right,
            text="LIVE RECOGNITION",
            bg="#1e293b",
            fg="#38bdf8",
            font=("Arial", 10, "bold")
        ).pack(anchor="w", padx=12)

        self.recognition_label = tk.Label(
            right,
            text="Waiting for camera...",
            bg="#1e293b",
            fg="#86efac",
            justify="left",
            wraplength=350
        )
        self.recognition_label.pack(
            anchor="w",
            padx=12,
            pady=10
        )

    def create_combo(self, label, variable):

        tk.Label(
            self.root,
            text="",
            bg="#111827"
        )

        tk.Label(
            self.root,
            text="",
            bg="#111827"
        )

        # The editor controls are placed in the right panel.
        # Find the right panel from the root's children.
        right = self.root.winfo_children()[1].winfo_children()[1]

        tk.Label(
            right,
            text=label,
            bg="#1e293b",
            fg="white"
        ).pack(anchor="w", padx=12)

        ttk.Combobox(
            right,
            textvariable=variable,
            values=JOINT_NAMES,
            state="readonly"
        ).pack(fill="x", padx=12, pady=3)

    # -----------------------------------------------------
    # ACTION MANAGEMENT
    # -----------------------------------------------------

    def create_action(self):

        name = self.action_name.get().strip()

        if not name:
            messagebox.showwarning(
                "Missing name",
                "Enter an action name."
            )
            return

        if any(a["name"].lower() == name.lower() for a in self.actions):
            messagebox.showwarning(
                "Duplicate",
                "This action already exists."
            )
            return

        self.actions.append({
            "name": name,
            "rules": []
        })

        self.refresh_action_selector()

        self.action_name.set("")

        self.action_selector.set(name)
        self.refresh_rules()

    def refresh_action_selector(self):

        self.action_selector["values"] = [
            action["name"] for action in self.actions
        ]

    def selected_action(self):

        name = self.action_selector.get()

        for action in self.actions:
            if action["name"] == name:
                return action

        return None

    def add_rule(self):

        action = self.selected_action()

        if action is None:
            messagebox.showwarning(
                "No action",
                "Create and select an action first."
            )
            return

        try:
            low = float(self.low_value.get())
            high = float(self.high_value.get())

            if not 0 <= low <= 180 or not 0 <= high <= 180:
                raise ValueError

            if self.operator.get() == "Between" and low > high:
                raise ValueError

        except ValueError:
            messagebox.showerror(
                "Invalid angle",
                "Enter valid angles between 0 and 180."
            )
            return

        rule = {
            "a": self.joint_a.get(),
            "b": self.joint_b.get(),
            "c": self.joint_c.get(),
            "operator": self.operator.get(),
            "low": low,
            "high": high
        }

        action["rules"].append(rule)

        self.refresh_rules()

    def refresh_rules(self, event=None):

        self.rule_list.delete(0, tk.END)

        action = self.selected_action()

        if action is None:
            return

        for i, rule in enumerate(action["rules"]):

            op = rule["operator"]

            if op == "Between":
                condition = f"{rule['low']}° to {rule['high']}°"
            else:
                condition = f"{op} {rule['low']}°"

            description = (
                f"{i+1}. {rule['a']} - {rule['b']} - "
                f"{rule['c']} : {condition}"
            )

            self.rule_list.insert(tk.END, description)

    def remove_rule(self):

        action = self.selected_action()

        if action is None:
            return

        selected = self.rule_list.curselection()

        if not selected:
            return

        del action["rules"][selected[0]]

        self.refresh_rules()

    # -----------------------------------------------------
    # CAMERA CONTROL
    # -----------------------------------------------------

    def start_camera(self):

        if self.running:
            return

        self.running = True

        self.start_button.config(state="disabled")

        self.status_label.config(
            text="STARTING...",
            fg="#facc15"
        )

        self.worker = threading.Thread(
            target=self.camera_worker,
            daemon=True
        )

        self.worker.start()

        self.root.after(30, self.update_ui)

    def stop_camera(self):

        self.running = False

        self.status_label.config(
            text="STOPPING...",
            fg="#facc15"
        )

    def camera_worker(self):

        camera = None

        try:

            model = YOLO(MODEL_NAME)

            camera = cv2.VideoCapture(CAMERA_ID)

            if not camera.isOpened():
                raise RuntimeError("Could not open webcam.")

            self.status_queue.put("ONLINE")

            while self.running:

                success, frame = camera.read()

                if not success:
                    raise RuntimeError("Could not read a frame from the webcam.")

                result = model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    conf=0.45,
                    verbose=False
                )[0]

                annotated = result.plot()

                descriptions = []

                if result.boxes is not None and result.keypoints is not None:

                    boxes = result.boxes.xyxy.cpu().numpy()
                    poses = result.keypoints.xy.cpu().numpy()

                    if result.boxes.id is not None:
                        ids = (
                            result.boxes.id.cpu()
                            .numpy()
                            .astype(int)
                        )
                    else:
                        ids = np.arange(len(boxes))

                    if result.keypoints.conf is not None:
                        confidences = (
                            result.keypoints.conf.cpu().numpy()
                        )
                    else:
                        confidences = None

                    for i, (box, points, person_id) in enumerate(
                        zip(boxes, poses, ids)
                    ):

                        person_conf = (
                            confidences[i]
                            if confidences is not None
                            else None
                        )

                        # Read latest configured actions
                        current_actions = list(self.actions)

                        recognized, angle_info = recognize_actions(
                            current_actions,
                            points,
                            person_conf
                        )

                        if recognized:
                            description = ", ".join(recognized)
                        else:
                            description = "No configured action matched"

                        descriptions.append(
                            f"Person {person_id}: {description}"
                        )

                        x1, y1 = int(box[0]), int(box[1])

                        cv2.putText(
                            annotated,
                            f"ID {person_id}: {description}",
                            (x1, max(y1 - 12, 20)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.55,
                            (0, 255, 100),
                            2
                        )

                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass

                self.frame_queue.put((
                    annotated,
                    descriptions
                ))

        except Exception as e:
            self.status_queue.put(f"ERROR: {e}")

        finally:
            if camera is not None:
                camera.release()
            self.running = False

    # -----------------------------------------------------
    # UI UPDATES
    # -----------------------------------------------------

    def update_ui(self):

        try:
            while True:
                status = self.status_queue.get_nowait()

                if status.startswith("ERROR"):
                    self.status_label.config(
                        text="ERROR",
                        fg="#f87171"
                    )
                    self.start_button.config(state="normal")
                    messagebox.showerror("Camera error", status)

                elif status == "ONLINE":
                    self.status_label.config(
                        text="LIVE",
                        fg="#4ade80"
                    )

        except queue.Empty:
            pass

        try:

            frame, descriptions = self.frame_queue.get_nowait()

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            image = Image.fromarray(frame)

            image.thumbnail((740, 520))

            photo = ImageTk.PhotoImage(image)

            self.video_label.configure(image=photo, text="")
            self.video_label.image = photo

            self.recognition_label.configure(
                text="\n".join(descriptions)
                if descriptions
                else "No person detected"
            )

        except queue.Empty:
            pass

        if not self.running:
            self.start_button.config(state="normal")

            if self.status_label.cget("text") != "ERROR":
                self.status_label.config(
                    text="OFFLINE",
                    fg="#f87171"
                )

            self.video_label.configure(
                image="",
                text="Camera stopped"
            )
            self.video_label.image = None

            return

        self.root.after(30, self.update_ui)

    # -----------------------------------------------------
    # SHUTDOWN
    # -----------------------------------------------------

    def close(self):

        self.running = False
        self.root.destroy()


# =========================================================
# START APPLICATION
# =========================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = ActionStudio(root)

    app.action_selector.bind(
        "<<ComboboxSelected>>",
        app.refresh_rules
    )

    root.mainloop()
