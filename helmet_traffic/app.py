"""Desktop folder picker. All Tk updates run on the main thread."""
import json
import os
from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pipeline import BASE, load_config, process_folder


class App:
    def __init__(self, root):
        self.root, self.config = root, load_config()
        self.messages, self.stop = queue.Queue(), threading.Event()
        self.running, self.last_result = False, None
        root.title("AI giao thông — Phát hiện không đội mũ")
        root.geometry("880x580")
        root.minsize(700, 460)
        body = ttk.Frame(root, padding=18)
        body.pack(fill="both", expand=True)
        ttk.Label(body, text="NHẬN DIỆN NGƯỜI ĐI XE MÁY KHÔNG ĐỘI MŨ", font=("Segoe UI", 14, "bold")).pack(anchor="w", pady=(0, 14))
        self.source = tk.StringVar(value=self.config["source"])
        self.weights = tk.StringVar(value=self.config["weights"])
        self.field(body, "Thư mục ảnh và video", self.source, self.choose_source)
        self.field(body, "Mô hình đã huấn luyện (.pt)", self.weights, self.choose_weights)
        ttk.Label(body, text="Xử lý cả thư mục con. Ảnh là kết quả nghi vấn; video xác nhận qua nhiều khung hình.", wraplength=800).pack(anchor="w", pady=6)
        row = ttk.Frame(body)
        row.pack(fill="x", pady=10)
        self.start_button = ttk.Button(row, text="Bắt đầu nhận diện", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(row, text="Dừng", command=self.stop.set, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        ttk.Button(row, text="Mở kết quả", command=self.open_results).pack(side="left")
        self.status = tk.StringVar(value="Sẵn sàng. Cần huấn luyện mô hình trước lần nhận diện đầu tiên.")
        ttk.Label(body, textvariable=self.status, wraplength=800).pack(anchor="w", pady=5)
        self.logs = ScrolledText(body, height=14, font=("Consolas", 10), state="disabled")
        self.logs.pack(fill="both", expand=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(150, self.poll)

    def field(self, parent, label, variable, command):
        ttk.Label(parent, text=label).pack(anchor="w")
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(4, 10))
        ttk.Entry(row, textvariable=variable).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Chọn…", command=command).pack(side="right", padx=(8, 0))

    def choose_source(self):
        value = filedialog.askdirectory(title="Chọn thư mục ảnh/video")
        if value:
            self.source.set(value)

    def choose_weights(self):
        value = filedialog.askopenfilename(filetypes=[("Mô hình YOLO", "*.pt")])
        if value:
            self.weights.set(value)

    def start(self):
        if self.running:
            return
        self.config.update(source=self.source.get().strip(), weights=self.weights.get().strip())
        if not Path(self.config["source"]).is_dir():
            messagebox.showerror("Thiếu thư mục", "Thư mục ảnh/video không tồn tại.")
            return
        if not Path(self.config["weights"]).is_file():
            messagebox.showinfo("Cần mô hình", "Chưa có mô hình. Xem README.md: tải dữ liệu, huấn luyện, rồi chọn models/best.pt.")
            return
        self.running = True
        self.stop.clear()
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.status.set("Đang xử lý…")
        (BASE / "config.json").write_text(json.dumps(self.config, ensure_ascii=False, indent=2), encoding="utf-8")
        threading.Thread(target=self.worker, args=(dict(self.config),), daemon=True).start()

    def worker(self, config):
        try:
            self.messages.put(("done", process_folder(config, lambda m: self.messages.put(("log", m)), self.stop)))
        except Exception as exc:
            self.messages.put(("error", str(exc)))

    def poll(self):
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == "log":
                    self.logs.config(state="normal")
                    self.logs.insert("end", value + "\n")
                    self.logs.see("end")
                    self.logs.config(state="disabled")
                else:
                    self.running = False
                    self.start_button.config(state="normal")
                    self.stop_button.config(state="disabled")
                    if kind == "error":
                        self.status.set("Chưa hoàn tất: " + value)
                        messagebox.showerror("Không xử lý được", value)
                    else:
                        self.last_result, summary = value
                        state = "Đã dừng" if summary["cancelled"] else "Hoàn tất"
                        self.status.set(f"{state}: {summary['images_processed']} ảnh, {summary['videos_processed']} video; "
                                        f"{summary['video_confirmed_track_events']} lượt track không mũ; {len(summary['errors'])} lỗi.")
        except queue.Empty:
            pass
        self.root.after(150, self.poll)

    def open_results(self):
        path = self.last_result or Path(self.config["output"])
        Path(path).mkdir(parents=True, exist_ok=True)
        os.startfile(str(path))

    def close(self):
        if self.running:
            self.stop.set()
            self.status.set("Đang dừng và đóng video. Đóng cửa sổ lần nữa khi hoàn tất.")
        else:
            self.root.destroy()


if __name__ == "__main__":
    App(tk.Tk())
    tk.mainloop()
