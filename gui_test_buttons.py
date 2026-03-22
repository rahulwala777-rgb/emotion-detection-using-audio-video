import tkinter as tk

# Create main window
root = tk.Tk()
root.title("Test Buttons")
root.geometry("400x300")
root.configure(bg="#2c2f33")

# Frame for buttons
button_frame = tk.Frame(root, bg="#2c2f33")
button_frame.pack(pady=50)

# Start button
start_btn = tk.Button(button_frame, text="▶ Start", bg="#7289da", fg="white", width=12)
start_btn.pack(side="left", padx=10)

# Stop button
stop_btn = tk.Button(button_frame, text="⏹ Stop", bg="#99aab5", fg="black", width=12)
stop_btn.pack(side="left", padx=10)

root.mainloop()
