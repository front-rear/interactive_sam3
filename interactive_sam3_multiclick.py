#!/usr/bin/env python
# coding: utf-8

"""
Interactive SAM3 Video Segmentation Script (Multi-click)
This script allows users to interactively segment objects in a video using SAM 3.
It opens a UI window where users can click any number of times to select objects.
Press 'q', 'Enter', or 'Space' to finish selection.
"""

import os
import sys
import argparse
import glob
import subprocess
import random
import cv2
import torch
import numpy as np
import matplotlib
# matplotlib.use('Agg') # Disable Agg backend to allow UI if needed
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.backends.backend_agg import FigureCanvasAgg

# Import SAM3 modules
import sam3
from sam3.model_builder import build_sam3_video_predictor
from sam3.visualization_utils import (
    load_frame,
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
)

# --- Configuration ---
CHECKPOINT_PATH = "/home/fr/权重/sam3.pt"
VIDEO_PATH = "/home/fr/7c47632b2304b7588007693869ad6add.mp4"
# VIDEO_PATH = "/home/fr/sam3/assets/videos/bedroom.mp4"

OUTPUT_DIR = os.path.dirname(os.path.abspath(VIDEO_PATH)) or os.getcwd()
OUTPUT_VIDEO_NAME = os.path.join(OUTPUT_DIR, "VIS.mp4")
OUTPUT_MASK_VIDEO_NAME = os.path.join(OUTPUT_DIR, "0_MaskColor.mp4")

# --- Helper Functions ---

def load_video_frames(video_path):
    """Loads video frames from an MP4 file or a directory of JPEGs."""
    if isinstance(video_path, str) and video_path.endswith(".mp4"):
        cap = cv2.VideoCapture(video_path)
        video_frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            video_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    else:
        video_frames = glob.glob(os.path.join(video_path, "*.jpg"))
        try:
            video_frames.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        except ValueError:
            print("Frame names not in <index>.jpg format, falling back to lexicographic sort.")
            video_frames.sort()
    return video_frames

def propagate_in_video(predictor, session_id):
    """Propagates segmentation from frame 0 to the end of the video."""
    outputs_per_frame = {}
    for response in predictor.handle_stream_request(
        request=dict(
            type="propagate_in_video",
            session_id=session_id,
        )
    ):
        outputs_per_frame[response["frame_index"]] = response["outputs"]
    return outputs_per_frame

def abs_to_rel_coords(coords, img_width, img_height):
    """Convert absolute coordinates to relative coordinates (0-1 range)."""
    return [[x / img_width, y / img_height] for x, y in coords]

def get_user_clicks(frame):
    """
    Opens a Tkinter window for user to click points.
    Finishes when 'q', 'Enter', or 'Space' is pressed.
    Returns list of (x, y) tuples.
    """
    import tkinter as tk
    from PIL import ImageTk, Image

    print(f"DEBUG: Frame shape: {frame.shape}, dtype: {frame.dtype}")
    
    # Create root window
    root = tk.Tk()
    root.title("Select Objects - Click points. Press 'q', 'Enter', or 'Space' to finish.")
    
    # Convert numpy array (RGB) to PIL Image
    pil_img = Image.fromarray(frame)
    tk_img = ImageTk.PhotoImage(pil_img)
    
    # Create canvas matching image size
    canvas = tk.Canvas(root, width=pil_img.width, height=pil_img.height)
    canvas.pack()
    
    # Display image
    canvas.create_image(0, 0, anchor=tk.NW, image=tk_img)
    
    coords = []
    
    def on_click(event):
        print(f"User clicked at: {event.x}, {event.y}")
        coords.append((event.x, event.y))
        
        # Draw small circle (red with white border for visibility)
        canvas.create_oval(event.x-4, event.y-4, event.x+4, event.y+4, fill='red', outline='white', width=1)
        root.title(f"Select Objects - {len(coords)} points. Press 'q', 'Enter', or 'Space' to finish.")
        
    def on_key(event):
        # Allow Enter (Return), q, or space to finish
        if event.keysym in ['Return', 'q', 'space', 'Q']: 
            print("Finishing selection...")
            root.quit()

    canvas.bind("<Button-1>", on_click)
    root.bind("<Key>", on_key)
    
    # Bring window to front
    root.lift()
    root.attributes('-topmost',True)
    root.after_idle(root.attributes,'-topmost',False)
    
    print("Please click on the object(s) in the popup window.")
    print("Press 'q', 'Enter', or 'Space' on your keyboard to finish selection.")
    
    # Force focus so key events are caught
    root.focus_force()

    root.mainloop()
    
    try:
        root.destroy()
    except tk.TclError:
        pass # Window might be already destroyed
    
    if not coords:
        print("Warning: No points selected!")
        
    return coords

# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser(description="SAM3 Interactive Video Segmentation")
    parser.add_argument("--prompts", type=str, default=None, help="Comma separated x,y coordinates (e.g. '535,470') to skip UI")
    args = parser.parse_args()

    # 1. Setup Model
    print("Initializing SAM3 model...")
    # Select single GPU with most free memory
    gpus_to_use = []
    if torch.cuda.is_available():
        max_free = 0
        best_gpu = 0
        for i in range(torch.cuda.device_count()):
            try:
                free_mem, _ = torch.cuda.mem_get_info(i)
                if free_mem > max_free:
                    max_free = free_mem
                    best_gpu = i
            except:
                continue
        gpus_to_use = [best_gpu]
        print(f"Selected GPU {best_gpu} with {max_free / 1024**3:.2f} GB free memory.")
    
    predictor = build_sam3_video_predictor(
        gpus_to_use=gpus_to_use,
        checkpoint_path=CHECKPOINT_PATH
    )

    # 2. Load Video
    print(f"Loading video from {VIDEO_PATH}...")
    video_frames_for_vis = load_video_frames(VIDEO_PATH)
    if not video_frames_for_vis:
        print("Error: No frames loaded.")
        return

    # Detect FPS
    fps = 10.0
    if isinstance(VIDEO_PATH, str) and VIDEO_PATH.endswith(".mp4"):
        cap = cv2.VideoCapture(VIDEO_PATH)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
    print(f"Output video will use FPS: {fps}")

    # 3. Start Session
    print("Starting inference session...")
    response = predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=VIDEO_PATH,
        )
    )
    session_id = response["session_id"]

    # 4. Initialize Cache
    print("Initializing session state...")
    _ = predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=0,
            text="initialization_dummy", 
        )
    )
    # Propagate to populate cache
    _ = propagate_in_video(predictor, session_id)
    
    # Cleaning up dummy object
    # Assuming the dummy got ID 0, 1, or 2. We remove them to be clean.
    for remove_id in [0, 1, 2]:
        try:
             predictor.handle_request(
                request=dict(
                    type="remove_object",
                    session_id=session_id,
                    obj_id=remove_id,
                )
            )
        except:
            pass

    # 5. Get User Input
    first_frame_vis = load_frame(video_frames_for_vis[0])
    img_height, img_width = first_frame_vis.shape[:2]
    
    # Determine click points
    click_coords_list = get_user_clicks(first_frame_vis)
    print(f"Total collected clicks: {len(click_coords_list)}")
    
    if len(click_coords_list) == 0:
        print("No clicks provided. Exiting.")
        predictor.shutdown()
        return

    # 6. Add Point Prompts (Unique object ID for each click)
    for i, (cx, cy) in enumerate(click_coords_list):
        obj_id = i + 1  # IDs start from 1
        print(f"Adding point prompt at ({cx}, {cy}) for Object ID {obj_id}...")
        
        points_abs = np.array([[cx, cy]])
        labels = np.array([1]) # Positive click

        points_tensor = torch.tensor(
            abs_to_rel_coords(points_abs, img_width, img_height),
            dtype=torch.float32,
        )
        points_labels_tensor = torch.tensor(labels, dtype=torch.int32)
        
        predictor.handle_request(
            request=dict(
                type="add_prompt",
                session_id=session_id,
                frame_index=0,
                points=points_tensor,
                point_labels=points_labels_tensor,
                obj_id=obj_id,
            )
        )

    # 7. Propagate & generate final masks
    print("Propagating segmentation across video...")
    outputs_per_frame = propagate_in_video(predictor, session_id)
    formatted_outputs = prepare_masks_for_visualization(outputs_per_frame)

    # 8. Save output videos
    print(f"Saving videos to {OUTPUT_VIDEO_NAME} and {OUTPUT_MASK_VIDEO_NAME}...")
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    orig_h, orig_w = video_frames_for_vis[0].shape[:2]

    mask_video_writer = cv2.VideoWriter(OUTPUT_MASK_VIDEO_NAME, fourcc, fps, (orig_w, orig_h))
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_NAME, fourcc, fps, (orig_w, orig_h))

    # --- Extra Colors Setup ---
    extra_natural_colors_rgb = {
        "candlelight": (255, 147, 41),
        "incandescent": (255, 197, 143),
        "warmwhite": (255, 214, 170),
        "neutral": (255, 228, 206),
        "halogen": (255, 241, 224),
        "skyblue": (201, 226, 255),
    }

    extra_extreme_colors_rgb = {
        "cyberpunk": (128, 0, 255),
        "barbiepink": (255, 20, 147),
        "neongreen": (57, 255, 20),
        "electricblue": (20, 191, 255),
        "neonorange": (255, 69, 0),
        "neonred": (255, 36, 0),
    }

    # Randomly select colors for numbered outputs
    natural_labels = [2, 4, 6]
    extreme_labels = [8, 10]
    selected_natural = random.sample(list(extra_natural_colors_rgb.items()), k=3)
    selected_extreme = random.sample(list(extra_extreme_colors_rgb.items()), k=2)

    selected_colors = []
    for label, (name, color) in zip(natural_labels, selected_natural):
        selected_colors.append((f"{label}_MaskColor.mp4", color))
    for label, (name, color) in zip(extreme_labels, selected_extreme):
        selected_colors.append((f"{label}_MaskColor.mp4", color))
    
    extra_writers = []  # list of (writer, color_rgb, path)
    for filename, color in selected_colors:
        full_path = os.path.join(OUTPUT_DIR, filename)
        writer = cv2.VideoWriter(full_path, fourcc, fps, (orig_w, orig_h))
        extra_writers.append((writer, color, full_path))


    keys = sorted(formatted_outputs.keys())
    total_frames = len(keys)
    
    for i, frame_idx in enumerate(keys):
        if frame_idx % 10 == 0:
            print(f"Processing frame {frame_idx}/{total_frames}...")

        # -- Visualization Video --
        vis_img = video_frames_for_vis[frame_idx].copy()
        
        # Retrieve mask
        frame_masks = formatted_outputs.get(frame_idx, {})
        
        # Merge all masks
        mask = None
        for obj_id, obj_mask in frame_masks.items():
            if obj_mask is not None:
                 if mask is None:
                     mask = obj_mask > 0
                 else:
                     mask = np.logical_or(mask, obj_mask > 0)

        # Prepare Mask for Separate Output
        if mask is not None:
            mask_uint8 = (mask.astype(np.uint8) * 255)
            mask_bool = mask > 0
        else:
            mask_uint8 = np.zeros((orig_h, orig_w), dtype=np.uint8)
            mask_bool = np.zeros((orig_h, orig_w), dtype=bool)
        
        # Write Mask Video
        mask_bgr = cv2.cvtColor(mask_uint8, cv2.COLOR_GRAY2BGR)
        mask_video_writer.write(mask_bgr)

        # -- Write Extra Colored Videos --
        for writer, color_rgb, _ in extra_writers:
            if mask is not None:
                color_bgr_tuple = (color_rgb[2], color_rgb[1], color_rgb[0])
                color_frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
                color_frame[mask_bool] = color_bgr_tuple
                writer.write(color_frame)
            else:
                black_frame = np.zeros((orig_h, orig_w, 3), dtype=np.uint8)
                writer.write(black_frame)

        # -- Apply Overlay --
        if mask is not None:
             # Green Overlay [0, 255, 0]
             color_overlay = np.array([0, 255, 0], dtype=np.uint8)
             alpha = 0.5
             roi = vis_img[mask_bool]
             blended = (alpha * color_overlay + (1 - alpha) * roi).astype(np.uint8)
             vis_img[mask_bool] = blended

        # Draw Click Coordinates on Frame 0
        if frame_idx == 0:
             for (cx, cy) in click_coords_list:
                 # Red point
                 cv2.circle(vis_img, (cx, cy), 8, (255, 0, 0), -1)
                 # White border
                 cv2.circle(vis_img, (cx, cy), 8, (255, 255, 255), 1)

        # Write Vis Video
        vis_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
        video_writer.write(vis_bgr)

    # Cleanup
    if video_writer: video_writer.release()
    if mask_video_writer: mask_video_writer.release()
    for writer, _, _ in extra_writers: writer.release()
    
    predictor.handle_request(
        request=dict(
            type="close_session",
            session_id=session_id,
        )
    )

    predictor.shutdown()

    # --- Post-processing: Convert to H.264 ---
    print("Attempting to convert videos to H.264 using system ffmpeg...")
    videos_to_convert = [OUTPUT_VIDEO_NAME, OUTPUT_MASK_VIDEO_NAME]
    for _, _, path in extra_writers:
        videos_to_convert.append(path)
        
    for video_path in videos_to_convert:
        if os.path.exists(video_path):
            temp_path = video_path.replace(".mp4", "_temp.mp4")
            try:
                cmd = [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", video_path,
                    "-c:v", "libx264", 
                    "-pix_fmt", "yuv420p", 
                    "-an", 
                    temp_path
                ]
                subprocess.run(cmd, check=True)
                os.replace(temp_path, video_path)
                print(f"Successfully converted {video_path} to H.264")
            except Exception as e:
                print(f"Failed to convert {video_path}: {e}")
                if os.path.exists(temp_path):
                    os.remove(temp_path)

    print("Done!")

if __name__ == "__main__":
    main()
