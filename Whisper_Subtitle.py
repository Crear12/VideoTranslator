#!/usr/bin/env python3
"""
Japanese Video Subtitle Generator with Chinese Translation
Optimized for Apple Silicon using MLX and local models
Enhanced with video preview and interactive subtitle editing

Created by Crear on 2025-08-04, assisted by Claude AI (distracted by ChatGPT nonsense)
"""

import os
import json
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import mlx_whisper
import requests
import argparse
from datetime import timedelta
import queue
import tempfile

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    print("OpenCV not available. Video preview will be disabled.")
    print("Install with: pip install opencv-python")

try:
    import tkinter as tk
    from tkinter import ttk, messagebox, Text, Scrollbar
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False
    print("Tkinter not available. GUI editing will be disabled.")

class SubtitleEditor:
    """Interactive subtitle editor with video preview"""
    
    def __init__(self, video_path: str, subtitle_segments: List[Dict], on_save_callback=None):
        if not TKINTER_AVAILABLE:
            raise ImportError("Tkinter is required for subtitle editing")
        
        self.video_path = video_path
        self.subtitle_segments = subtitle_segments.copy()
        self.on_save_callback = on_save_callback
        self.current_segment_index = 0
        self.is_playing = False
        self.video_position = 0.0  # Current video position in seconds
        
        # Video capture
        if CV2_AVAILABLE:
            self.cap = cv2.VideoCapture(video_path)
            self.fps = self.cap.get(cv2.CAP_PROP_FPS)
            self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        else:
            self.cap = None
            self.fps = 25  # Default FPS
            self.duration = 0
        
        self.setup_gui()
        self.video_thread = None
        self.update_thread = None
        self.should_stop = False
        
    def setup_gui(self):
        """Setup the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Interactive Subtitle Editor")
        self.root.geometry("1200x800")
        
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Video control frame
        control_frame = ttk.Frame(main_frame)
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Play/Pause button
        self.play_button = ttk.Button(control_frame, text="Play", command=self.toggle_playback)
        self.play_button.pack(side=tk.LEFT, padx=(0, 10))
        
        # Position label
        self.position_label = ttk.Label(control_frame, text="00:00 / 00:00")
        self.position_label.pack(side=tk.LEFT, padx=(0, 10))
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Scale(control_frame, from_=0, to=100, orient=tk.HORIZONTAL, 
                                    variable=self.progress_var, command=self.on_seek)
        self.progress_bar.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        
        # Speed control
        ttk.Label(control_frame, text="Speed:").pack(side=tk.LEFT)
        self.speed_var = tk.DoubleVar(value=1.0)
        speed_scale = ttk.Scale(control_frame, from_=0.5, to=2.0, orient=tk.HORIZONTAL,
                              variable=self.speed_var, length=100)
        speed_scale.pack(side=tk.LEFT, padx=(5, 0))
        
        # Subtitle display frame
        subtitle_frame = ttk.LabelFrame(main_frame, text="Current Subtitle", padding=10)
        subtitle_frame.pack(fill=tk.X, pady=(0, 10))
        
        # Current subtitle display
        self.current_subtitle_var = tk.StringVar()
        current_subtitle_label = ttk.Label(subtitle_frame, textvariable=self.current_subtitle_var, 
                                         font=("Arial", 14), wraplength=800)
        current_subtitle_label.pack()
        
        # Subtitle list frame
        list_frame = ttk.LabelFrame(main_frame, text="Subtitle List", padding=10)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Create treeview for subtitle list
        columns = ("Index", "Start", "End", "Japanese", "Chinese")
        self.subtitle_tree = ttk.Treeview(list_frame, columns=columns, show='headings', height=15)
        
        # Configure columns
        self.subtitle_tree.heading("Index", text="Index")
        self.subtitle_tree.heading("Start", text="Start")
        self.subtitle_tree.heading("End", text="End")
        self.subtitle_tree.heading("Japanese", text="Japanese")
        self.subtitle_tree.heading("Chinese", text="Chinese")
        
        self.subtitle_tree.column("Index", width=50)
        self.subtitle_tree.column("Start", width=80)
        self.subtitle_tree.column("End", width=80)
        self.subtitle_tree.column("Japanese", width=300)
        self.subtitle_tree.column("Chinese", width=300)
        
        # Scrollbar for treeview
        scrollbar = ttk.Scrollbar(list_frame, orient=tk.VERTICAL, command=self.subtitle_tree.yview)
        self.subtitle_tree.configure(yscrollcommand=scrollbar.set)
        
        # Pack treeview and scrollbar
        self.subtitle_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        # Bind double-click to edit
        self.subtitle_tree.bind("<Double-1>", self.on_subtitle_double_click)
        self.subtitle_tree.bind("<Button-3>", self.on_subtitle_right_click)  # Right-click menu
        
        # Button frame
        button_frame = ttk.Frame(main_frame)
        button_frame.pack(fill=tk.X)
        
        ttk.Button(button_frame, text="Edit Selected", command=self.edit_selected_subtitle).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="Delete Selected", command=self.delete_selected_subtitle).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="Save Changes", command=self.save_changes).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Button(button_frame, text="Export SRT", command=self.export_srt).pack(side=tk.LEFT, padx=(0, 10))
        
        # Populate subtitle list
        self.populate_subtitle_list()
        
        # Start update thread
        self.start_update_thread()
        
        # Handle window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
    
    def populate_subtitle_list(self):
        """Populate the subtitle list"""
        # Clear existing items
        for item in self.subtitle_tree.get_children():
            self.subtitle_tree.delete(item)
        
        # Add subtitle segments
        for i, segment in enumerate(self.subtitle_segments):
            start_time = self.format_timestamp(segment['start'])
            end_time = self.format_timestamp(segment['end'])
            japanese_text = segment.get('original_text', segment.get('text', ''))[:50]
            chinese_text = segment.get('text', '')[:50]
            
            self.subtitle_tree.insert("", tk.END, values=(
                i + 1,
                start_time,
                end_time,
                japanese_text,
                chinese_text
            ))
    
    def format_timestamp(self, seconds: float) -> str:
        """Format timestamp for display"""
        minutes, secs = divmod(int(seconds), 60)
        return f"{minutes:02d}:{secs:02d}"
    
    def toggle_playback(self):
        """Toggle video playback"""
        if not CV2_AVAILABLE:
            messagebox.showwarning("Warning", "Video playback requires OpenCV")
            return
            
        if self.is_playing:
            self.pause_video()
        else:
            self.play_video()
    
    def play_video(self):
        """Start video playback"""
        if not self.is_playing:
            self.is_playing = True
            self.play_button.config(text="Pause")
            if self.video_thread is None or not self.video_thread.is_alive():
                self.video_thread = threading.Thread(target=self.video_playback_loop)
                self.video_thread.daemon = True
                self.video_thread.start()
    
    def pause_video(self):
        """Pause video playback"""
        self.is_playing = False
        self.play_button.config(text="Play")
    
    def video_playback_loop(self):
        """Video playback loop"""
        if not self.cap:
            return
            
        last_time = time.time()
        
        while self.is_playing and not self.should_stop:
            current_time = time.time()
            dt = (current_time - last_time) * self.speed_var.get()
            
            if dt >= 1.0 / self.fps:
                self.video_position += dt
                
                # Check if we've reached the end
                if self.video_position >= self.duration:
                    self.video_position = self.duration
                    self.pause_video()
                    break
                
                # Set video position
                frame_number = int(self.video_position * self.fps)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                
                last_time = current_time
            
            time.sleep(0.01)  # Small sleep to prevent high CPU usage
    
    def on_seek(self, value):
        """Handle seek bar changes"""
        if self.duration > 0:
            self.video_position = (float(value) / 100.0) * self.duration
            if self.cap:
                frame_number = int(self.video_position * self.fps)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    def start_update_thread(self):
        """Start the GUI update thread"""
        self.update_thread = threading.Thread(target=self.update_loop)
        self.update_thread.daemon = True
        self.update_thread.start()
    
    def update_loop(self):
        """Update GUI elements periodically"""
        while not self.should_stop:
            try:
                # Update progress bar
                if self.duration > 0:
                    progress = (self.video_position / self.duration) * 100
                    self.progress_var.set(progress)
                
                # Update position label
                current_time_str = self.format_timestamp(self.video_position)
                duration_str = self.format_timestamp(self.duration)
                self.position_label.config(text=f"{current_time_str} / {duration_str}")
                
                # Update current subtitle
                current_subtitle = self.get_current_subtitle()
                self.current_subtitle_var.set(current_subtitle)
                
                # Highlight current subtitle in list
                self.highlight_current_subtitle()
                
            except Exception as e:
                print(f"Update loop error: {e}")
            
            time.sleep(0.1)
    
    def get_current_subtitle(self) -> str:
        """Get the subtitle text for current video position"""
        for segment in self.subtitle_segments:
            if segment['start'] <= self.video_position <= segment['end']:
                japanese = segment.get('original_text', '')
                chinese = segment.get('text', '')
                if japanese and chinese:
                    return f"{japanese}\n{chinese}"
                elif chinese:
                    return chinese
                elif japanese:
                    return japanese
        return ""
    
    def highlight_current_subtitle(self):
        """Highlight the current subtitle in the list"""
        # Remove previous highlights
        for item in self.subtitle_tree.get_children():
            self.subtitle_tree.set(item, "Index", self.subtitle_tree.set(item, "Index"))
        
        # Find and highlight current subtitle
        for i, segment in enumerate(self.subtitle_segments):
            if segment['start'] <= self.video_position <= segment['end']:
                items = self.subtitle_tree.get_children()
                if i < len(items):
                    self.subtitle_tree.selection_set(items[i])
                    self.subtitle_tree.see(items[i])
                break
    
    def on_subtitle_double_click(self, event):
        """Handle double-click on subtitle"""
        self.edit_selected_subtitle()
    
    def on_subtitle_right_click(self, event):
        """Handle right-click on subtitle"""
        # Create context menu
        context_menu = tk.Menu(self.root, tearoff=0)
        context_menu.add_command(label="Edit", command=self.edit_selected_subtitle)
        context_menu.add_command(label="Delete", command=self.delete_selected_subtitle)
        context_menu.add_separator()
        context_menu.add_command(label="Jump to Time", command=self.jump_to_selected_subtitle)
        
        try:
            context_menu.tk_popup(event.x_root, event.y_root)
        finally:
            context_menu.grab_release()
    
    def edit_selected_subtitle(self):
        """Edit the selected subtitle"""
        selection = self.subtitle_tree.selection()
        if not selection:
            messagebox.showwarning("Warning", "Please select a subtitle to edit")
            return
        
        item = selection[0]
        index = int(self.subtitle_tree.set(item, "Index")) - 1
        
        if 0 <= index < len(self.subtitle_segments):
            self.open_edit_dialog(index)
    
    def delete_selected_subtitle(self):
        """Delete the selected subtitle"""
        selection = self.subtitle_tree.selection()
        if not selection:
            messagebox.showwarning("Warning", "Please select a subtitle to delete")
            return
        
        item = selection[0]
        index = int(self.subtitle_tree.set(item, "Index")) - 1
        
        if 0 <= index < len(self.subtitle_segments):
            result = messagebox.askyesno("Confirm Delete", 
                                       f"Are you sure you want to delete subtitle {index + 1}?")
            if result:
                del self.subtitle_segments[index]
                self.populate_subtitle_list()
    
    def jump_to_selected_subtitle(self):
        """Jump video to selected subtitle time"""
        selection = self.subtitle_tree.selection()
        if not selection:
            return
        
        item = selection[0]
        index = int(self.subtitle_tree.set(item, "Index")) - 1
        
        if 0 <= index < len(self.subtitle_segments):
            self.video_position = self.subtitle_segments[index]['start']
            if self.cap:
                frame_number = int(self.video_position * self.fps)
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    
    def open_edit_dialog(self, index: int):
        """Open edit dialog for subtitle"""
        segment = self.subtitle_segments[index]
        
        # Create edit window
        edit_window = tk.Toplevel(self.root)
        edit_window.title(f"Edit Subtitle {index + 1}")
        edit_window.geometry("600x400")
        edit_window.transient(self.root)
        edit_window.grab_set()
        
        # Time frame
        time_frame = ttk.LabelFrame(edit_window, text="Timing", padding=10)
        time_frame.pack(fill=tk.X, padx=10, pady=10)
        
        # Start time
        ttk.Label(time_frame, text="Start Time (seconds):").grid(row=0, column=0, sticky=tk.W)
        start_var = tk.DoubleVar(value=segment['start'])
        start_entry = ttk.Entry(time_frame, textvariable=start_var)
        start_entry.grid(row=0, column=1, padx=(10, 0), sticky=tk.EW)
        
        # End time
        ttk.Label(time_frame, text="End Time (seconds):").grid(row=1, column=0, sticky=tk.W, pady=(10, 0))
        end_var = tk.DoubleVar(value=segment['end'])
        end_entry = ttk.Entry(time_frame, textvariable=end_var)
        end_entry.grid(row=1, column=1, padx=(10, 0), sticky=tk.EW, pady=(10, 0))
        
        time_frame.columnconfigure(1, weight=1)
        
        # Text frame
        text_frame = ttk.LabelFrame(edit_window, text="Subtitle Text", padding=10)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        
        # Japanese text (if available)
        if 'original_text' in segment:
            ttk.Label(text_frame, text="Japanese:").pack(anchor=tk.W)
            japanese_text = Text(text_frame, height=3, wrap=tk.WORD)
            japanese_text.pack(fill=tk.X, pady=(0, 10))
            japanese_text.insert(tk.END, segment['original_text'])
        else:
            japanese_text = None
        
        # Chinese text
        ttk.Label(text_frame, text="Chinese:").pack(anchor=tk.W)
        chinese_text = Text(text_frame, height=4, wrap=tk.WORD)
        chinese_text.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        chinese_text.insert(tk.END, segment['text'])
        
        # Button frame
        button_frame = ttk.Frame(edit_window)
        button_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        def save_changes():
            try:
                # Update segment
                segment['start'] = start_var.get()
                segment['end'] = end_var.get()
                segment['text'] = chinese_text.get(1.0, tk.END).strip()
                
                if japanese_text:
                    segment['original_text'] = japanese_text.get(1.0, tk.END).strip()
                
                # Refresh the list
                self.populate_subtitle_list()
                edit_window.destroy()
                
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save changes: {e}")
        
        ttk.Button(button_frame, text="Save", command=save_changes).pack(side=tk.RIGHT, padx=(10, 0))
        ttk.Button(button_frame, text="Cancel", command=edit_window.destroy).pack(side=tk.RIGHT)
    
    def save_changes(self):
        """Save changes to callback"""
        if self.on_save_callback:
            self.on_save_callback(self.subtitle_segments)
        messagebox.showinfo("Success", "Changes saved successfully!")
    
    def export_srt(self):
        """Export current subtitles as SRT file"""
        from tkinter import filedialog
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".srt",
            filetypes=[("SRT files", "*.srt"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                self.write_srt_file(filename, self.subtitle_segments)
                messagebox.showinfo("Success", f"Exported to {filename}")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to export: {e}")
    
    def write_srt_file(self, filename: str, segments: List[Dict]):
        """Write segments to SRT file"""
        with open(filename, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, 1):
                start_time = self.format_srt_timestamp(segment['start'])
                end_time = self.format_srt_timestamp(segment['end'])
                text = segment['text'].strip()
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    def format_srt_timestamp(self, seconds: float) -> str:
        """Format timestamp for SRT format"""
        td = timedelta(seconds=seconds)
        hours, remainder = divmod(td.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = int((seconds % 1) * 1000)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d},{milliseconds:03d}"
    
    def on_close(self):
        """Handle window close"""
        self.should_stop = True
        self.pause_video()
        
        if self.cap:
            self.cap.release()
        
        self.root.destroy()
    
    def run(self):
        """Run the subtitle editor"""
        self.root.mainloop()

class JapaneseSubtitleGenerator:
    def __init__(self, ollama_model: str = "qwen2.5:14b"):
        """Initialize the subtitle generator with MLX Whisper and Ollama for translation"""
        print("Initializing Japanese Subtitle Generator...")
        
        # Initialize MLX Whisper for Japanese speech recognition
        print("Loading MLX Whisper model...")
        self.whisper_model = None
        
        # Initialize Ollama for translation
        self.ollama_model = ollama_model
        self.ollama_url = "http://localhost:11434/api/generate"
        print(f"Using Ollama model: {ollama_model}")
        self.check_ollama_connection()
    
    def check_ollama_connection(self):
        """Check if Ollama is running and the model is available"""
        try:
            # Check if Ollama is running
            response = requests.get("http://localhost:11434/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                
                if self.ollama_model in model_names:
                    print(f"✓ Ollama is running and {self.ollama_model} is available")
                else:
                    print(f"⚠ Warning: {self.ollama_model} not found in Ollama")
                    print(f"Available models: {', '.join(model_names)}")
                    if model_names:
                        self.ollama_model = model_names[0]
                        print(f"Using {self.ollama_model} instead")
            else:
                print("⚠ Warning: Ollama is not responding properly")
                
        except requests.exceptions.RequestException as e:
            print("❌ Error: Ollama is not running or not accessible")
            print("Please start Ollama with: ollama serve")
            print(f"And make sure you have a model installed: ollama pull {self.ollama_model}")
            raise Exception("Ollama connection failed")
    
    def translate_with_ollama(self, text: str) -> str:
        """Translate Japanese text to Chinese using Ollama"""
        try:
            # Optimize prompts based on model type
            if "alpaca" in self.ollama_model.lower():
                # Alpaca models prefer instruction-following format
                prompt = f"""### Instruction:
Translate the following Japanese text to Simplified Chinese. Only provide the translation, no explanations.

### Input:
{text}

### Response:"""
            elif "llama" in self.ollama_model.lower():
                # Standard LLaMA models prefer direct prompts
                prompt = f"Translate this Japanese text to Simplified Chinese:\n\nJapanese: {text}\nChinese:"
            elif "r1" in self.ollama_model.lower() or "reasoning" in self.ollama_model.lower():
                # Reasoning models prefer simple prompts
                prompt = f"Translate this Japanese text to Simplified Chinese: {text}"
            else:
                # Default prompt for other models
                prompt = f"""请将以下日语文本翻译成简体中文。只需要提供翻译结果，不需要其他解释。

日语原文：{text}

简体中文翻译："""

            # Adjust parameters based on model size and type
            if "32b" in self.ollama_model.lower():
                temperature = 0.1
                top_p = 0.8
                timeout = 120
                num_predict = 500
                num_ctx = 4096
            elif "8b" in self.ollama_model.lower() or "7b" in self.ollama_model.lower():
                temperature = 0.2
                top_p = 0.9
                timeout = 45
                num_predict = 300
                num_ctx = 2048
            else:
                # Default settings
                temperature = 0.3
                top_p = 0.9
                timeout = 60
                num_predict = 400
                num_ctx = 3072

            payload = {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "top_p": top_p,
                    "num_predict": num_predict,
                    "num_ctx": num_ctx,
                    "repeat_penalty": 1.1,  # Helps prevent repetition
                    "stop": ["### Input:", "### Instruction:", "\n\n"]  # Stop tokens for cleaner output
                }
            }
            
            print(f"Translating with {self.ollama_model} (timeout: {timeout}s)...")
            response = requests.post(self.ollama_url, json=payload, timeout=timeout)
            
            if response.status_code == 200:
                result = response.json()
                translation = result.get('response', '').strip()
                
                # Clean up the response based on model type
                if "alpaca" in self.ollama_model.lower():
                    # Alpaca might include instruction formatting in response
                    if '###' in translation:
                        # Extract only the actual translation
                        lines = translation.split('\n')
                        for line in lines:
                            line = line.strip()
                            if line and not line.startswith('###') and not line.startswith('Instruction') and not line.startswith('Input'):
                                translation = line
                                break
                
                # General cleanup
                if '翻译：' in translation:
                    translation = translation.split('翻译：')[-1].strip()
                elif '中文：' in translation:
                    translation = translation.split('中文：')[-1].strip()
                elif 'Chinese:' in translation:
                    translation = translation.split('Chinese:')[-1].strip()
                
                # Remove any reasoning process text for R1 models
                if "r1" in self.ollama_model.lower():
                    lines = translation.split('\n')
                    for line in lines:
                        line = line.strip()
                        if line and len(line) > 0 and not line.startswith('[') and not line.startswith('思考'):
                            translation = line
                            break
                
                return translation if translation else text
            else:
                print(f"Ollama API error: {response.status_code} - {response.text}")
                return text
                
        except requests.exceptions.Timeout:
            print(f"Translation timed out for text: {text[:50]}...")
            print("Retrying with longer timeout...")
            return self.translate_with_ollama_retry(text)
        except Exception as e:
            print(f"Translation error with Ollama: {e}")
            return text
    
    def translate_with_ollama_retry(self, text: str, max_retries: int = 2) -> str:
        """Retry translation with adjusted settings for the specific model"""
        for attempt in range(max_retries):
            try:
                # Simplified prompt for retry
                if "alpaca" in self.ollama_model.lower():
                    prompt = f"Translate to Chinese: {text}"
                else:
                    prompt = f"Japanese: {text}\nChinese:"
                
                payload = {
                    "model": self.ollama_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.1,  # Lower temperature for retry
                        "top_p": 0.8,
                        "num_predict": 200,  # Shorter output for retry
                        "num_ctx": 1024,     # Smaller context for faster processing
                        "repeat_penalty": 1.2
                    }
                }
                
                # Longer timeout for retry, but not excessive for 8B models
                timeout = 90 if "8b" in self.ollama_model.lower() else 120
                print(f"Retry {attempt + 1}/{max_retries} with {timeout}s timeout...")
                
                response = requests.post(self.ollama_url, json=payload, timeout=timeout)
                
                if response.status_code == 200:
                    result = response.json()
                    translation = result.get('response', '').strip()
                    
                    if translation and translation != text:
                        return translation
                        
            except requests.exceptions.Timeout:
                print(f"Retry {attempt + 1} also timed out...")
                continue
            except Exception as e:
                print(f"Retry {attempt + 1} failed: {e}")
                continue
        
        print("All retries failed, using original text")
        return text
    
    def extract_audio(self, video_path: str, audio_path: str) -> bool:
        """Extract audio from video file using ffmpeg"""
        try:
            print(f"Extracting audio from {video_path}...")
            cmd = [
                'ffmpeg', '-i', video_path,
                '-vn', '-acodec', 'pcm_s16le',
                '-ar', '16000', '-ac', '1',
                '-y', audio_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode != 0:
                print(f"FFmpeg error: {result.stderr}")
                return False
            
            print("Audio extraction completed")
            return True
            
        except Exception as e:
            print(f"Error extracting audio: {e}")
            return False
    
    def transcribe_with_timestamps(self, audio_path: str) -> Dict:
        """Transcribe audio with word-level timestamps using MLX Whisper"""
        try:
            print("Starting transcription with MLX Whisper...")
            
            # Use MLX Whisper for transcription
            result = mlx_whisper.transcribe(
                audio_path,
                language="ja",  # Japanese
                word_timestamps=True,
                path_or_hf_repo="mlx-community/whisper-large-v3-mlx"
            )
            
            print("Transcription completed")
            return result
            
        except Exception as e:
            print(f"Error during transcription: {e}")
            # Fallback to regular whisper if MLX fails
            try:
                import whisper
                model = whisper.load_model("large-v3")
                result = model.transcribe(audio_path, language="ja", word_timestamps=True)
                return result
            except:
                return None
    
    def translate_text(self, text: str) -> str:
        """Translate Japanese text to Chinese using Ollama"""
        return self.translate_with_ollama(text)
    
    def format_timestamp(self, seconds: float) -> str:
        """Format timestamp for SRT format"""
        td = timedelta(seconds=seconds)
        hours, remainder = divmod(td.total_seconds(), 3600)
        minutes, seconds = divmod(remainder, 60)
        milliseconds = int((seconds % 1) * 1000)
        return f"{int(hours):02d}:{int(minutes):02d}:{int(seconds):02d},{milliseconds:03d}"
    
    def create_segment_srt(self, segments: List[Dict], output_path: str, is_chinese: bool = False):
        """Create segment-level SRT subtitle file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, 1):
                start_time = self.format_timestamp(segment['start'])
                end_time = self.format_timestamp(segment['end'])
                text = segment['text'].strip()
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{text}\n\n")
    
    def create_word_srt(self, segments: List[Dict], output_path: str, is_chinese: bool = False):
        """Create word-level SRT subtitle file"""
        with open(output_path, 'w', encoding='utf-8') as f:
            word_index = 1
            
            for segment in segments:
                if 'words' in segment:
                    for word in segment['words']:
                        start_time = self.format_timestamp(word['start'])
                        end_time = self.format_timestamp(word['end'])
                        text = word['word'].strip()
                        
                        f.write(f"{word_index}\n")
                        f.write(f"{start_time} --> {end_time}\n")
                        f.write(f"{text}\n\n")
                        word_index += 1
    
    def create_bilingual_srt(self, segments: List[Dict], translated_segments: List[Dict], output_path: str):
        """Create bilingual SRT with Japanese and Chinese"""
        with open(output_path, 'w', encoding='utf-8') as f:
            for i, (seg, trans_seg) in enumerate(zip(segments, translated_segments), 1):
                start_time = self.format_timestamp(seg['start'])
                end_time = self.format_timestamp(seg['end'])
                japanese_text = seg['text'].strip()
                chinese_text = trans_seg['text'].strip()
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{japanese_text}\n{chinese_text}\n\n")
    
    def detect_input_type(self, file_path: str) -> str:
        """Detect the type of input file"""
        file_path = Path(file_path)
        suffix = file_path.suffix.lower()
        
        # Video file extensions
        video_extensions = {'.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v'}
        # Audio file extensions
        audio_extensions = {'.wav', '.mp3', '.aac', '.flac', '.ogg', '.m4a', '.wma'}
        # Subtitle file extensions
        subtitle_extensions = {'.srt', '.vtt', '.ass', '.ssa'}
        
        if suffix in video_extensions:
            return 'video'
        elif suffix in audio_extensions:
            return 'audio'
        elif suffix in subtitle_extensions:
            return 'subtitle'
        else:
            return 'unknown'
    
    def parse_srt_file(self, srt_path: str) -> List[Dict]:
        """Parse SRT file and extract segments"""
        segments = []
        
        try:
            with open(srt_path, 'r', encoding='utf-8') as f:
                content = f.read().strip()
            
            # Split by double newlines to separate subtitle blocks
            blocks = content.split('\n\n')
            
            for block in blocks:
                lines = block.strip().split('\n')
                if len(lines) >= 3:
                    # Parse timestamp line (format: 00:00:00,000 --> 00:00:05,000)
                    timestamp_line = lines[1]
                    if ' --> ' in timestamp_line:
                        start_str, end_str = timestamp_line.split(' --> ')
                        
                        # Convert timestamp to seconds
                        start_seconds = self.timestamp_to_seconds(start_str)
                        end_seconds = self.timestamp_to_seconds(end_str)
                        
                        # Join all text lines (in case subtitle spans multiple lines)
                        text = '\n'.join(lines[2:])
                        
                        segments.append({
                            'start': start_seconds,
                            'end': end_seconds,
                            'text': text
                        })
            
            print(f"Parsed {len(segments)} segments from SRT file")
            return segments
            
        except Exception as e:
            print(f"Error parsing SRT file: {e}")
            return []
    
    def timestamp_to_seconds(self, timestamp_str: str) -> float:
        """Convert SRT timestamp to seconds"""
        try:
            # Format: 00:00:00,000
            time_part, ms_part = timestamp_str.split(',')
            hours, minutes, seconds = map(int, time_part.split(':'))
            milliseconds = int(ms_part)
            
            total_seconds = hours * 3600 + minutes * 60 + seconds + milliseconds / 1000
            return total_seconds
        except:
            return 0.0
    
    def launch_video_preview(self, video_path: str, subtitle_segments: List[Dict], output_dir: Path, base_name: str):
        """Launch video preview with interactive subtitle editing"""
        if not CV2_AVAILABLE or not TKINTER_AVAILABLE:
            print("Video preview requires OpenCV and Tkinter")
            print("Install with: pip install opencv-python")
            return
        
        print("Launching video preview with interactive subtitle editing...")
        print("You can:")
        print("- Play/pause the video")
        print("- Edit subtitle text by double-clicking")
        print("- Delete subtitles with right-click menu")
        print("- Jump to specific subtitle times")
        print("- Export edited subtitles")
        
        def on_save_callback(edited_segments):
            """Callback when subtitles are saved in the editor"""
            # Update the subtitle segments
            subtitle_segments.clear()
            subtitle_segments.extend(edited_segments)
            
            # Save updated files
            self.save_updated_subtitles(edited_segments, output_dir, base_name)
        
        # Launch the subtitle editor
        editor = SubtitleEditor(video_path, subtitle_segments, on_save_callback)
        editor.run()
    
    def save_updated_subtitles(self, segments: List[Dict], output_dir: Path, base_name: str):
        """Save updated subtitle segments to files"""
        try:
            # Save Chinese subtitles
            chinese_path = output_dir / f"{base_name}_chinese_edited.srt"
            self.create_segment_srt(segments, chinese_path, is_chinese=True)
            print(f"Updated Chinese subtitles saved: {chinese_path}")
            
            # Save bilingual subtitles if original text is available
            if segments and 'original_text' in segments[0]:
                bilingual_path = output_dir / f"{base_name}_bilingual_edited.srt"
                with open(bilingual_path, 'w', encoding='utf-8') as f:
                    for i, segment in enumerate(segments, 1):
                        start_time = self.format_timestamp(segment['start'])
                        end_time = self.format_timestamp(segment['end'])
                        japanese_text = segment.get('original_text', '')
                        chinese_text = segment['text'].strip()
                        
                        f.write(f"{i}\n")
                        f.write(f"{start_time} --> {end_time}\n")
                        f.write(f"{japanese_text}\n{chinese_text}\n\n")
                print(f"Updated bilingual subtitles saved: {bilingual_path}")
            
            # Save JSON with updated data
            json_path = output_dir / f"{base_name}_edited_subtitles.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'segments': segments,
                    'edit_timestamp': time.time(),
                    'model_used': self.ollama_model
                }, f, ensure_ascii=False, indent=2)
            print(f"Updated subtitle data saved: {json_path}")
            
        except Exception as e:
            print(f"Error saving updated subtitles: {e}")
    
    def process_file(self, file_path: str, output_dir: str = None, enable_preview: bool = False):
        """Main processing function that handles different input types"""
        file_path = Path(file_path)
        if not file_path.exists():
            print(f"Error: File {file_path} not found")
            return
        
        # Detect input type
        input_type = self.detect_input_type(str(file_path))
        print(f"Detected input type: {input_type}")
        
        # Set output directory
        if output_dir is None:
            output_dir = file_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
        
        base_name = file_path.stem
        
        if input_type == 'video':
            self.process_video_file(file_path, output_dir, base_name, enable_preview)
        elif input_type == 'audio':
            self.process_audio_file(file_path, output_dir, base_name, enable_preview)
        elif input_type == 'subtitle':
            self.process_subtitle_file(file_path, output_dir, base_name, enable_preview)
        else:
            print(f"Unsupported file type: {file_path.suffix}")
            print("Supported formats:")
            print("- Video: .mp4, .avi, .mkv, .mov, .wmv, .flv, .webm, .m4v")
            print("- Audio: .wav, .mp3, .aac, .flac, .ogg, .m4a, .wma")
            print("- Subtitle: .srt, .vtt, .ass, .ssa")
    
    def process_video_file(self, video_path: Path, output_dir: Path, base_name: str, enable_preview: bool = False):
        """Process video file: extract audio → transcribe → translate"""
        print("Processing video file...")
        audio_path = output_dir / f"{base_name}_temp_audio.wav"
        
        try:
            # Step 1: Extract audio
            print("Step 1: Extracting audio...")
            if not self.extract_audio(str(video_path), str(audio_path)):
                return
            
            # Step 2: Transcribe with timestamps
            print("Step 2: Transcribing audio...")
            transcription = self.transcribe_with_timestamps(str(audio_path))
            if not transcription:
                print("Transcription failed")
                return
            
            segments = transcription.get('segments', [])
            print(f"Found {len(segments)} segments")
            
            # Step 3: Translate and create files
            subtitle_segments = self.translate_and_create_files(segments, output_dir, base_name, transcription)
            
            # Step 4: Launch video preview if enabled
            if enable_preview and subtitle_segments:
                self.launch_video_preview(str(video_path), subtitle_segments, output_dir, base_name)
            
        except Exception as e:
            print(f"Error during video processing: {e}")
        
        finally:
            # Clean up temporary audio file
            if audio_path.exists():
                audio_path.unlink()
                print("Cleaned up temporary audio file")
    
    def process_audio_file(self, audio_path: Path, output_dir: Path, base_name: str, enable_preview: bool = False):
        """Process audio file: transcribe → translate"""
        print("Processing audio file...")
        
        try:
            # Step 1: Transcribe with timestamps
            print("Step 1: Transcribing audio...")
            transcription = self.transcribe_with_timestamps(str(audio_path))
            if not transcription:
                print("Transcription failed")
                return
            
            segments = transcription.get('segments', [])
            print(f"Found {len(segments)} segments")
            
            # Step 2: Translate and create files
            subtitle_segments = self.translate_and_create_files(segments, output_dir, base_name, transcription)
            
            # Note: Audio files can't use video preview, but we could show audio waveform
            if enable_preview:
                print("Note: Video preview is not available for audio files")
                print("Consider using the exported SRT files with a video player")
            
        except Exception as e:
            print(f"Error during audio processing: {e}")
    
    def process_subtitle_file(self, subtitle_path: Path, output_dir: Path, base_name: str, enable_preview: bool = False):
        """Process subtitle file: translate only"""
        print("Processing subtitle file...")
        
        try:
            # Step 1: Parse existing subtitles
            print("Step 1: Parsing existing subtitles...")
            segments = self.parse_srt_file(str(subtitle_path))
            if not segments:
                print("Failed to parse subtitle file")
                return
            
            # Step 2: Translate segments
            print(f"Step 2: Translating {len(segments)} segments to Chinese using {self.ollama_model}...")
            if "8b" in self.ollama_model.lower():
                print("Using optimized settings for 8B model - faster processing expected")
            elif "alpaca" in self.ollama_model.lower():
                print("Using Alpaca instruction format for better translation quality")
            else:
                print("Note: Large models (32B+) may take 1-2 minutes per segment")
            
            translated_segments = []
            failed_translations = 0
            
            for i, segment in enumerate(segments, 1):
                segment_text = segment['text'][:50] + "..." if len(segment['text']) > 50 else segment['text']
                print(f"[{i}/{len(segments)}] 日语原文: {segment_text}")
                
                translated_text = self.translate_text(segment['text'])
                
                if translated_text == segment['text']:
                    failed_translations += 1
                    print(f"  ⚠ Translation may have failed for segment {i}")
                else:
                    trans_preview = translated_text[:50] + "..." if len(translated_text) > 50 else translated_text
                    print(f"  ✓ 中文翻译: {trans_preview}")
                
                # Create translated segment with original text preserved
                translated_segment = segment.copy()
                translated_segment['original_text'] = segment['text']  # Store original Japanese
                translated_segment['text'] = translated_text  # Replace with Chinese translation
                translated_segments.append(translated_segment)
            
            if failed_translations > 0:
                print(f"\n⚠ Warning: {failed_translations}/{len(segments)} translations may have failed")
            
            # Step 3: Create translated subtitle files
            print("\nStep 3: Creating translated subtitle files...")
            
            # Chinese subtitles
            chinese_path = output_dir / f"{base_name}_chinese.srt"
            self.create_segment_srt(translated_segments, chinese_path, is_chinese=True)
            print(f"Created: {chinese_path}")
            
            # Bilingual subtitles
            bilingual_path = output_dir / f"{base_name}_bilingual.srt"
            self.create_bilingual_srt(segments, translated_segments, bilingual_path)
            print(f"Created: {bilingual_path}")
            
            # Save translation data as JSON
            json_path = output_dir / f"{base_name}_translation.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'original_segments': segments,
                    'translated_segments': translated_segments,
                    'translation_stats': {
                        'total_segments': len(segments),
                        'failed_translations': failed_translations,
                        'model_used': self.ollama_model
                    }
                }, f, ensure_ascii=False, indent=2)
            print(f"Created: {json_path}")
            
            print("\nSubtitle translation completed successfully!")
            print(f"Output files saved in: {output_dir}")
            if failed_translations > 0:
                print("Note: Check the bilingual file to verify translation quality")
            
            # Step 4: Launch preview if enabled and we can find a corresponding video
            if enable_preview:
                video_path = self.find_corresponding_video(subtitle_path)
                if video_path:
                    print(f"Found corresponding video: {video_path}")
                    self.launch_video_preview(str(video_path), translated_segments, output_dir, base_name)
                else:
                    print("No corresponding video file found for preview")
                    print("Place a video file with the same name as the subtitle file to enable preview")
            
        except Exception as e:
            print(f"Error during subtitle processing: {e}")
    
    def find_corresponding_video(self, subtitle_path: Path) -> Optional[str]:
        """Find a video file that corresponds to the subtitle file"""
        video_extensions = ['.mp4', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.webm', '.m4v']
        base_name = subtitle_path.stem
        
        # Look in the same directory
        for ext in video_extensions:
            video_path = subtitle_path.parent / f"{base_name}{ext}"
            if video_path.exists():
                return str(video_path)
        
        return None
    
    def translate_and_create_files(self, segments: List[Dict], output_dir: Path, base_name: str, transcription: Dict = None) -> List[Dict]:
        """Translate segments and create all output files"""
        # Step 1: Translate segments using Ollama
        print(f"Translating {len(segments)} segments to Chinese using {self.ollama_model}...")
        if "8b" in self.ollama_model.lower():
            print("Using optimized settings for 8B model - faster processing expected")
        elif "alpaca" in self.ollama_model.lower():
            print("Using Alpaca instruction format for better translation quality")
        else:
            print("Note: Large models (32B+) may take 1-2 minutes per segment")
        
        translated_segments = []
        failed_translations = 0
        
        for i, segment in enumerate(segments, 1):
            segment_text = segment['text'][:50] + "..." if len(segment['text']) > 50 else segment['text']
            print(f"[{i}/{len(segments)}] 日语原文: {segment_text}")
            
            translated_text = self.translate_text(segment['text'])
            
            if translated_text == segment['text']:
                failed_translations += 1
                print(f"  ⚠ Translation may have failed for segment {i}")
            else:
                trans_preview = translated_text[:50] + "..." if len(translated_text) > 50 else translated_text
                print(f"  ✓ 中文翻译: {trans_preview}")
            
            # Create translated segment with original text preserved
            translated_segment = segment.copy()
            translated_segment['original_text'] = segment['text']  # Store original Japanese
            translated_segment['text'] = translated_text  # Replace with Chinese translation
            translated_segments.append(translated_segment)
        
        if failed_translations > 0:
            print(f"\n⚠ Warning: {failed_translations}/{len(segments)} translations may have failed")
            print("This can happen with very large models or network issues")
        
        # Step 2: Create subtitle files
        print("\nCreating subtitle files...")
        
        # Japanese segment-level subtitles
        japanese_segment_path = output_dir / f"{base_name}_japanese_segments.srt"
        japanese_segments = []
        for segment in segments:
            jp_seg = segment.copy()
            japanese_segments.append(jp_seg)
        self.create_segment_srt(japanese_segments, japanese_segment_path)
        print(f"Created: {japanese_segment_path}")
        
        # Chinese segment-level subtitles
        chinese_segment_path = output_dir / f"{base_name}_chinese_segments.srt"
        self.create_segment_srt(translated_segments, chinese_segment_path, is_chinese=True)
        print(f"Created: {chinese_segment_path}")
        
        # Japanese word-level subtitles (only if transcription data available)
        if transcription and any('words' in seg for seg in segments):
            japanese_word_path = output_dir / f"{base_name}_japanese_words.srt"
            self.create_word_srt(segments, japanese_word_path)
            print(f"Created: {japanese_word_path}")
        
        # Bilingual subtitles
        bilingual_path = output_dir / f"{base_name}_bilingual.srt"
        self.create_bilingual_srt(japanese_segments, translated_segments, bilingual_path)
        print(f"Created: {bilingual_path}")
        
        # Save raw data as JSON
        json_path = output_dir / f"{base_name}_transcription.json"
        json_data = {
            'segments': japanese_segments,
            'translated_segments': translated_segments,
            'translation_stats': {
                'total_segments': len(segments),
                'failed_translations': failed_translations,
                'model_used': self.ollama_model
            }
        }
        if transcription:
            json_data['original_transcription'] = transcription
            
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, ensure_ascii=False, indent=2)
        print(f"Created: {json_path}")
        
        print("\nProcessing completed successfully!")
        print(f"Output files saved in: {output_dir}")
        if failed_translations > 0:
            print(f"Note: Check the bilingual file to verify translation quality")
        
        return translated_segments

def main():
    parser = argparse.ArgumentParser(description="Generate Japanese subtitles with Chinese translation using Ollama")
    parser.add_argument("input_path", nargs='?', default="/Users/Crear/nobackup/test_japanese_segments.srt",
                       help="Path to input file (video, audio, or subtitle file)")
    parser.add_argument("-o", "--output", help="Output directory (default: same as input file)")
    parser.add_argument("-m", "--model", default="mannix/llamax3-8b-alpaca:latest", 
                       help="Ollama model to use for translation (default: mannix/llamax3-8b-alpaca:latest)")
    parser.add_argument("-p", "--preview", action="store_true",
                       help="Enable video preview with interactive subtitle editing (requires OpenCV and Tkinter)")
    
    args = parser.parse_args()
    
    # Check if required tools are available
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("Error: ffmpeg is required but not found. Please install ffmpeg.")
        return
    
    # Check preview requirements
    if args.preview:
        if not CV2_AVAILABLE:
            print("Warning: OpenCV not available. Install with: pip install opencv-python")
            args.preview = False
        if not TKINTER_AVAILABLE:
            print("Warning: Tkinter not available. GUI editing will be disabled.")
            args.preview = False
    
    # Initialize and run the generator
    generator = JapaneseSubtitleGenerator(ollama_model=args.model)
    generator.process_file(args.input_path, args.output, enable_preview=args.preview)

if __name__ == "__main__":
    main()