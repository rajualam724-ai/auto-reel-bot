import os
import sys
import json
import subprocess
import numpy as np
import soundfile as sf
import whisper
from google import genai
from kokoro import KPipeline

os.makedirs("output", exist_ok=True)
client = genai.Client()

def generate_script(topic: str) -> dict:
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = f"""
    Write a punchy 30-second vertical reel script about: "{topic}".
    Return ONLY valid JSON with this structure:
    {{
      "title": "Short 4-word hook",
      "voiceover": "The exact spoken narration (about 65-75 words, conversational tone)."
    }}
    """
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    return json.loads(response.text)

def generate_voiceover(text: str, out_path="output/voice.wav"):
    pipeline = KPipeline(lang_code="a")  # 'a' = American English
    generator = pipeline(text, voice="af_heart", speed=1.05)
    audio_chunks = [audio for _, _, audio in generator]
    full_audio = np.concatenate(audio_chunks)
    sf.write(out_path, full_audio, 24000)
    return out_path

def generate_captions(audio_path: str, srt_path="output/captions.srt"):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path, word_timestamps=True)

    def fmt_time(seconds: float) -> str:
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

    with open(srt_path, "w", encoding="utf-8") as f:
        for idx, seg in enumerate(result["segments"], start=1):
            f.write(f"{idx}\n")
            f.write(f"{fmt_time(seg['start'])} --> {fmt_time(seg['end'])}\n")
            f.write(f"{seg['text'].strip()}\n\n")
    return srt_path

def render_video(audio_path: str, srt_path: str, out_path="output/final_reel.mp4"):
    bg_path = "assets/bg.mp4"
    sub_filter = (
        f"subtitles={srt_path}:force_style="
        "'Alignment=2,MarginV=180,FontSize=20,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2'"
    )

    if os.path.exists(bg_path):
        cmd = [
            "ffmpeg", "-y",
            "-stream_loop", "-1", "-i", bg_path,
            "-i", audio_path,
            "-vf", f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,{sub_filter}",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", out_path
        ]
    else:
        # Fallback: smooth vertical dark background if no bg.mp4 is uploaded
        cmd = [
            "ffmpeg", "-y",
            "-f", "lavfi", "-i", "color=c=0x111827:s=1080x1920:r=30",
            "-i", audio_path,
            "-vf", sub_filter,
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest", out_path
        ]

    subprocess.run(cmd, check=True)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    topic = " ".join(sys.argv[1:]).strip() or "How an elevator actually works"
    print(f"Topic: {topic}")
    data = generate_script(topic)
    print("Voiceover:", data["voiceover"])
    voice = generate_voiceover(data["voiceover"])
    srt = generate_captions(voice)
    render_video(voice, srt)
