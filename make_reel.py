import os
import sys
import json
import time
import asyncio
import urllib.parse
import subprocess
import requests
import edge_tts
import whisper
from google import genai
from PIL import Image, ImageDraw

os.makedirs("output/scenes", exist_ok=True)
client = genai.Client()

def generate_story(topic: str) -> dict:
    model_name = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    prompt = f"""
    Create a gripping 1-minute vertical reel story in HINDI (Devanagari script) about: "{topic}".
    Length: around 130-150 spoken Hindi words total across 6 scenes.
    Start with a very strong curiosity/horror/emotional hook in Scene 1.

    IMPORTANT: Maintain consistent 2D cartoon characters. For every scene, list EVERY character appearing in that scene in `characters_present`, and describe the FULL visual action including ALL of those characters clearly in `image_prompt` in English.

    Return ONLY valid JSON with this exact format:
    {{
      "title": "Short Hindi title",
      "characters": {{
        "CharacterName": "Consistent 2D flat-vector cartoon look: age, clothes, hair, colors"
      }},
      "scenes": [
        {{
          "narration": "Hindi spoken line for this scene (20-25 words)",
          "characters_present": ["CharacterName1", "CharacterName2"],
          "image_prompt": "2D flat-vector cartoon animation style, vertical 9:16, vibrant lighting, showing ALL listed characters together in the scene..."
        }}
      ]
    }}
    """
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config={"response_mime_type": "application/json"}
    )
    return json.loads(response.text)

async def make_hindi_tts(text: str, out_path: str, voice="hi-IN-MadhurNeural"):
    communicate = edge_tts.Communicate(text, voice, rate="+5%")
    await communicate.save(out_path)

def get_audio_duration(path: str) -> float:
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(res.stdout.strip())

def fetch_2d_image(prompt: str, out_path: str):
    style = "2D cartoon animation style, flat vector illustration, bold clean outlines, expressive characters, vibrant cinematic lighting, vertical 9:16, no text, no watermark"
    full_prompt = f"{prompt}, {style}"
    encoded = urllib.parse.quote(full_prompt)
    url = f"https://image.pollinations.ai/prompt/{encoded}?width=720&height=1280&nologo=true&seed={int(time.time()) % 10000}"

    for attempt in range(3):
        try:
            r = requests.get(url, timeout=45)
            if r.status_code == 200 and len(r.content) > 5000:
                with open(out_path, "wb") as f:
                    f.write(r.content)
                return
        except Exception as e:
            print(f"Image retry {attempt+1}: {e}")
        time.sleep(3)

    # Fallback dark gradient image if image API is busy
    img = Image.new("RGB", (720, 1280), (20, 24, 48))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 640, 720, 1280], fill=(38, 28, 60))
    img.save(out_path)

def animate_scene_clip(img_path: str, audio_path: str, out_path: str, idx: int):
    duration = get_audio_duration(audio_path)
    fps = 25
    total_frames = max(int(duration * fps), 25)

    # Alternate smooth 2D zoom-in / zoom-out per scene
    if idx % 2 == 0:
        zoom_expr = "min(zoom+0.0018,1.25)"
    else:
        zoom_expr = "if(lte(zoom,1.0),1.25,max(1.001,zoom-0.0018))"

    cmd = [
        "ffmpeg", "-y",
        "-loop", "1", "-i", img_path,
        "-i", audio_path,
        "-vf", (
            f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
            f"zoompan=z='{zoom_expr}':d={total_frames}:s=1080x1920:fps={fps},"
            f"format=yuv420p"
        ),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest", out_path
    ]
    subprocess.run(cmd, check=True)

def generate_captions(audio_path: str, srt_path="output/captions.srt"):
    model = whisper.load_model("base")
    result = model.transcribe(audio_path, language="hi", word_timestamps=True)

    def fmt_time(seconds: float) -> str:
        hrs = int(seconds // 3600)
        mins = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        ms = int((seconds - int(seconds)) * 1000)
        return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"

    words = []
    for seg in result["segments"]:
        for w in seg.get("words", []):
            words.append(w)

    chunk_size = 3
    with open(srt_path, "w", encoding="utf-8") as f:
        idx = 1
        for i in range(0, len(words), chunk_size):
            chunk = words[i:i + chunk_size]
            start = chunk[0]["start"]
            end = chunk[-1]["end"]
            text = " ".join(w["word"].strip() for w in chunk)
            f.write(f"{idx}\n{fmt_time(start)} --> {fmt_time(end)}\n{text}\n\n")
            idx += 1
    return srt_path

def main():
    topic = " ".join(sys.argv[1:]).strip() or "Ek raat ki rahasyamayi ghanta aur 2 dost"
    print(f"Generating Hindi story for: {topic}")
    data = generate_story(topic)
    print("Title:", data.get("title", ""))
    char_map = data.get("characters", {})

    scene_clips = []
    audio_files = []

    for idx, scene in enumerate(data["scenes"]):
        print(f"--- Scene {idx+1} ---")
        a_path = f"output/scenes/audio_{idx}.mp3"
        i_path = f"output/scenes/img_{idx}.jpg"
        v_path = f"output/scenes/clip_{idx}.mp4"

        asyncio.run(make_hindi_tts(scene["narration"], a_path))

        # Attach full consistent descriptions for EVERY character in this scene
        chars = scene.get("characters_present", [])
        char_details = "; ".join(f"{c} ({char_map.get(c, '2D cartoon character')})" for c in chars)
        full_img_prompt = f"{scene['image_prompt']}. Characters visible: {char_details}"

        fetch_2d_image(full_img_prompt, i_path)
        animate_scene_clip(i_path, a_path, v_path, idx)

        scene_clips.append(v_path)
        audio_files.append(a_path)

    # Concat all animated scene clips
    with open("output/list.txt", "w") as f:
        for c in scene_clips:
            f.write(f"file '{os.path.abspath(c)}'\n")

    merged_video = "output/merged.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", "output/list.txt",
        "-c", "copy", merged_video
    ], check=True)

    # Extract full audio for Whisper captions
    full_audio = "output/full_audio.wav"
    subprocess.run([
        "ffmpeg", "-y", "-i", merged_video, "-vn", "-acodec", "pcm_s16le", full_audio
    ], check=True)

    srt_path = generate_captions(full_audio)

    final_out = "output/final_reel.mp4"
    sub_filter = (
        f"subtitles={srt_path}:force_style="
        "'FontName=Noto Sans Devanagari,Alignment=2,MarginV=110,FontSize=14,Bold=1,"
        "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2'"
    )
    subprocess.run([
        "ffmpeg", "-y", "-i", merged_video,
        "-vf", sub_filter,
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "copy", final_out
    ], check=True)
    print(f"DONE! Saved {final_out}")

if __name__ == "__main__":
    main()
