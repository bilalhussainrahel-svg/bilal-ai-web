import os
from dotenv import load_dotenv
import gradio as gr
import requests

# Load environment variables
load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")

# ----- Text to Image -----
def text_to_image(prompt):
    if not HF_TOKEN:
        return None, "❌ Missing HF_TOKEN in environment variables."

    try:
        response = requests.post(
            "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2",
            headers={"Authorization": f"Bearer {HF_TOKEN}"},
            json={"inputs": prompt}
        )
        if response.status_code == 200:
            from PIL import Image
            from io import BytesIO
            return Image.open(BytesIO(response.content)), "✅ Image generated successfully."
        else:
            return None, f"❌ Error: {response.status_code} - {response.text}"
    except Exception as e:
        return None, f"❌ Exception: {str(e)}"

# ----- Text to Speech (basic) -----
def text_to_speech(text):
    if not ELEVENLABS_API_KEY:
        return None, "❌ Missing ELEVENLABS_API_KEY in environment variables."

    try:
        response = requests.post(
            "https://api.elevenlabs.io/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM",
            headers={
                "xi-api-key": ELEVENLABS_API_KEY,
                "Content-Type": "application/json"
            },
            json={"text": text, "voice_settings": {"stability": 0.75, "similarity_boost": 0.75}}
        )
        if response.status_code == 200:
            audio_path = "output.mp3"
            with open(audio_path, "wb") as f:
                f.write(response.content)
            return audio_path, "✅ Speech generated successfully."
        else:
            return None, f"❌ Error: {response.status_code} - {response.text}"
    except Exception as e:
        return None, f"❌ Exception: {str(e)}"

# ----- Lip Sync Placeholder -----
def text_to_talking_video(text, image):
    # In Render, heavy models like SadTalker may be too slow unless GPU enabled
    return None, "ℹ️ Lip-sync feature placeholder. Enable GPU to use SadTalker locally."

# ----- Gradio UI -----
with gr.Blocks(title="Bilal's AI Web") as demo:
    gr.Markdown("## 🖼 Text to Image & 🗣 Text to Speech")

    with gr.Tab("Text to Image"):
        prompt_in = gr.Textbox(label="Enter prompt")
        img_out = gr.Image(label="Generated Image")
        status_img = gr.Textbox(label="Status")
        btn_img = gr.Button("Generate Image")
        btn_img.click(fn=text_to_image, inputs=[prompt_in], outputs=[img_out, status_img])

    with gr.Tab("Text to Speech"):
        text_in = gr.Textbox(label="Enter text")
        audio_out = gr.Audio(label="Generated Audio")
        status_audio = gr.Textbox(label="Status")
        btn_audio = gr.Button("Generate Speech")
        btn_audio.click(fn=text_to_speech, inputs=[text_in], outputs=[audio_out, status_audio])

    with gr.Tab("Lip Sync"):
        text_in_vid = gr.Textbox(label="Enter text for talking video")
        img_in_vid = gr.Image(label="Upload face image")
        vid_out = gr.Video(label="Generated Video")
        status_vid = gr.Textbox(label="Status")
        btn_vid = gr.Button("Generate Talking Video")
        btn_vid.click(fn=text_to_talking_video, inputs=[text_in_vid, img_in_vid], outputs=[vid_out, status_vid])

if __name__ == "__main__":
    PORT = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=PORT)

