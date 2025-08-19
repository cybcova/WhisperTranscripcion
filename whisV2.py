import whisper
from pyannote.audio import Pipeline
import ffmpeg
import tempfile
import os
import torch

# ===== CONFIGURACIÓN =====
AUDIO_FILE = "salida.wav"  # Cambia por tu archivo de audio
MODEL_SIZE = "medium"       # Whisper: small, medium o large

# Checar gpu
print(torch.cuda.is_available())  # Debe dar True
print(torch.cuda.get_device_name(0))

# Leer token de Hugging Face desde archivo externo
with open("token.txt", "r", encoding="utf-8") as f:
    HUGGINGFACE_TOKEN = f.read().strip()

# ===== 1. DIARIZACIÓN =====
print("🔍 Detectando hablantes...")
pipeline = Pipeline.from_pretrained(
    "pyannote/speaker-diarization",
    use_auth_token=HUGGINGFACE_TOKEN
)
diarization = pipeline(AUDIO_FILE)

# Calcular tiempo total por hablante
durations = {}
for turn, _, speaker in diarization.itertracks(yield_label=True):
    durations[speaker] = durations.get(speaker, 0) + (turn.end - turn.start)

# Identificar ponente (quien habló más tiempo)
ponente = max(durations, key=durations.get)
print(f"🎤 Ponente identificado: {ponente}")

# ===== 2. EXTRAER SOLO PONENTE =====
print("✂️ Extrayendo segmentos del ponente...")
temp_dir = tempfile.mkdtemp()
ponente_audio = os.path.join(temp_dir, "ponente.wav")

# Filtrar partes del ponente con FFmpeg
input_audio = ffmpeg.input(AUDIO_FILE)
filter_parts = []
for turn, _, speaker in diarization.itertracks(yield_label=True):
    if speaker == ponente:
        filter_parts.append(f"between(t,{turn.start},{turn.end})")

if not filter_parts:
    raise ValueError("No se detectaron segmentos del ponente.")

ffmpeg.filter_(input_audio, 'aselect', '+'.join(filter_parts)) \
      .output(ponente_audio) \
      .run(overwrite_output=True)

# ===== 3. TRANSCRIPCIÓN CON WHISPER =====
print("📝 Transcribiendo solo la voz del ponente...")
model = whisper.load_model(MODEL_SIZE, device="cuda")
result = model.transcribe(ponente_audio, language="es", verbose=True)

# ===== 4. GUARDAR A TXT =====
with open("transcripcion_ponente.txt", "w", encoding="utf-8") as f:
    f.write(result["text"])

print("✅ Transcripción guardada en 'transcripcion_ponente.txt'")









#1️⃣ Instalar Miniconda
#Descarga Miniconda desde aquí:
#https://docs.conda.io/en/latest/miniconda.html
#(elige Windows / 64-bit / Python 3.10)
#
#Instálalo marcando:
#
#✅ “Add Miniconda to PATH”
#
#✅ “Register Miniconda as my default Python”
#
#2️⃣ Crear el entorno
#En la terminal de Anaconda Prompt o PowerShell:
#
#powershell
#
#conda create -n audioenv python=3.10
#conda activate audioenv
#3️⃣ Instalar PyTorch con CUDA
#Si tienes GPU NVIDIA:
#
#powershell
#
#conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
#(Esto instala PyTorch con soporte CUDA 11.8, que es compatible con la mayoría de tarjetas modernas)
#
#4️⃣ Instalar Whisper + Pyannote
#powershell
#
#pip install -U openai-whisper pyannote.audio sentencepiece ffmpeg-python
#5️⃣ Probar GPU
#python
#
#import torch
#print(torch.cuda.is_available())  # Debe dar True
#print(torch.cuda.get_device_name(0))
#6️⃣ Ejecutar tu script
#Colocas tu MP3 y corres el script que te voy a dar con diarización y transcripción.
#
#Si quieres, yo ahora mismo te adapto el script de “solo voz del ponente” para que lo uses en este entorno audioenv, leyendo el token desde token.txt y con barra de progreso.
#Así lo único que harías sería activar el entorno y correr:
#
#powershell
#
#conda activate audioenv
#python ponente.py
#

#https://huggingface.co/docs/huggingface_hub/en/guides/cli#hf-auth-login

#
#Activar el Modo Desarrollador en Windows (recomendado)
#Presiona Win + I para abrir Configuración.
#
#Ve a Privacidad y seguridad → Para desarrolladores.
#
#Activa Modo de desarrollador.
#
#Reinicia la PC o al menos la terminal.

