#https://www.youtube.com/watch?v=cgDO-JAhoHg

import whisper
import torch

import sys

print("Argumentos recibidos:", sys.argv)

print("Cuda Status:" + str(torch.cuda.is_available()))  # Deberia ser True
print("Cuda Device:" + torch.cuda.get_device_name(0))


# Cargar el modelo (puedes usar "small", "medium" o "large")
model = whisper.load_model("medium", device="cuda")

# Ruta al archivo de audio
full_path = sys.argv[1]
audio_path = full_path + "\\audio.m4a"  # <-- Cambia por la ruta de tu MP3

print("Fullpath:" + audio_path)

# Transcripcion
result = model.transcribe(audio_path, language="es", verbose=True)

# Guardar a un archivo de texto
with open(full_path + "\\transcripcion.txt", "w", encoding="utf-8") as f:
    f.write(result["text"])

print("Transcripcion guardada en transcripcion.txt")