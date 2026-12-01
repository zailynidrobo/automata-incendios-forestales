"""Genera un GIF solo de la grilla (sin ejes) para presentaciones."""
import sys, numpy as np
from PIL import Image
from modelo_incendio import AutomataIncendio, ParametrosModelo
from visual import imagen_rgb
salida = sys.argv[1] if len(sys.argv) > 1 else "../resultados/grilla.gif"
p = ParametrosModelo(filas=140, columnas=140, ignicion=(80, 60), viento=6, dir_viento=60, semilla=1)
m = AutomataIncendio(p)
cuadros = []
for k in range(330):
    m.avanzar()
    if k % 4 == 0:
        rgb = (imagen_rgb(m) * 255).astype(np.uint8)
        cuadros.append(Image.fromarray(rgb).resize((560, 560), Image.NEAREST))
cuadros[0].save(salida, save_all=True, append_images=cuadros[1:], duration=70, loop=0)
print(salida, len(cuadros))
