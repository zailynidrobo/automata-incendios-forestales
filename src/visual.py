"""Utilidades de visualizacion de la grilla."""
import numpy as np
import matplotlib
from matplotlib.colors import LightSource

COLORES = np.array([
    [0.20, 0.55, 0.20],  # S0 sin quemar (verde)
    [1.00, 0.85, 0.10],  # S1 encendida (amarillo)
    [0.95, 0.15, 0.05],  # S2 ardiendo (rojo)
    [0.55, 0.25, 0.10],  # S3 extinguiendose (marron)
    [0.08, 0.08, 0.08],  # S4 quemada (negro)
    [0.25, 0.55, 0.90],  # no combustible (azul)
])


def imagen_rgb(modelo, recorte=None):
    """RGB de la grilla: color del estado modulado por el sombreado del relieve.
    En celdas S0 con mosaico se aclara/oscurece segun Ks."""
    e = modelo.estado
    rgb = COLORES[e].copy()
    s0 = e == 0
    if np.ptp(modelo.ks) > 0:
        tono = (modelo.ks - 0.8) / 1.2                     # 0..1
        mezcla = np.stack([0.08 + 0.42 * tono, 0.38 + 0.32 * tono, 0.12 + 0.18 * tono], -1)  # verde oscuro -> verde claro
        rgb[s0] = mezcla[s0]
    if np.ptp(modelo.elev) > 0:
        ls = LightSource(azdeg=315, altdeg=45)
        sombra = ls.hillshade(modelo.elev, vert_exag=1, dx=30, dy=30)
        rgb[s0] *= (0.65 + 0.45 * sombra[s0, None])
    rgb = np.clip(rgb, 0, 1)
    if recorte:
        (f0, f1), (c0, c1) = recorte
        rgb = rgb[f0:f1, c0:c1]
    return rgb


def recorte_auto(modelo, margen=15):
    e = modelo.estado
    f, c = np.nonzero((e >= 1) & (e <= 4))
    F, C = e.shape
    if len(f) == 0:
        return None
    lado = max(f.max() - f.min(), c.max() - c.min()) // 2 + margen
    fc, cc = (f.max() + f.min()) // 2, (c.max() + c.min()) // 2
    return ((max(fc - lado, 0), min(fc + lado, F)), (max(cc - lado, 0), min(cc + lado, C)))


def leyenda(ax, con_obstaculos=False):
    from matplotlib.patches import Patch
    nombres = ["S0 sin quemar", "S1 encendida", "S2 ardiendo", "S3 extinguiendose", "S4 quemada"]
    if con_obstaculos:
        nombres.append("No combustible")
    ax.legend(handles=[Patch(color=COLORES[i], label=n) for i, n in enumerate(nombres)],
              loc="upper left", fontsize=7, framealpha=0.85)
