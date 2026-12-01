"""
Simulador visual del autómata celular de incendios (modelo multifactor de Wang Zhengfei).

Ejemplos:
  python simulador.py                                   # validación: sin viento, 15 °C, RH 40 %
  python simulador.py --viento 6 --dir 60 --pendiente 15
  python simulador.py --vegetacion Pastizal --viento 5
  python simulador.py --cortafuegos --mosaico --viento 6 --minutos 400
  python simulador.py --viento 6 --gif ../resultados/sim.gif   # guarda animación

Muestra en vivo la grilla (estados S0..S4, relieve sombreado, obstáculos) y las
curvas de área quemada / en combustión en cada iteración.
"""
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

from modelo_incendio import (AutomataIncendio, ParametrosModelo, ParametrosAdaptacion,
                             VEGETACION_KS)
from visual import imagen_rgb, leyenda


def construir(args):
    p = ParametrosModelo(filas=args.tam, columnas=args.tam,
                         temperatura=args.temp, humedad=args.rh, viento=args.viento,
                         dir_viento=args.dir, dias_sin_lluvia=args.dias,
                         ks=VEGETACION_KS[args.vegetacion], pendiente_max=args.pendiente,
                         ignicion=(args.tam // 2, args.tam // 2), semilla=args.semilla)
    c = args.tam // 2
    a = ParametrosAdaptacion(
        cortafuegos=args.cortafuegos, mosaico_vegetacion=args.mosaico,
        posicion_cortafuegos=[("col", c + 12, 2, (c - 4, c + 2)),   # vía N-S con un paso
                              ("fila", c - 14, 2, None)])           # río E-O
    return AutomataIncendio(p, a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tam", type=int, default=160, help="celdas por lado (30 m c/u)")
    ap.add_argument("--minutos", type=float, default=300)
    ap.add_argument("--temp", type=float, default=15.0)
    ap.add_argument("--rh", type=float, default=40.0)
    ap.add_argument("--viento", type=float, default=0.0, help="m/s")
    ap.add_argument("--dir", type=float, default=60.0, help="grados desde el Norte, horario")
    ap.add_argument("--dias", type=int, default=10, help="días consecutivos sin lluvia")
    ap.add_argument("--vegetacion", default="Pino rojo / Huashan / Yunnan", choices=list(VEGETACION_KS))
    ap.add_argument("--pendiente", type=float, default=15.0, help="pendiente máxima (°)")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--cortafuegos", action="store_true", help="(adaptación) obstáculos no combustibles")
    ap.add_argument("--mosaico", action="store_true", help="(adaptación) mosaico de vegetación")
    ap.add_argument("--cada", type=int, default=2, help="iteraciones por cuadro")
    ap.add_argument("--gif", default=None, help="ruta para guardar la animación en GIF")
    args = ap.parse_args()

    m = construir(args)
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1.15, 1]})
    km = args.tam * 0.03
    im = ax.imshow(imagen_rgb(m), extent=[0, km, km, 0], interpolation="nearest")
    ax.set_xlabel("Este (km)"); ax.set_ylabel("Sur (km)")
    leyenda(ax, args.cortafuegos)
    if args.viento > 0:
        th = np.deg2rad(args.dir)
        ax.annotate("", xy=(km * 0.88 + 0.06 * km * np.sin(th), km * 0.12 - 0.06 * km * np.cos(th)),
                    xytext=(km * 0.88, km * 0.12),
                    arrowprops=dict(arrowstyle="->", color="white", lw=2))
        ax.text(km * 0.88, km * 0.2, f"{args.viento:g} m/s", color="white", ha="center", fontsize=8)
    titulo = ax.set_title("")
    l1, = ax2.plot([], [], color="black", label="Área quemada (ha)")
    l2, = ax2.plot([], [], color="red", label="Área en combustión (ha)")
    ax2.set_xlim(0, args.minutos); ax2.set_xlabel("Tiempo (min)"); ax2.set_ylabel("ha")
    ax2.legend(loc="upper left"); ax2.grid(alpha=0.3)
    info = (f"R0={m.R0:.2f} m/min · pm={m.pm:.1f} · T={args.temp}°C · RH={args.rh}% · "
            f"pend. máx={args.pendiente}°")
    fig.suptitle("Autómata celular de incendio forestal — modelo multifactor (Wang Zhengfei)\n" + info, fontsize=10)

    n_cuadros = int(args.minutos / args.cada)

    def actualizar(_):
        for _ in range(args.cada):
            if m.t < args.minutos:
                m.avanzar()
        im.set_data(imagen_rgb(m))
        h = np.array(m.historial)
        l1.set_data(h[:, 0], h[:, 1]); l2.set_data(h[:, 0], h[:, 2])
        ax2.set_ylim(0, max(1.0, h[:, 1].max() * 1.1))
        titulo.set_text(f"t = {m.t:.0f} min   quemada = {h[-1, 1]:.1f} ha   ardiendo = {h[-1, 2]:.1f} ha")
        return im, l1, l2, titulo

    anim = FuncAnimation(fig, actualizar, frames=n_cuadros, interval=30, blit=False, repeat=False)
    plt.tight_layout()
    if args.gif:
        anim.save(args.gif, writer=PillowWriter(fps=15))
        print("GIF guardado en", args.gif)
    else:
        plt.show()


if __name__ == "__main__":
    main()
