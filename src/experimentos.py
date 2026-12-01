"""
Experimentos: reproducen las pruebas del artículo (modelo base) y comparan con la
versión adaptada del grupo. Genera figuras PNG y tablas CSV/JSON en ../resultados.

  python experimentos.py            # todos (≈ 5-8 min)
  python experimentos.py --rapido   # menos repeticiones
"""
import argparse, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from modelo_incendio import (AutomataIncendio, ParametrosModelo, ParametrosAdaptacion,
                             VEGETACION_KS)
from visual import imagen_rgb, recorte_auto, leyenda

OUT = os.path.join(os.path.dirname(__file__), "..", "resultados")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

# Condiciones comunes de las pruebas de sensibilidad del artículo (sección 4)
BASE_SENS = dict(filas=800, columnas=800, ignicion=(400, 400), dir_viento=60,
                 temperatura=15, humedad=40, dias_sin_lluvia=10, ks=1.0, pendiente_max=15)


def correr(n_rep, minutos, adapt=None, guardar_modelo=False, **kw):
    res, modelos = [], []
    for s in range(n_rep):
        p = ParametrosModelo(**{**BASE_SENS, **kw, "semilla": s})
        m = AutomataIncendio(p, adapt)
        res.append(m.correr(minutos))
        if guardar_modelo and s == 0:
            modelos.append(m)
    final = np.array([r["quemada_ha"][-1] for r in res])
    return res, final, (modelos[0] if modelos else None)


def guardar_csv(nombre, cabecera, filas):
    with open(os.path.join(OUT, nombre), "w", encoding="utf-8") as f:
        f.write(",".join(cabecera) + "\n")
        for fila in filas:
            f.write(",".join(str(x) for x in fila) + "\n")


def panel_formas(modelos, titulos, archivo, sup):
    fig, axs = plt.subplots(1, len(modelos), figsize=(3.1 * len(modelos), 3.3))
    rec = recorte_auto(modelos[-1], margen=10)
    for ax, m, t in zip(np.atleast_1d(axs), modelos, titulos):
        ax.imshow(imagen_rgb(m, rec), interpolation="nearest")
        ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(sup); fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(OUT, archivo)); plt.close(fig)


# ---------------------------------------------------------------------------
def exp1_validacion(n):
    """Sec. 2.3: sin viento, 15 °C, RH 40 %, 10 días secos, pendiente máx 15°."""
    vel_calc, vel_frente, series = [], [], []
    for s in range(n):
        p = ParametrosModelo(**{**BASE_SENS, "filas": 400, "columnas": 400, "ignicion": (200, 200),
                                "viento": 0, "semilla": s})
        m = AutomataIncendio(p); m.correr(300)
        h = np.array(m.hist_R)
        vel_calc.append(np.nanmean(h[:, 1]))
        t, v = m.velocidad_frente(); vel_frente.append(v[t > 30].mean())
        # serie de velocidad calculada suavizada (media móvil 10 min) como Fig. 5
        r = h[:, 1]; k = 10
        series.append((h[k - 1:, 0], np.convolve(np.nan_to_num(r, nan=np.nanmean(r)), np.ones(k) / k, "valid")))
    fig, ax = plt.subplots(figsize=(6, 3))
    t, r = series[0]
    ax.plot(t, r, color="tab:blue", lw=1, label="Velocidad calculada R (réplica 1)")
    ax.axhline(np.mean(vel_calc), color="tab:blue", ls="--", label=f"Media modelo implementado = {np.mean(vel_calc):.2f} m/min")
    ax.axhline(0.69, color="tab:red", ls=":", label="Media del artículo = 0.69 m/min")
    ax.axhline(0.87, color="tab:green", ls="-.", label="Experimental (Yan et al.) = 0.87 m/min")
    ax.set_xlabel("Tiempo (min)"); ax.set_ylabel("R (m/min)"); ax.set_ylim(0, 1.2)
    ax.set_title("Exp. 1 — Validación de la velocidad de propagación (análogo a Fig. 5)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp1_validacion_velocidad.png")); plt.close(fig)
    return {"vel_calculada_media": float(np.mean(vel_calc)), "vel_calculada_std": float(np.std(vel_calc)),
            "vel_frente_media": float(np.mean(vel_frente)), "vel_frente_std": float(np.std(vel_frente)),
            "articulo": 0.69, "experimental": 0.87}


def exp2_caso_anning(n):
    """Sec. 3: ignición (200,600), V=4.9 m/s, theta=70°, 15 °C, RH 50.8 %, 10 días,
    pino de Yunnan, pendiente máx 60°, 360 min. Terreno sintético (sin DEM real)."""
    res, final, m = correr(n, 360, guardar_modelo=True, ignicion=(200, 600), viento=4.9,
                           dir_viento=70, humedad=50.8, pendiente_max=60)
    r = res[0]
    fig, axs = plt.subplots(2, 2, figsize=(8, 5.5))
    for ax, k, lab in zip(axs.ravel(), ["quemada_ha", "tasa_quemada", "ardiendo_ha", "tasa_ardiendo"],
                          ["a. Área quemada (ha)", "b. Tasa de cambio del área quemada (ha/min)",
                           "c. Área en combustión (ha)", "d. Tasa de cambio del área en combustión (ha/min)"]):
        ax.plot(r["t"], r[k], color="black", lw=0.9); ax.set_title(lab, fontsize=8)
        ax.set_xlabel("Tiempo (min)"); ax.grid(alpha=0.3)
    fig.suptitle("Exp. 2 — Caso Anning (condiciones del artículo, terreno sintético) — análogo a Fig. 7")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp2_caso_anning_indicadores.png")); plt.close(fig)
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(imagen_rgb(m, recorte_auto(m)), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Forma del área afectada (réplica 1)"); leyenda(ax)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp2_caso_anning_forma.png")); plt.close(fig)
    guardar_csv("exp2_caso_anning.csv", ["replica", "area_quemada_ha"],
                [(i + 1, round(a, 2)) for i, a in enumerate(final)])
    return {"areas": final.round(2).tolist(), "media": float(final.mean()), "std": float(final.std()),
            "articulo_media": 2281.2, "wu_et_al": 2268}


def exp3_viento(n):
    vientos = [2, 4, 6, 8, 10]; paper = [1.00, 1.05, 1.09, 1.28, 1.37]
    medias, curvas, modelos = [], [], []
    for v in vientos:
        res, final, m = correr(n, 300, guardar_modelo=True, viento=v)
        medias.append(final.mean()); curvas.append(res[0]); modelos.append(m)
    ratios = np.array(medias) / medias[0]
    panel_formas([modelos[i] for i in (0, 1, 2)], ["a. 2 m/s", "b. 4 m/s", "c. 6 m/s"],
                 "exp3_viento_formas.png", "Exp. 3 — Forma del frente vs velocidad del viento (análogo a Fig. 8)")
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for v, r in zip(vientos, curvas):
        axs[0].plot(r["t"], r["quemada_ha"], label=f"{v} m/s")
        axs[1].plot(r["t"], r["ardiendo_ha"], label=f"{v} m/s")
    axs[0].set_title("a. Área quemada (ha)"); axs[1].set_title("b. Área en combustión (ha)")
    for ax in axs: ax.set_xlabel("Tiempo (min)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "exp3_viento_curvas.png")); plt.close(fig)
    guardar_csv("exp3_viento.csv", ["viento_ms", "area_media_ha", "razon_modelo", "razon_articulo"],
                [(v, round(a, 2), round(r, 2), pr) for v, a, r, pr in zip(vientos, medias, ratios, paper)])
    return {"x": vientos, "areas": np.round(medias, 2).tolist(), "razon": np.round(ratios, 2).tolist(), "razon_articulo": paper}


def exp4_vegetacion(n):
    nombres = list(VEGETACION_KS); ks = list(VEGETACION_KS.values())
    paper = [1.00, 1.17, 1.43, 1.49, 1.60, 1.77]
    medias, modelos = [], []
    for k in ks:
        _, final, m = correr(n, 300, guardar_modelo=True, viento=5, ks=k)
        medias.append(final.mean()); modelos.append(m)
    ratios = np.array(medias) / medias[0]
    panel_formas([modelos[i] for i in (0, 1, 3, 5)], ["Ks=0.8", "Ks=1.0", "Ks=1.6", "Ks=2.0"],
                 "exp4_vegetacion_formas.png", "Exp. 4 — Forma del frente vs tipo de vegetación (análogo a Fig. 10)")
    guardar_csv("exp4_vegetacion.csv", ["vegetacion", "ks", "area_media_ha", "razon_modelo", "razon_articulo"],
                [(nm, k, round(a, 2), round(r, 2), pr) for nm, k, a, r, pr in zip(nombres, ks, medias, ratios, paper)])
    return {"x": ks, "nombres": nombres, "areas": np.round(medias, 2).tolist(), "razon": np.round(ratios, 2).tolist(), "razon_articulo": paper}


def exp5_pendiente(n):
    pend = [5, 15, 25]; paper = [1.00, 1.50, 1.92]
    medias, modelos = [], []
    for s in pend:
        _, final, m = correr(n, 300, guardar_modelo=True, viento=5, pendiente_max=s)
        medias.append(final.mean()); modelos.append(m)
    ratios = np.array(medias) / medias[0]
    panel_formas(modelos, [f"{s}°" for s in pend], "exp5_pendiente_formas.png",
                 "Exp. 5 — Forma del frente vs pendiente máxima (análogo a Fig. 12)")
    guardar_csv("exp5_pendiente.csv", ["pendiente_max", "area_media_ha", "razon_modelo", "razon_articulo"],
                [(s, round(a, 2), round(r, 2), pr) for s, a, r, pr in zip(pend, medias, ratios, paper)])
    return {"x": pend, "areas": np.round(medias, 2).tolist(), "razon": np.round(ratios, 2).tolist(), "razon_articulo": paper}


def fig_razones(r3, r4, r5):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for ax, r, xl, t in zip(axs, [r3, r4, r5], ["Viento (m/s)", "Ks", "Pendiente máx (°)"],
                            ["Viento", "Vegetación", "Pendiente"]):
        ax.plot(r["x"], r["razon"], "o-", label="Modelo implementado")
        ax.plot(r["x"], r["razon_articulo"], "s--", label="Artículo (Tablas 5-7)")
        ax.set_xlabel(xl); ax.set_ylabel("Área / área del primer nivel"); ax.set_title(t)
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.suptitle("Razón de área quemada respecto al nivel más bajo: implementación vs artículo")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "comparacion_razones.png")); plt.close(fig)


def exp6_adaptacion(n):
    """Modelo base (homogéneo, sin obstáculos) vs adaptado (cortafuegos y mosaico)."""
    cfg = dict(viento=6, dir_viento=60, filas=400, columnas=400, ignicion=(200, 200))
    c = 200
    cortaf = [("col", c + 12, 2, (c - 4, c + 2)), ("fila", c - 14, 2, None)]
    variantes = {
        "Base (artículo)": ParametrosAdaptacion(),
        "+ Cortafuegos": ParametrosAdaptacion(cortafuegos=True, posicion_cortafuegos=cortaf),
        "+ Mosaico vegetación": ParametrosAdaptacion(mosaico_vegetacion=True),
        "Adaptado completo": ParametrosAdaptacion(cortafuegos=True, mosaico_vegetacion=True, posicion_cortafuegos=cortaf),
    }
    out, modelos, curvas = {}, [], {}
    for nombre, a in variantes.items():
        res, final, m = correr(n, 300, adapt=a, guardar_modelo=True, **cfg)
        out[nombre] = {"media": float(final.mean()), "std": float(final.std())}
        modelos.append(m); curvas[nombre] = res[0]
    fig, axs = plt.subplots(1, 4, figsize=(13, 3.6))
    rec = ((165, 235), (175, 245))
    for ax, m, nm in zip(axs, modelos, variantes):
        ax.imshow(imagen_rgb(m, rec), interpolation="nearest"); ax.set_title(f"{nm}\n{out[nm]['media']:.1f} ha", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    leyenda(axs[-1], True)
    fig.suptitle("Exp. 6 — Modelo base vs adaptaciones (viento 6 m/s a 60°, 300 min)")
    fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(os.path.join(OUT, "exp6_base_vs_adaptado.png")); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    for nm, r in curvas.items(): ax.plot(r["t"], r["quemada_ha"], label=nm)
    ax.set_xlabel("Tiempo (min)"); ax.set_ylabel("Área quemada (ha)"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    ax.set_title("Exp. 6 — Evolución del área quemada"); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "exp6_curvas.png")); plt.close(fig)
    guardar_csv("exp6_adaptacion.csv", ["variante", "area_media_ha", "desv_ha"],
                [(k, round(v["media"], 2), round(v["std"], 2)) for k, v in out.items()])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rapido", action="store_true")
    n = 2 if ap.parse_args().rapido else 5
    t0 = time.time(); R = {"replicas": n}
    for nombre, f in [("exp1", exp1_validacion), ("exp2", exp2_caso_anning), ("exp3", exp3_viento),
                      ("exp4", exp4_vegetacion), ("exp5", exp5_pendiente), ("exp6", exp6_adaptacion)]:
        R[nombre] = f(n); print(nombre, "listo", round(time.time() - t0), "s"); print(R[nombre])
    fig_razones(R["exp3"], R["exp4"], R["exp5"])
    with open(os.path.join(OUT, "resumen_resultados.json"), "w", encoding="utf-8") as fh:
        json.dump(R, fh, indent=2, ensure_ascii=False)
    print("Resultados en", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
