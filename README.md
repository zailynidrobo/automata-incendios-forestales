# Autómata celular de incendios forestales — modelo multifactor (Wang Zhengfei)

Proyecto final de Teoría y Dinámica de Sistemas (Unicauca, FIET).
Adaptación e implementación de: Z. Fangrong et al. (2024), *Multi-factor coupled forest fire model
based on cellular automata*, Journal of Safety Science and Resilience 5, 413–421.

## Estructura

```
src/modelo_incendio.py   Autómata: estados S0–S4, vecindario de Moore, reglas, Wang Zhengfei
src/simulador.py         Simulación visual iteración a iteración (ventana en vivo o GIF)
src/experimentos.py      Experimentos 1–6, figuras y tablas
src/visual.py            Colores y renderizado de la grilla
resultados/              Figuras PNG, tablas CSV, resumen_resultados.json y GIFs
```

## Instalación

```
pip install numpy scipy matplotlib pillow
```

## Uso

```
cd src
python simulador.py                                   # validación: sin viento, 15 °C, RH 40 %
python simulador.py --viento 6 --dir 60               # viento hacia el NE
python simulador.py --vegetacion Pastizal --viento 5
python simulador.py --pendiente 25 --viento 5
python simulador.py --cortafuegos --mosaico --viento 6   # versión adaptada
python simulador.py --viento 6 --gif ../resultados/sim.gif
python experimentos.py            # reproduce todas las figuras (≈ 5 min)
python experimentos.py --rapido   # 2 réplicas por escenario
```

Parámetros del simulador: `--tam` (celdas por lado, 30 m c/u), `--minutos`, `--temp`, `--rh`,
`--viento` (m/s), `--dir` (grados desde el Norte, sentido horario, hacia donde sopla),
`--dias` (días sin lluvia), `--vegetacion`, `--pendiente` (pendiente máxima en grados),
`--semilla`, `--cortafuegos`, `--mosaico`.

## Colores

Verde: S0 sin quemar (sombreado según relieve) · Amarillo: S1 encendida · Rojo: S2 ardiendo ·
Marrón: S3 extinguiéndose · Negro: S4 quemada · Azul: no combustible (adaptación).
