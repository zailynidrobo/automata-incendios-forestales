"""
Autómata celular de propagación de incendios forestales con acoplamiento multifactor.

Adaptación de:
  Z. Fangrong, G. Yuning, Q. Guochao, M. Yi, W. Guofang (2024).
  "Multi-factor coupled forest fire model based on cellular automata".
  Journal of Safety Science and Resilience 5, 413-421.

Elementos del artículo que se conservan:
  * Grilla 2D de celdas de 30 m x 30 m, vecindario de Moore (8 vecinos).
  * Cinco estados S0..S4 (Tabla 1 del artículo).
  * Velocidad de propagación de Wang Zhengfei: R = R0 * Ks * Kw * Kphi (Ec. 2).
  * R0 = aT + bV + c(100-RH) - D, a=0.03, b=0.05, c=0.01, D=0.3 (Ec. 3).
  * Ks según tipo de vegetación (Tabla 2).
  * Kw = exp(0.1783 * v * cos(theta - beta_dir)) proyectado por dirección (Tabla 3).
  * Kphi = exp(+-3.533 * tan(|phi|)^1.2) según pendiente relativa (Ec. 4-7).
  * Probabilidad de ignición P = (pf/pt) * (pd + pm + pks + ps), normalizada (Ec. 1),
    con pt (dificultad de ignición) entero aleatorio en [1, 255] por celda.
  * Métricas: área quemada, tasa de cambio del área quemada, área en combustión
    y su tasa de cambio (Ec. 8).

Elementos de la adaptación del grupo (desactivables, ver ParametrosAdaptacion):
  * Cortafuegos / celdas no combustibles (ríos, vías) como obstáculos.
  * Mosaico heterogéneo de vegetación (varios Ks en la misma grilla).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.ndimage import gaussian_filter

# ---------------------------------------------------------------------------
# Estados (Tabla 1)
# ---------------------------------------------------------------------------
S0_SIN_QUEMAR = 0      # no quemada, puede encenderse con cierta probabilidad
S1_ENCENDIDA = 1       # encendida, aún no transfiere calor
S2_ARDIENDO = 2        # ardiendo, transfiere calor a sus vecinas
S3_EXTINGUIENDOSE = 3  # extinguiéndose, ya no transfiere calor
S4_QUEMADA = 4         # extinguida / consumida
NO_COMBUSTIBLE = 5     # (adaptación) cortafuegos, río o vía: nunca arde

NOMBRES_ESTADO = {
    0: "S0 sin quemar", 1: "S1 encendida", 2: "S2 ardiendo",
    3: "S3 extinguiéndose", 4: "S4 quemada", 5: "No combustible",
}

# Tabla 2: coeficiente de configuración del combustible Ks
VEGETACION_KS = {
    "Agujas de pino aplastadas": 0.8,
    "Pino rojo / Huashan / Yunnan": 1.0,
    "Ramas y hojas muertas": 1.2,
    "Paja (thatch)": 1.6,
    "Cyperus rotundus y Betula": 1.8,
    "Pastizal": 2.0,
}

# Vecindario de Moore. Filas crecen hacia el SUR, columnas hacia el ESTE.
# (dfila, dcol, nombre, ángulo beta medido en sentido horario desde el Norte)
VECINOS = [
    (-1, -1, "NO", 1.75 * np.pi),  # OA noroeste
    (-1,  0, "N",  0.00 * np.pi),  # OB norte
    (-1,  1, "NE", 0.25 * np.pi),  # OC noreste
    ( 0,  1, "E",  0.50 * np.pi),  # OD este
    ( 1,  1, "SE", 0.75 * np.pi),  # OE sureste
    ( 1,  0, "S",  1.00 * np.pi),  # OF sur
    ( 1, -1, "SO", 1.25 * np.pi),  # OG suroeste
    ( 0, -1, "O",  1.50 * np.pi),  # OH oeste
]


@dataclass
class ParametrosModelo:
    # Grilla
    filas: int = 800
    columnas: int = 800
    tam_celda: float = 30.0            # m (artículo: 30 m x 30 m)
    dt: float = 1.0                    # min por iteración
    # Meteorología (uniforme en espacio y tiempo, como en el artículo)
    temperatura: float = 15.0          # T máx diaria (°C)
    humedad: float = 40.0              # RH (%)
    viento: float = 0.0                # v (m/s)
    dir_viento: float = 0.0            # theta (grados, horario desde el Norte, hacia donde sopla)
    dias_sin_lluvia: int = 10
    # Combustible y terreno
    ks: float = 1.0                    # Pino de Yunnan por defecto
    pendiente_max: float = 15.0        # grados
    # Ignición
    ignicion: tuple = (400, 400)       # (fila, columna)
    semilla: int = 0
    # Duraciones de estados (min)
    t_encendida: float = 2.0           # S1
    factor_t_ardiendo: float = 1.5     # S2 = factor * L / (R0*Ks)
    factor_t_extincion: float = 0.3    # S3 = factor * duración S2


@dataclass
class ParametrosAdaptacion:
    cortafuegos: bool = False          # agrega franjas no combustibles
    mosaico_vegetacion: bool = False   # Ks heterogéneo por parches
    posicion_cortafuegos: list = field(default_factory=list)  # [(tipo, indice, ancho, hueco)]


# ---------------------------------------------------------------------------
# Componentes del modelo de Wang Zhengfei
# ---------------------------------------------------------------------------
def velocidad_inicial(T: float, V: float, RH: float) -> float:
    """Ec. (3): R0 = aT + bV + c(100 - RH) - D  [m/min].

    El artículo escribe c(1-RH); con RH en %, la forma original de Wang Zhengfei
    es c(100-RH). V se toma en m/s (en m/min el término bV daría velocidades irreales).
    """
    a, b, c, D = 0.03, 0.05, 0.01, 0.3
    return max(a * T + b * V + c * (100.0 - RH) - D, 0.01)


def coef_viento(v: float, theta_deg: float) -> np.ndarray:
    """Tabla 3: Kw = exp(0.1783 * v * cos(theta - beta)) para las 8 direcciones."""
    theta = np.deg2rad(theta_deg)
    return np.array([np.exp(0.1783 * v * np.cos(theta - beta)) for *_, beta in VECINOS])


def coef_pendiente(phi: np.ndarray) -> np.ndarray:
    """Ec. (5)-(7): exp(+3.533 tan^1.2 phi) cuesta arriba, exp(-...) cuesta abajo, 1 si plano."""
    t = np.tan(np.abs(phi)) ** 1.2
    return np.exp(np.sign(phi) * 3.533 * t)


def indice_peligro_meteorologico(T, RH, v, dias) -> float:
    """pm: probabilidad meteorológica a partir de un índice de peligro de incendio.

    El artículo usa el 'Forest Fire Danger Rating' (Fig. 2) sin dar fórmula. Se usa un
    índice tipo puntaje chino de 5 niveles: cada factor suma puntos, se clasifica en
    niveles 1..5 y pm = nivel / 5.
    """
    pts = 0
    pts += 0 if T < 5 else 4 if T < 11 else 8 if T < 16 else 12 if T < 21 else 16 if T < 26 else 20
    pts += 25 if RH < 30 else 20 if RH < 45 else 15 if RH < 60 else 10 if RH < 75 else 5
    pts += 3 if v < 2 else 7 if v < 4 else 11 if v < 6 else 15 if v < 8 else 20
    pts += 0 if dias < 1 else 10 if dias < 3 else 20 if dias < 6 else 30 if dias < 10 else 35
    nivel = 1 if pts <= 25 else 2 if pts <= 50 else 3 if pts <= 72 else 4 if pts <= 90 else 5
    return nivel / 5.0


def generar_terreno(filas, columnas, pendiente_max_deg, tam_celda, rng,
                    fraccion_ladera=0.6) -> np.ndarray:
    """DEM sintético de montaña: una ladera dominante (plano inclinado que sube hacia
    el Norte) más colinas suaves aleatorias. Se escala para que la pendiente máxima
    entre celdas vecinas ortogonales sea exactamente `pendiente_max_deg`.
    `fraccion_ladera` es la parte de la pendiente máxima que aporta la ladera.
    (Simplificación: el artículo usa el DEM real de Anning, Yunnan.)"""
    if pendiente_max_deg <= 0:
        return np.zeros((filas, columnas))
    colinas = gaussian_filter(rng.standard_normal((filas, columnas)), sigma=25)
    colinas += 0.5 * gaussian_filter(rng.standard_normal((filas, columnas)), sigma=8)
    gmax = max(np.abs(np.diff(colinas, axis=0)).max(), np.abs(np.diff(colinas, axis=1)).max())
    colinas /= gmax                                   # pendiente máx de colinas = 1 (unidad/celda)
    ladera = -np.arange(filas)[:, None] * np.ones((1, columnas))  # sube hacia el Norte (fila 0)
    z = fraccion_ladera * ladera + (1 - fraccion_ladera) * colinas
    gmax = max(np.abs(np.diff(z, axis=0)).max(), np.abs(np.diff(z, axis=1)).max())
    return z / gmax * np.tan(np.deg2rad(pendiente_max_deg)) * tam_celda


def generar_mosaico(filas, columnas, rng) -> np.ndarray:
    """(Adaptación) parches de vegetación con distintos Ks de la Tabla 2."""
    ks_vals = np.array(list(VEGETACION_KS.values()))
    campo = gaussian_filter(rng.standard_normal((filas, columnas)), sigma=30)
    q = np.quantile(campo, np.linspace(0, 1, len(ks_vals) + 1)[1:-1])
    return ks_vals[np.digitize(campo, q)]


# ---------------------------------------------------------------------------
# Autómata celular
# ---------------------------------------------------------------------------
class AutomataIncendio:
    """M = (A, Q, N, delta)
    A: grilla filas x columnas de celdas de 30 m
    Q: {S0, S1, S2, S3, S4} (+ no combustible en la adaptación)
    N: vecindario de Moore (8 vecinos)
    delta: reglas descritas en `paso()`.
    """

    def __init__(self, p: ParametrosModelo, a: ParametrosAdaptacion | None = None):
        self.p = p
        self.a = a or ParametrosAdaptacion()
        self.rng = np.random.default_rng(p.semilla)
        F, C = p.filas, p.columnas
        L = p.tam_celda

        self.estado = np.zeros((F, C), dtype=np.int8)
        self.t_estado = np.zeros((F, C), dtype=np.float32)   # tiempo en el estado actual
        # pt: dificultad de ignición, entero aleatorio en [1,255] (sección 2.2.2)
        self.pt = self.rng.integers(1, 256, size=(F, C)).astype(np.float32)
        self.elev = generar_terreno(F, C, p.pendiente_max, L, self.rng)
        self.ks = (generar_mosaico(F, C, self.rng) if self.a.mosaico_vegetacion
                   else np.full((F, C), p.ks))

        if self.a.cortafuegos:
            for tipo, idx, ancho, hueco in self.a.posicion_cortafuegos:
                if tipo == "fila":
                    self.estado[idx:idx + ancho, :] = NO_COMBUSTIBLE
                    if hueco:
                        self.estado[idx:idx + ancho, hueco[0]:hueco[1]] = S0_SIN_QUEMAR
                else:
                    self.estado[:, idx:idx + ancho] = NO_COMBUSTIBLE
                    if hueco:
                        self.estado[hueco[0]:hueco[1], idx:idx + ancho] = S0_SIN_QUEMAR

        # Velocidad inicial y factores globales
        self.R0 = velocidad_inicial(p.temperatura, p.viento, p.humedad)
        self.Kw = coef_viento(p.viento, p.dir_viento)
        self.pm = indice_peligro_meteorologico(p.temperatura, p.humedad, p.viento, p.dias_sin_lluvia)
        self.pks = self.ks / max(VEGETACION_KS.values())     # pks normalizado a [0,1]

        # Duraciones de estados por celda
        r_base = self.R0 * self.ks
        self.t_ardiendo = np.clip(p.factor_t_ardiendo * L / r_base, 10, 300).astype(np.float32)
        self.t_extincion = (p.factor_t_extincion * self.t_ardiendo).astype(np.float32)

        # Precalcular, para cada dirección d, la velocidad R con la que una fuente
        # en (i - df, j - dc) propaga hacia la celda destino (i, j).
        self.dist = np.array([L * np.hypot(df, dc) for df, dc, *_ in VECINOS])
        self.R_dir = np.zeros((8, F, C), dtype=np.float32)
        for d, (df, dc, _, _) in enumerate(VECINOS):
            fuente_elev = self._desplazar(self.elev, df, dc, relleno=np.nan)
            phi = np.arctan((self.elev - fuente_elev) / self.dist[d])   # Ec. (4)
            phi = np.clip(np.nan_to_num(phi), -np.deg2rad(p.pendiente_max), np.deg2rad(p.pendiente_max))
            self.R_dir[d] = self.R0 * self.ks * self.Kw[d] * coef_pendiente(phi)
        # pd: probabilidad por distancia (1 ortogonal, 1/sqrt2 diagonal)
        self.pd = L / self.dist
        # Progreso acumulado del frente desde cada dirección
        self.progreso = np.zeros((8, F, C), dtype=np.float32)

        f0, c0 = p.ignicion
        self.estado[f0, c0] = S2_ARDIENDO
        self.t = 0.0
        self.historial = []
        self.hist_R = []   # velocidad de Wang media de las interacciones activas
        self._registrar()

    @staticmethod
    def _desplazar(arr, df, dc, relleno=0):
        """out[i,j] = arr[i-df, j-dc]  (valor de la vecina que está en dirección -d)."""
        out = np.full_like(arr, relleno, dtype=float if relleno is np.nan else arr.dtype)
        F, C = arr.shape
        si = slice(max(df, 0), F + min(df, 0)); so = slice(max(-df, 0), F + min(-df, 0))
        sj = slice(max(dc, 0), C + min(dc, 0)); sk = slice(max(-dc, 0), C + min(-dc, 0))
        out[si, sj] = arr[so, sk]
        return out

    # -----------------------------------------------------------------------
    def intensidad_fuego(self):
        """pf en (0,255): intensidad de la celda ardiendo; crece tras la ignición,
        alcanza su pico a la mitad de la combustión y decae (curva tipo campana)."""
        frac = np.clip(self.t_estado / self.t_ardiendo, 0, 1)
        return 255.0 * (0.3 + 0.7 * np.sin(np.pi * frac))

    def paso(self):
        """Una iteración (dt minutos). Actualización síncrona."""
        p = self.p
        e = self.estado
        ardiendo = (e == S2_ARDIENDO)
        pf = np.where(ardiendo, self.intensidad_fuego(), 0.0)
        susceptible = (e == S0_SIN_QUEMAR)

        nuevo_encendido = np.zeros_like(susceptible)
        suma_R, n_R = 0.0, 0
        for d, (df, dc, _, _) in enumerate(VECINOS):
            # La celda destino (i,j) recibe calor de su vecina en (i-df, j-dc)
            fuente_ardiendo = self._desplazar(ardiendo, df, dc, relleno=False)
            # Regla 1b: si el frente ya entró en la celda (progreso > 0) sigue avanzando
            # aunque la fuente haya pasado a S3: el fuego ya está dentro de la celda.
            activo = (fuente_ardiendo | (self.progreso[d] > 0)) & susceptible
            if not activo.any():
                continue
            # Regla 1: el frente avanza R*dt hacia la celda
            R_act = self.R_dir[d][activo]
            self.progreso[d][activo] += R_act * p.dt
            suma_R += float(R_act.sum()); n_R += R_act.size
            # Regla 2: al llegar el frente (progreso >= distancia) se hace un intento
            # de ignición con probabilidad P (Ec. 1)
            llega = activo & (self.progreso[d] >= self.dist[d])
            if not llega.any():
                continue
            pf_f = np.maximum(self._desplazar(pf, df, dc, relleno=0.0)[llega], 255.0 * 0.3)
            R = self.R_dir[d][llega]
            ps = 1.0 - np.exp(-R * p.dt / self.dist[d])           # prob. por velocidad
            suma = self.pd[d] + self.pm + self.pks[llega] + ps     # pd + pm + pks + ps
            P = np.clip((pf_f / self.pt[llega]) * suma / 4.0, 0, 1)  # normalización a [0,1]
            exito = self.rng.random(P.shape) < P
            idx = np.flatnonzero(llega)
            nuevo_encendido.flat[idx[exito]] = True
            # Si falla, el frente debe volver a recorrer la celda (reintento)
            self.progreso[d].flat[idx[~exito]] = 0.0

        # Avance temporal de los estados
        self.t_estado += p.dt
        a_S2 = (e == S1_ENCENDIDA) & (self.t_estado >= p.t_encendida)
        a_S3 = (e == S2_ARDIENDO) & (self.t_estado >= self.t_ardiendo)
        a_S4 = (e == S3_EXTINGUIENDOSE) & (self.t_estado >= self.t_extincion)
        e[a_S4] = S4_QUEMADA
        e[a_S3] = S3_EXTINGUIENDOSE
        e[a_S2] = S2_ARDIENDO
        e[nuevo_encendido] = S1_ENCENDIDA
        self.t_estado[a_S2 | a_S3 | a_S4 | nuevo_encendido] = 0.0
        self.progreso[:, nuevo_encendido] = 0.0

        self.hist_R.append((self.t, suma_R / n_R if n_R else np.nan))
        self.t += p.dt
        self._registrar()

    def _registrar(self):
        e = self.estado
        ha = self.p.tam_celda ** 2 / 1e4
        quemada = np.count_nonzero((e >= S1_ENCENDIDA) & (e <= S4_QUEMADA)) * ha
        ardiendo = np.count_nonzero(e == S2_ARDIENDO) * ha
        self.historial.append((self.t, quemada, ardiendo))

    def activo(self):
        e = self.estado
        return bool(np.any((e >= S1_ENCENDIDA) & (e <= S3_EXTINGUIENDOSE)))

    def avanzar(self):
        """Un paso de tiempo; si el fuego ya se apagó solo avanza el reloj."""
        if self.activo():
            self.paso()
        else:
            self.hist_R.append((self.t, np.nan))
            self.t += self.p.dt
            self._registrar()

    def correr(self, minutos: float, callback=None, cada: int = 10):
        n = int(round(minutos / self.p.dt))
        for k in range(n):
            self.avanzar()
            if callback and (k + 1) % cada == 0:
                callback(self)
        return self.metricas()

    def metricas(self):
        h = np.array(self.historial)
        t, quemada, ardiendo = h[:, 0], h[:, 1], h[:, 2]
        dq = np.gradient(quemada, t) if len(t) > 1 else np.zeros_like(t)   # Ec. (8)
        da = np.gradient(ardiendo, t) if len(t) > 1 else np.zeros_like(t)
        return {"t": t, "quemada_ha": quemada, "ardiendo_ha": ardiendo,
                "tasa_quemada": dq, "tasa_ardiendo": da}

    def velocidad_frente(self):
        """Velocidad media de propagación (m/min) a partir del radio equivalente
        r = sqrt(A/pi) del área quemada, suavizada con media móvil de 10 min."""
        h = np.array(self.historial)
        r = np.sqrt(h[:, 1] * 1e4 / np.pi)
        v = np.gradient(r, h[:, 0])
        k = 10
        v_s = np.convolve(v, np.ones(k) / k, mode="valid")
        return h[k - 1:, 0], v_s
