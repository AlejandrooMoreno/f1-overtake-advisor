import json
import numpy as np
import random

# --- DEFINICIÓN DE ACCIONES ---
# 0: Overtake   (Ataque total, máximo riesgo y consumo)
# 1: Push       (Ritmo fuerte, consumo alto)
# 2: Maintain   (Ritmo de carrera, gestión equilibrada)
# 3: Lift&Coast (Ahorro de energía, pérdida leve de tiempo)
# 4: Cool Tires (Enfriar gomas, ritmo lento)
ACCIONES = [0, 1, 2, 3, 4]

# (factor_velocidad, gasto_bateria_base, gasto_goma_base) por longitud de referencia
MODOS_CONDUCCION = {
    1: (1.02, 3.0, 0.60),   # PUSH
    2: (1.00, -1.5, 0.40),  # MAINTAIN
    3: (0.95, -4.0, 0.20),  # LIFT & COAST
    4: (0.90, -2.5, 0.06),  # COOL TIRES
}

PERFILES_RIVAL = ("AGRESIVO", "EQUILIBRADO", "CONSERVADOR")

# Multiplicador de desgaste de neumáticos según tipo de sector
FACTOR_DESGASTE_SECTOR = {
    "RECTA": 0.5,
    "FRENADA": 1.2,
    "CURVA": 1.8,
}
LONGITUD_REF_SECTOR = 200.0


def _calcular_penalizacion_goma(neumaticos):
    """Calcula la pérdida de rendimiento por desgaste (fase lineal + cliff < 40%)."""
    desgaste_total = 100.0 - neumaticos
    penalizacion_lineal = desgaste_total * 0.0005
    penalizacion_cliff = 0.0
    if neumaticos < 40.0:
        penalizacion_cliff = (40.0 - neumaticos) * 0.003
    return penalizacion_lineal + penalizacion_cliff


class Auto:
    def __init__(self, nombre, rendimiento_base):
        self.nombre = nombre
        # Rendimiento: 1.0 es la referencia. +/- 0.01 es mucha diferencia.
        self.rendimiento = rendimiento_base
        self.bateria = 100.0    # 0-100
        self.neumaticos = 100.0 # 0-100 (Vida útil)

    def reset(self):
        self.bateria = 100.0
        self.neumaticos = 100.0


def cargar_escuderias(ruta_json="escuderias_bahrain.json"):
    """Carga las escuderías desde JSON y devuelve un dict {nombre: Auto}."""
    with open(ruta_json, 'r', encoding='utf-8') as f:
        data = json.load(f)

    lista = data["escuderias"] if isinstance(data, dict) else data
    return {e["nombre"]: Auto(e["nombre"], e["rendimiento"]) for e in lista}


class F1Env:
    def __init__(self, mapa_pista, auto_agente, auto_rival, perfil_rival=None):
        self.track = mapa_pista # Lista de sectores cargada del JSON
        self.agent = auto_agente
        self.rival = auto_rival
        self.perfil_rival_fijo = perfil_rival
        self.perfil_rival = perfil_rival or "EQUILIBRADO"

        # Variables de estado
        self.sector_index = 0
        self.vuelta = 0
        self.gap_segundos = 0.5
        self.ritmo_rival = 1 # 0: Cayendo/Lento, 1: Normal, 2: Defendiendo/Rápido
        self.tiempo_episodio = 0.0
        self.ultimo_delta = 0.0
        self.ultimo_intento_fallido = False
        self.game_over = False

    def reset(
        self, bat_agente=100.0, goma_agente=100.0,
        bat_rival=100.0, goma_rival=100.0, gap_inicial=None,
        sector_inicial=0,
    ):
        """Reinicia la carrera para un nuevo episodio con recursos, gap y sector iniciales opcionales."""
        self.agent.reset()
        self.rival.reset()
        self.agent.bateria = float(np.clip(bat_agente, 0, 100))
        self.agent.neumaticos = float(np.clip(goma_agente, 0, 100))
        self.rival.bateria = float(np.clip(bat_rival, 0, 100))
        self.rival.neumaticos = float(np.clip(goma_rival, 0, 100))

        self.sector_index = int(sector_inicial) % len(self.track)
        self.vuelta = 0

        # Iniciamos con gap y perfil de rival variados para entrenar generalización
        self.gap_segundos = float(gap_inicial) if gap_inicial is not None else random.uniform(0.2, 1.8)
        self.perfil_rival = self.perfil_rival_fijo or random.choice(PERFILES_RIVAL)
        self.ritmo_rival = 1
        self.tiempo_episodio = 0.0
        self.ultimo_delta = 0.0
        self.ultimo_intento_fallido = False
        self.game_over = False

        return self._obtener_estado()

    def _elegir_accion_rival(self, tipo_sector):
        """Política heurística del rival según su perfil asignado en el episodio."""
        gap = self.gap_segundos
        bat = self.rival.bateria
        goma = self.rival.neumaticos

        if self.perfil_rival == "AGRESIVO":
            if gap <= 1.2 and bat > 10:
                return 1 # Push
            return 2 # Maintain

        if self.perfil_rival == "CONSERVADOR":
            if goma < 50 and gap > 0.6:
                return 4 # Cool Tires
            if gap <= 0.5 and bat > 30:
                return 1 # Push
            return 2 # Maintain

        # EQUILIBRADO
        if gap <= 0.8 and tipo_sector in ("RECTA", "FRENADA") and bat > 25 and goma > 40:
            return 1 # Push
        if gap > 1.5 and bat < 60:
            return 3 # Lift & Coast
        return 2 # Maintain

    def _velocidad_y_consumos(
        self, auto, accion, limite_fisico, factor_long, factor_sector,
        drs_disponible=False, aire_sucio=False
    ):
        """Calcula velocidad efectiva y consumos para modos continuos (1..4)."""
        factor_vel, gasto_bat_base, gasto_goma_base = MODOS_CONDUCCION[accion]
        gasto_bateria = gasto_bat_base * factor_long
        gasto_goma = gasto_goma_base * factor_long * factor_sector

        if drs_disponible and accion <= 1:
            factor_vel += 0.025
        if aire_sucio:
            factor_vel -= 0.015
            gasto_goma *= 1.20

        if auto.bateria <= 5 and accion < 2:
            factor_vel = 0.95

        factor_vel_final = factor_vel - _calcular_penalizacion_goma(auto.neumaticos)
        velocidad = limite_fisico * auto.rendimiento * factor_vel_final
        return velocidad, gasto_bateria, gasto_goma

    def step(self, accion):
        """Avanza la simulación un sector."""
        sector_actual = self.track[self.sector_index]
        limite_fisico = sector_actual.get('avg_speed_kmh', sector_actual['max_speed_kmh'])
        prob_adelantar = sector_actual['prob_adelantar']
        tipo_sector = sector_actual['tipo']
        longitud_m = sector_actual.get('longitud_m', 100.0)

        factor_long = longitud_m / LONGITUD_REF_SECTOR
        factor_sector = FACTOR_DESGASTE_SECTOR.get(tipo_sector, 1.0)
        drs_disponible = bool(sector_actual.get('drs', False)) and (self.gap_segundos <= 1.0)
        aire_sucio = (tipo_sector == "CURVA") and (self.gap_segundos <= 1.2)

        # =========================================
        # 1. FÍSICA DEL AGENTE (TU AUTO)
        # =========================================
        recompensa_extra = 0
        self.ultimo_intento_fallido = False

        if accion == 0: # OVERTAKE
            if self.gap_segundos > 0.8:
                prob_efectiva = 0.0
            else:
                prob_efectiva = min(1.0, prob_adelantar + (0.10 if drs_disponible else 0.0))
            if random.random() > prob_efectiva:
                factor_velocidad = 0.90
                gasto_bateria = 15.0
                gasto_goma = 1.5
                recompensa_extra = -100
                self.ultimo_intento_fallido = True
            else:
                factor_velocidad = 1.05
                gasto_bateria = 15.0
                gasto_goma = 0.8 + (0.2 * factor_long * factor_sector)

            if drs_disponible:
                factor_velocidad += 0.025
            if aire_sucio:
                factor_velocidad -= 0.015
                gasto_goma *= 1.20
            if self.agent.bateria <= 5:
                factor_velocidad = 0.95

            factor_vel_final = factor_velocidad - _calcular_penalizacion_goma(self.agent.neumaticos)
            vel_agente = limite_fisico * self.agent.rendimiento * factor_vel_final
        else:
            vel_agente, gasto_bateria, gasto_goma = self._velocidad_y_consumos(
                self.agent, accion, limite_fisico, factor_long, factor_sector,
                drs_disponible, aire_sucio
            )

        if self.agent.bateria <= 5 and accion < 2:
            recompensa_extra -= 10

        # =========================================
        # 2. FÍSICA DEL RIVAL (CON PERFIL Y RECURSOS)
        # =========================================
        accion_rival = self._elegir_accion_rival(tipo_sector)
        vel_rival, gasto_bat_rival, gasto_goma_rival = self._velocidad_y_consumos(
            self.rival, accion_rival, limite_fisico, factor_long, factor_sector
        )

        # Señal observable del ritmo del rival (sin exponer su % de goma o batería)
        ratio_ritmo = vel_rival / (limite_fisico * self.rival.rendimiento)
        if ratio_ritmo < 0.97:
            self.ritmo_rival = 0 # Cayendo / Lento
        elif ratio_ritmo <= 1.005:
            self.ritmo_rival = 1 # Normal
        else:
            self.ritmo_rival = 2 # Defendiendo / Rápido

        # =========================================
        # 3. SEGURIDAD Y CÁLCULOS
        # =========================================
        # Safety Check: Salida de pista en curvas
        if vel_agente > limite_fisico * 1.15:
            self.game_over = True
            return self._obtener_estado(), -500, True, "CRASH"

        # Cálculo de Tiempo (en km usando la longitud real del sector)
        dist = longitud_m / 1000.0
        t_agente = dist / (max(vel_agente, 10) / 3600)
        t_rival = dist / (max(vel_rival, 10) / 3600)

        delta = t_rival - t_agente # Positivo = Recortaste tiempo
        self.tiempo_episodio += t_agente
        self.ultimo_delta = delta
        self.gap_segundos -= delta

        # Actualizar recursos (con límites 0-100)
        self.agent.bateria = np.clip(self.agent.bateria - gasto_bateria, 0, 100)
        self.agent.neumaticos = np.clip(self.agent.neumaticos - gasto_goma, 0, 100)
        self.rival.bateria = np.clip(self.rival.bateria - gasto_bat_rival, 0, 100)
        self.rival.neumaticos = np.clip(self.rival.neumaticos - gasto_goma_rival, 0, 100)

        # =========================================
        # 4. RECOMPENSAS
        # =========================================
        recompensa = (delta * 20) + recompensa_extra

        # ADELANTAMIENTO
        if self.gap_segundos <= 0:
            return self._obtener_estado(), 1000, True, "OVERTAKE"

        # PERDIDA DE RASTRO
        if self.gap_segundos > 2.5:
            recompensa -= 5

        # AVANCE
        self.sector_index += 1
        if self.sector_index >= len(self.track):
            self.sector_index = 0
            self.vuelta += 1
            if self.vuelta > 8: # Límite de vueltas para no eternizar
                self.game_over = True

        return self._obtener_estado(), recompensa, self.game_over, "RACE"

    def _obtener_estado(self):
        """
        Espacio de estados observable (630,000 estados):
        Retorna: (gap, bat, goma_mia, ritmo_rival, sector, delta)
        """
        # 1. GAP (25 Niveles)
        g = self.gap_segundos
        if g < 0: estado_gap = 0
        elif g >= 2.5: estado_gap = 24
        elif g >= 1.5: estado_gap = 20 + int((g - 1.5) / 0.25)
        else: estado_gap = int(g / 0.075)

        # 2. BATERÍA (20 Niveles) - Cada 5%
        estado_bat = min(int(self.agent.bateria / 5), 19)

        # 3. MIS NEUMÁTICOS (20 Niveles) - Cada 5%
        estado_goma = min(int(self.agent.neumaticos / 5), 19)

        # 4. RITMO RIVAL OBSERVABLE (3 Niveles: 0=Lento, 1=Normal, 2=Defendiendo)
        estado_ritmo_rival = self.ritmo_rival

        # 5. SECTOR (3 Niveles)
        tipo = self.track[self.sector_index]['tipo']
        if tipo == 'RECTA': estado_sector = 0
        elif tipo == 'CURVA': estado_sector = 1
        else: estado_sector = 2

        # 6. DELTA RENDIMIENTO (7 Niveles)
        diff = self.agent.rendimiento - self.rival.rendimiento
        if diff < -0.05:   estado_delta = 0 # Muy Inferior
        elif diff < -0.03: estado_delta = 1
        elif diff < -0.01: estado_delta = 2
        elif diff > 0.05:  estado_delta = 6 # Muy Superior
        elif diff > 0.03:  estado_delta = 5
        elif diff > 0.01:  estado_delta = 4
        else:              estado_delta = 3 # Parejo

        return (estado_gap, estado_bat, estado_goma, estado_ritmo_rival, estado_sector, estado_delta)
