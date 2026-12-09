import json
import os
import fastf1
import numpy as np
import pandas as pd

# 1. Configuración de Cache (Obligatorio para que FastF1 vaya rápido)
# Crea una carpeta llamada 'cache' en el mismo lugar que este script
if not os.path.exists('cache'):
    os.makedirs('cache')
fastf1.Cache.enable_cache('cache')

PROBABILIDAD_ADELANTAR = {
    "RECTA": 1.0,    # Ancho y rápido
    "FRENADA": 0.8,  # Buen lugar para intentar un 'dive bomb'
    "CURVA": 0.2,    # Difícil pasar en curva
}

# Puntos finales del Campeonato de Constructores F1 2025
CONSTRUCTORES_2025 = {
    "McLaren": 833,
    "Mercedes": 469,
    "Red Bull Racing": 451,
    "Ferrari": 398,
    "Williams": 137,
    "Racing Bulls": 92,
    "Aston Martin": 89,
    "Haas F1 Team": 79,
    "Kick Sauber": 70,
    "Alpine": 22,
}


def _clasificar_metros(throttle_1m, brake_1m, drs_1m):
    """Clasifica cada metro de la pista como (tipo, drs)."""
    etiquetas = []
    for throttle, brake, drs in zip(throttle_1m, brake_1m, drs_1m):
        if brake:
            tipo = "FRENADA"
        elif throttle > 80:
            tipo = "RECTA"
        else:
            tipo = "CURVA"
        etiquetas.append((tipo, bool(drs)))
    return etiquetas


def _agrupar_tramos(etiquetas):
    """Agrupa metros consecutivos con la misma etiqueta (tipo, drs) en [inicio, fin, etiqueta]."""
    if not etiquetas:
        return []

    tramos = []
    inicio = 0
    etiqueta_actual = etiquetas[0]

    for i in range(1, len(etiquetas)):
        if etiquetas[i] != etiqueta_actual:
            tramos.append([inicio, i, etiqueta_actual])
            inicio = i
            etiqueta_actual = etiquetas[i]

    tramos.append([inicio, len(etiquetas), etiqueta_actual])
    return tramos


def _fusionar_consecutivos(tramos):
    """Une tramos adyacentes que hayan quedado con el mismo etiqueta (tipo, drs)."""
    if not tramos:
        return []

    resultado = [tramos[0][:]]
    for inicio, fin, etiqueta in tramos[1:]:
        if etiqueta == resultado[-1][2]:
            resultado[-1][1] = fin
        else:
            resultado.append([inicio, fin, etiqueta])
    return resultado


def _suavizar_tramos(tramos, min_longitud):
    """Fusiona tramos más cortos que min_longitud con su vecino más largo."""
    tramos = [t[:] for t in tramos]
    while len(tramos) > 1:
        longitudes = [fin - inicio for inicio, fin, _ in tramos]
        idx_min = int(np.argmin(longitudes))
        if longitudes[idx_min] >= min_longitud:
            break

        inicio, fin, _ = tramos[idx_min]
        if idx_min == 0:
            tramos[1][0] = inicio
        elif idx_min == len(tramos) - 1:
            tramos[-2][1] = fin
        else:
            len_izq = tramos[idx_min - 1][1] - tramos[idx_min - 1][0]
            len_der = tramos[idx_min + 1][1] - tramos[idx_min + 1][0]
            if len_izq >= len_der:
                tramos[idx_min - 1][1] = fin
            else:
                tramos[idx_min + 1][0] = inicio

        tramos.pop(idx_min)
        tramos = _fusionar_consecutivos(tramos)

    return tramos


def _construir_mapa_desde_sesion(session, driver, min_longitud_sector=30):
    """Construye la lista de sectores semánticos a partir de una sesión ya cargada."""
    lap = session.laps.pick_drivers(driver).pick_fastest()
    telemetry = lap.get_telemetry().sort_values('Distance').drop_duplicates(subset='Distance')

    dist_old = telemetry['Distance'].to_numpy()
    distancia_total = int(np.floor(dist_old[-1]))
    dist_1m = np.arange(0, distancia_total, 1)

    speed_1m = np.interp(dist_1m, dist_old, telemetry['Speed'].to_numpy())
    throttle_1m = np.interp(dist_1m, dist_old, telemetry['Throttle'].to_numpy())
    brake_1m = np.interp(dist_1m, dist_old, telemetry['Brake'].astype(float).to_numpy()) >= 0.5
    drs_1m = np.interp(dist_1m, dist_old, (telemetry['DRS'] > 8).astype(float).to_numpy()) >= 0.5

    etiquetas_1m = _clasificar_metros(throttle_1m, brake_1m, drs_1m)
    tramos = _suavizar_tramos(_agrupar_tramos(etiquetas_1m), min_longitud_sector)

    print(
        f"Analizando vuelta de {distancia_total}m en {len(tramos)} sectores semánticos "
        f"(mín. {min_longitud_sector}m)..."
    )

    mapa_circuito = []
    for idx, (inicio, fin, (tipo_sector, drs_active)) in enumerate(tramos):
        vel_tramo = speed_1m[inicio:fin]

        sector_info = {
            "id": idx,
            "distancia_inicio": int(inicio),
            "longitud_m": int(fin - inicio),
            "tipo": tipo_sector,
            "avg_speed_kmh": int(round(float(np.mean(vel_tramo)))),
            "min_speed_kmh": int(round(float(np.min(vel_tramo)))),
            "max_speed_kmh": int(round(float(np.max(vel_tramo)))),
            "drs": drs_active,
            "prob_adelantar": PROBABILIDAD_ADELANTAR[tipo_sector],
        }
        mapa_circuito.append(sector_info)

    return mapa_circuito


def calcular_escuderias_sesion(session, puntos_constructores=None):
    """
    Calcula el rendimiento de las escuderías combinando Qualy y Constructores.
    - Seco:   85% Qualy + 15% Constructores
    - Lluvia: 60% Qualy + 40% Constructores
    """
    if puntos_constructores is None:
        puntos_constructores = CONSTRUCTORES_2025

    lluvia = False
    if hasattr(session, 'weather_data') and 'Rainfall' in session.weather_data:
        lluvia = bool(session.weather_data['Rainfall'].any())

    peso_qualy = 0.60 if lluvia else 0.85
    peso_constructores = 1.0 - peso_qualy

    pole_lap = session.laps.pick_fastest()
    tiempo_pole = pole_lap['LapTime'].total_seconds()
    max_pts = max(puntos_constructores.values())

    equipos_sesion = sorted(session.laps['Team'].dropna().unique())
    escuderias = []

    for equipo in equipos_sesion:
        pts = puntos_constructores.get(equipo, 0)
        rend_constructores = 0.975 + 0.025 * (pts / max_pts)

        fastest_team = session.laps.pick_teams(equipo).pick_fastest()
        if fastest_team is not None and pd.notna(fastest_team['LapTime']):
            tiempo_qualy = fastest_team['LapTime'].total_seconds()
            rend_qualy = max(0.94, min(1.0, tiempo_pole / tiempo_qualy))
        else:
            tiempo_qualy = None
            rend_qualy = rend_constructores

        rendimiento = round(peso_qualy * rend_qualy + peso_constructores * rend_constructores, 4)

        escuderias.append({
            "nombre": equipo,
            "tiempo_qualy_s": round(tiempo_qualy, 3) if tiempo_qualy is not None else None,
            "puntos_constructores": int(pts),
            "rendimiento_qualy": round(rend_qualy, 4),
            "rendimiento_constructores": round(rend_constructores, 4),
            "rendimiento": rendimiento,
        })

    escuderias.sort(key=lambda e: e['rendimiento'], reverse=True)
    return {
        "lluvia_qualy": lluvia,
        "peso_qualy": peso_qualy,
        "peso_constructores": peso_constructores,
        "escuderias": escuderias,
    }


def generar_mapa_circuito(year, gp, driver, min_longitud_sector=30, incluir_escuderias=False):
    print(f"--- Descargando datos de {gp} {year} para {driver} ---")

    # Cargamos la sesión de Clasificación (Q) porque es donde van más rápido
    session = fastf1.get_session(year, gp, 'Q')
    session.load()

    mapa_circuito = _construir_mapa_desde_sesion(session, driver, min_longitud_sector)
    if not incluir_escuderias:
        return mapa_circuito

    datos_escuderias = calcular_escuderias_sesion(session)
    datos_escuderias["gp"] = gp
    datos_escuderias["year"] = year
    return mapa_circuito, datos_escuderias


# --- PRUEBA DEL SCRIPT ---
if __name__ == "__main__":
    # Usamos la pole de piastri en 2025 como referencia
    mapa, datos_escuderias = generar_mapa_circuito(
        2025, 'Bahrain', 'PIA', min_longitud_sector=30, incluir_escuderias=True
    )

    print("\n--- MAPA GENERADO EXITOSAMENTE ---")
    print(f"{'SEC':<4} {'DIST':<6} {'LONG':<6} {'TIPO':<10} {'VEL_AVG':<9} {'VEL_MIN':<9} {'VEL_MAX':<9} {'DRS':<5} {'ADELANTAR'}")
    print("-" * 78)

    for s in mapa:
        drs_mark = "SI" if s['drs'] else ""
        print(
            f"{s['id']:<4} {s['distancia_inicio']:<6} {s['longitud_m']:<6} {s['tipo']:<10} "
            f"{s['avg_speed_kmh']:<9} {s['min_speed_kmh']:<9} {s['max_speed_kmh']:<9} "
            f"{drs_mark:<5} {s['prob_adelantar']}"
        )

    longitud_cubierta = sum(s['longitud_m'] for s in mapa)
    print(f"\nSectores totales: {len(mapa)} | Distancia cubierta: {longitud_cubierta}m")

    with open('mapa_bahrain.json', 'w') as f:
        json.dump(mapa, f, indent=4)
    print("Mapa guardado en 'mapa_bahrain.json'")

    print(
        f"\n--- ESCUDERÍAS ({'LLUVIA' if datos_escuderias['lluvia_qualy'] else 'SECO'}: "
        f"{int(datos_escuderias['peso_qualy']*100)}% Q / "
        f"{int(datos_escuderias['peso_constructores']*100)}% C) ---"
    )
    print(f"{'ESCUDERÍA':<18} {'QUALY(s)':<10} {'PTS':<5} {'REND_Q':<8} {'REND_C':<8} {'FINAL'}")
    print("-" * 62)
    for e in datos_escuderias['escuderias']:
        q_str = f"{e['tiempo_qualy_s']:.3f}" if e['tiempo_qualy_s'] is not None else "N/A"
        print(
            f"{e['nombre']:<18} {q_str:<10} {e['puntos_constructores']:<5} "
            f"{e['rendimiento_qualy']:<8.4f} {e['rendimiento_constructores']:<8.4f} {e['rendimiento']:.4f}"
        )

    with open('escuderias_bahrain.json', 'w') as f:
        json.dump(datos_escuderias, f, indent=4)
    print("\nEscuderías guardadas en 'escuderias_bahrain.json'")
