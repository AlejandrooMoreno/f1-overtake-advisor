import json
import os
import fastf1
import numpy as np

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


def _clasificar_metros(throttle_1m, brake_1m):
    """Clasifica cada metro de la pista en FRENADA, RECTA o CURVA."""
    tipos = []
    for throttle, brake in zip(throttle_1m, brake_1m):
        if brake:
            tipos.append("FRENADA")
        elif throttle > 80:
            tipos.append("RECTA")
        else:
            tipos.append("CURVA")
    return tipos


def _agrupar_tramos(tipos):
    """Agrupa metros consecutivos del mismo tipo en tramos [inicio, fin, tipo]."""
    if not tipos:
        return []

    tramos = []
    inicio = 0
    tipo_actual = tipos[0]

    for i in range(1, len(tipos)):
        if tipos[i] != tipo_actual:
            tramos.append([inicio, i, tipo_actual])
            inicio = i
            tipo_actual = tipos[i]

    tramos.append([inicio, len(tipos), tipo_actual])
    return tramos


def _fusionar_consecutivos(tramos):
    """Une tramos adyacentes que hayan quedado con el mismo tipo."""
    if not tramos:
        return []

    resultado = [tramos[0][:]]
    for inicio, fin, tipo in tramos[1:]:
        if tipo == resultado[-1][2]:
            resultado[-1][1] = fin
        else:
            resultado.append([inicio, fin, tipo])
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


def generar_mapa_circuito(year, gp, driver, min_longitud_sector=30):
    print(f"--- Descargando datos de {gp} {year} para {driver} ---")

    # Cargamos la sesión de Clasificación (Q) porque es donde van más rápido
    session = fastf1.get_session(year, gp, 'Q')
    session.load()

    # Seleccionamos la vuelta más rápida del piloto
    lap = session.laps.pick_drivers(driver).pick_fastest()
    telemetry = lap.get_telemetry().sort_values('Distance').drop_duplicates(subset='Distance')

    dist_old = telemetry['Distance'].to_numpy()
    distancia_total = int(np.floor(dist_old[-1]))
    dist_1m = np.arange(0, distancia_total, 1)

    # Remuestreo uniforme cada 1 metro
    speed_1m = np.interp(dist_1m, dist_old, telemetry['Speed'].to_numpy())
    throttle_1m = np.interp(dist_1m, dist_old, telemetry['Throttle'].to_numpy())
    brake_1m = np.interp(dist_1m, dist_old, telemetry['Brake'].astype(float).to_numpy()) >= 0.5
    drs_1m = np.interp(dist_1m, dist_old, (telemetry['DRS'] > 8).astype(float).to_numpy()) >= 0.5

    tipos_1m = _clasificar_metros(throttle_1m, brake_1m)
    tramos = _suavizar_tramos(_agrupar_tramos(tipos_1m), min_longitud_sector)

    print(
        f"Analizando vuelta de {distancia_total}m en {len(tramos)} sectores semánticos "
        f"(mín. {min_longitud_sector}m)..."
    )

    mapa_circuito = []
    for idx, (inicio, fin, tipo_sector) in enumerate(tramos):
        vel_tramo = speed_1m[inicio:fin]
        drs_active = bool(np.any(drs_1m[inicio:fin]))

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


# --- PRUEBA DEL SCRIPT ---
if __name__ == "__main__":
    # Usamos la pole de piastri en 2025 como referencia
    mapa = generar_mapa_circuito(2025, 'Bahrain', 'PIA', min_longitud_sector=30)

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
