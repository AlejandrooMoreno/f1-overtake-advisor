import fastf1
import numpy as np
import os

# 1. Configuración de Cache (Obligatorio para que FastF1 vaya rápido)
# Crea una carpeta llamada 'cache' en el mismo lugar que este script
if not os.path.exists('cache'):
    os.makedirs('cache')
fastf1.Cache.enable_cache('cache') 

def generar_mapa_circuito(year, gp, driver, n_sectores=100):
    print(f"--- Descargando datos de {gp} {year} para {driver} ---")
    
    # Cargamos la sesión de Clasificación (Q) porque es donde van más rápido
    session = fastf1.get_session(year, gp, 'Q')
    session.load()
    
    # Seleccionamos la vuelta más rápida del piloto
    lap = session.laps.pick_drivers(driver).pick_fastest()
    telemetry = lap.get_telemetry()
    
    # Datos totales de la vuelta
    distancia_total = telemetry['Distance'].max()
    longitud_sector = distancia_total / n_sectores
    
    mapa_circuito = []

    print(f"Analizando vuelta de {distancia_total:.2f}m en {n_sectores} sectores (~{longitud_sector:.1f}m c/u)...")
    
    for i in range(n_sectores):
        # Definir inicio y fin del sector en metros
        inicio = i * longitud_sector
        fin = (i + 1) * longitud_sector
        
        # Filtrar los datos de telemetría que caen DENTRO de este sector
        mask = (telemetry['Distance'] >= inicio) & (telemetry['Distance'] < fin)
        datos_sector = telemetry.loc[mask]
        
        if datos_sector.empty:
            continue

        # --- ANÁLISIS FÍSICO DEL SECTOR ---
        
        # 1. Velocidades del tramo (promedio para tiempos de vuelta, mín/máx como referencia)
        avg_speed = datos_sector['Speed'].mean()
        min_speed = datos_sector['Speed'].min()
        max_speed = datos_sector['Speed'].max()
        
        # 2. Promedios para determinar el TIPO de sector
        avg_throttle = datos_sector['Throttle'].mean()
        avg_brake = datos_sector['Brake'].mean()
        
        # Lógica de Clasificación (Heurística ajustada)
        if avg_brake > 0.25 or (avg_brake > 0.10 and avg_throttle < 50):
            tipo_sector = "FRENADA"
            dificultad = 0.8 # Buen lugar para intentar un 'dive bomb'
        elif avg_throttle > 80 and avg_brake < 0.05:
            tipo_sector = "RECTA"
            dificultad = 1.0 # Ancho y rápido
        else:
            tipo_sector = "CURVA"
            dificultad = 0.2 # Difícil pasar en curva
            
        # 3. Detección de DRS (Si el DRS está activado en alguna parte del sector)
        # FastF1: DRS column codes (10, 12, 14 mean active usually)
        # Simplificación: Si DRS > 8, está abierto.
        drs_active = datos_sector['DRS'].max() > 8 
        
        # Crear el diccionario (Objeto) del sector
        sector_info = {
            "id": i,
            "distancia_inicio": int(inicio),
            "longitud_m": round(float(longitud_sector), 2),
            "tipo": tipo_sector,
            "avg_speed_kmh": int(round(avg_speed)),
            "min_speed_kmh": int(round(min_speed)),
            "max_speed_kmh": int(round(max_speed)),
            "drs": bool(drs_active),
            "prob_adelantar": dificultad
        }
        
        mapa_circuito.append(sector_info)

    return mapa_circuito

# --- PRUEBA DEL SCRIPT ---
if __name__ == "__main__":
    # Usamos la pole de piastri en 2025 como referencia
    mapa = generar_mapa_circuito(2025, 'Bahrain', 'PIA', n_sectores=100)
    
    print("\n--- MAPA GENERADO EXITOSAMENTE ---")
    print(f"{'SEC':<4} {'DIST':<6} {'TIPO':<10} {'VEL_AVG':<9} {'VEL_MIN':<9} {'VEL_MAX':<9} {'DRS':<5} {'ADELANTAR'}")
    print("-" * 70)
    
    for s in mapa:
        drs_mark = "SI" if s['drs'] else ""
        print(f"{s['id']:<4} {s['distancia_inicio']:<6} {s['tipo']:<10} {s['avg_speed_kmh']:<9} {s['min_speed_kmh']:<9} {s['max_speed_kmh']:<9} {drs_mark:<5} {s['prob_adelantar']}")

    # Opcional: Guardar esto en un archivo JSON para usarlo luego
    import json
    with open('mapa_bahrain.json', 'w') as f:
        json.dump(mapa, f, indent=4)
    print("\nMapa guardado en 'mapa_bahrain.json'")