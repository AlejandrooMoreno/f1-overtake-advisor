import json
import random
from simulador_f1 import Auto, F1Env, cargar_escuderias


class AgenteHeuristico:
    """
    Agente baseline basado en reglas fijas.
    Utiliza únicamente el estado observable:
    (estado_gap, estado_bat, estado_goma, estado_ritmo_rival, estado_sector, estado_delta)
    """

    def elegir_accion(self, estado):
        gap, bat, goma, ritmo_rival, sector, _ = estado

        # 1. OVERTAKE: muy cerca en recta (0) o frenada (2) con batería suficiente (>= 15%)
        if bat >= 3 and sector in (0, 2):
            if gap <= 5:
                return 0
            if sector == 0 and ritmo_rival == 0 and gap <= 7:
                return 0

        # 2. COOL TIRES: proteger gomas en curva si cayeron bajo 40% (nivel < 8)
        if goma < 8 and sector == 1 and gap > 5:
            return 4

        # 3. LIFT & COAST: evitar corte eléctrico cuando batería < 15% (nivel < 3)
        if bat < 3:
            return 3

        # 4. PUSH: aprovechar recta/DRS si estamos a < 1.05s o si el rival está cayendo
        if bat >= 4:
            if sector == 0 and gap <= 13:
                return 1
            if ritmo_rival == 0 and gap <= 15:
                return 1

        # 5. MAINTAIN: ritmo equilibrado por defecto
        return 2


def evaluar_heuristico(n_episodios=200, emparejamientos_reales=True, gap_inicial=None):
    with open("mapa_bahrain.json", "r", encoding="utf-8") as f:
        mapa = json.load(f)

    escuderias = list(cargar_escuderias("escuderias_bahrain.json").values())
    agente = AgenteHeuristico()

    exitos = 0
    choques = 0
    recompensa_total = 0.0
    pasos_exito = []

    for _ in range(n_episodios):
        if emparejamientos_reales:
            a1, a2 = random.sample(escuderias, 2)
            auto_agente = Auto(a1.nombre, a1.rendimiento)
            auto_rival = Auto(a2.nombre, a2.rendimiento)
        else:
            auto_agente = Auto("Agente", 1.0)
            auto_rival = Auto("Rival", 1.0)

        env = F1Env(mapa, auto_agente, auto_rival)
        estado = env.reset(gap_inicial=gap_inicial)
        recompensa_ep = 0.0
        pasos = 0

        while True:
            accion = agente.elegir_accion(estado)
            estado, recompensa, done, info = env.step(accion)
            recompensa_ep += recompensa
            pasos += 1
            if done:
                if info == "OVERTAKE":
                    exitos += 1
                    pasos_exito.append(pasos)
                elif info == "CRASH":
                    choques += 1
                break

        recompensa_total += recompensa_ep

    tasa_exito = (exitos / n_episodios) * 100
    tasa_choque = (choques / n_episodios) * 100
    recompensa_prom = recompensa_total / n_episodios
    pasos_prom = sum(pasos_exito) / len(pasos_exito) if pasos_exito else 0.0

    return {
        "episodios": n_episodios,
        "tasa_exito_pct": round(tasa_exito, 2),
        "tasa_choque_pct": round(tasa_choque, 2),
        "recompensa_promedio": round(recompensa_prom, 2),
        "pasos_promedio_overtake": round(pasos_prom, 2),
    }


def evaluar_por_escuderia(episodios_por_cruce=30):
    """Evalúa cada escudería de 2025 como agente frente a todas las demás."""
    with open("mapa_bahrain.json", "r", encoding="utf-8") as f:
        mapa = json.load(f)

    escuderias = list(cargar_escuderias("escuderias_bahrain.json").values())
    agente = AgenteHeuristico()
    resultados = []
    matriz = {}

    for a_agente in escuderias:
        exitos = 0
        total_ep = 0
        recompensa_total = 0.0
        pasos_exito = []
        matriz[a_agente.nombre] = {}

        for a_rival in escuderias:
            exitos_cruce = 0
            for _ in range(episodios_por_cruce):
                env = F1Env(
                    mapa,
                    Auto(a_agente.nombre, a_agente.rendimiento),
                    Auto(a_rival.nombre, a_rival.rendimiento),
                )
                estado = env.reset()
                recompensa_ep = 0.0
                pasos = 0

                while True:
                    accion = agente.elegir_accion(estado)
                    estado, recompensa, done, info = env.step(accion)
                    recompensa_ep += recompensa
                    pasos += 1
                    if done:
                        if info == "OVERTAKE":
                            exitos += 1
                            exitos_cruce += 1
                            pasos_exito.append(pasos)
                        break

                recompensa_total += recompensa_ep
                total_ep += 1

            matriz[a_agente.nombre][a_rival.nombre] = round(
                (exitos_cruce / episodios_por_cruce) * 100, 1
            )

        resultados.append({
            "escuderia": a_agente.nombre,
            "rendimiento": a_agente.rendimiento,
            "episodios": total_ep,
            "tasa_exito_pct": round((exitos / total_ep) * 100, 2),
            "recompensa_promedio": round(float(recompensa_total / total_ep), 2),
            "pasos_promedio_overtake": round(sum(pasos_exito) / len(pasos_exito), 2) if pasos_exito else 0.0,
        })

    return resultados, matriz


def evaluar_desventajas_recursos(n_episodios=200):
    """Evalúa el agente heurístico (autos iguales 1.0 vs 1.0) bajo desventajas de batería y/o goma."""
    with open("mapa_bahrain.json", "r", encoding="utf-8") as f:
        mapa = json.load(f)

    escenarios = [
        ("Sin desventaja (100/100 vs 100/100)", 100, 100, 100, 100),
        ("Menor batería (20/100 vs 90/100)", 20, 100, 90, 100),
        ("Peor goma -20% (100/80 vs 100/100)", 100, 80, 100, 100),
        ("Ambas en desventaja (20/80 vs 90/100)", 20, 80, 90, 100),
    ]

    agente = AgenteHeuristico()
    resultados = []

    for nombre, bat_a, goma_a, bat_r, goma_r in escenarios:
        exitos = 0
        recompensa_total = 0.0
        pasos_exito = []

        for _ in range(n_episodios):
            env = F1Env(mapa, Auto("Agente", 1.0), Auto("Rival", 1.0))
            estado = env.reset(
                bat_agente=bat_a,
                goma_agente=goma_a,
                bat_rival=bat_r,
                goma_rival=goma_r,
            )
            recompensa_ep = 0.0
            pasos = 0

            while True:
                accion = agente.elegir_accion(estado)
                estado, recompensa, done, info = env.step(accion)
                recompensa_ep += recompensa
                pasos += 1
                if done:
                    if info == "OVERTAKE":
                        exitos += 1
                        pasos_exito.append(pasos)
                    break

            recompensa_total += recompensa_ep

        resultados.append({
            "escenario": nombre,
            "tasa_exito_pct": round((exitos / n_episodios) * 100, 2),
            "recompensa_promedio": round(float(recompensa_total / n_episodios), 2),
            "pasos_promedio_overtake": round(sum(pasos_exito) / len(pasos_exito), 2) if pasos_exito else 0.0,
        })

    return resultados


ABREV_EQUIPOS = {
    "McLaren": "MCL",
    "Mercedes": "MER",
    "Ferrari": "FER",
    "Alpine": "ALP",
    "Red Bull Racing": "RBR",
    "Williams": "WIL",
    "Racing Bulls": "RB",
    "Haas F1 Team": "HAS",
    "Aston Martin": "AST",
    "Kick Sauber": "SAU",
}


if __name__ == "__main__":
    random.seed()
    print("=== Evaluación Agente Heurístico (Bahrain 2025) ===")
    print("Autos iguales (1.0 vs 1.0):", evaluar_heuristico(200, emparejamientos_reales=False))
    print("Escuderías 2025 aleatorias:", evaluar_heuristico(200, emparejamientos_reales=True))
    print("Gap inicial 2.0s (1.0 vs 1.0):", evaluar_heuristico(200, emparejamientos_reales=False, gap_inicial=2.0))
    print("Gap inicial 2.0s (Escuderías):", evaluar_heuristico(200, emparejamientos_reales=True, gap_inicial=2.0))

    resumen, matriz = evaluar_por_escuderia(30)

    print("\n=== Resumen por escudería (30 episodios por cruce = 300 por equipo) ===")
    print(f"{'ESCUDERÍA':<18} {'REND':<7} {'ÉXITO(%)':<10} {'RECOMP_PROM':<13} {'PASOS_OVT'}")
    print("-" * 60)
    for r in resumen:
        print(
            f"{r['escuderia']:<18} {r['rendimiento']:<7.4f} {r['tasa_exito_pct']:<10.2f} "
            f"{r['recompensa_promedio']:<13.2f} {r['pasos_promedio_overtake']}"
        )

    nombres = [r["escuderia"] for r in resumen]
    print("\n=== Matriz % de éxito (Fila = Agente, Columna = Rival) ===")
    cabecera = f"{'AGENTE \\ RIVAL':<17} " + " ".join(f"{ABREV_EQUIPOS[n]:>5}" for n in nombres)
    print(cabecera)
    print("-" * len(cabecera))
    for n_ag in nombres:
        fila = f"{n_ag:<17} " + " ".join(f"{matriz[n_ag][n_rv]:5.1f}" for n_rv in nombres)
        print(fila)

    print("\n=== Pruebas con desventaja de batería y/o neumáticos (200 ep c/u, autos 1.0 vs 1.0) ===")
    print(f"{'ESCENARIO':<38} {'ÉXITO(%)':<10} {'RECOMP_PROM':<13} {'PASOS_OVT'}")
    print("-" * 74)
    for r in evaluar_desventajas_recursos(200):
        print(
            f"{r['escenario']:<38} {r['tasa_exito_pct']:<10.2f} "
            f"{r['recompensa_promedio']:<13.2f} {r['pasos_promedio_overtake']}"
        )
