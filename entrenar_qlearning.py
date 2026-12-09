import csv
import json
import random
import time
from agente_heuristico import AgenteHeuristico
from agente_qlearning import AgenteQLearning
from evaluar_modelo import generar_reporte_completo
from simulador_f1 import Auto, F1Env, cargar_escuderias


def _crear_duelo(escuderias, emparejamiento="mixto"):
    """Crea un par (auto_agente, auto_rival) según el modo de emparejamiento."""
    if emparejamiento == "iguales":
        return Auto("Agente", 1.0), Auto("Rival", 1.0)
    if emparejamiento == "amplio":
        # Cubre los 7 niveles de estado_delta (-0.06 a +0.06)
        r_rival = random.uniform(0.96, 1.00)
        delta = random.uniform(-0.06, 0.06)
        r_agente = max(0.92, min(1.04, r_rival + delta))
        return Auto("Agente", r_agente), Auto("Rival", r_rival)
    if emparejamiento == "mixto" and random.random() < 0.4:
        return Auto("Agente", 1.0), Auto("Rival", 1.0)

    a1, a2 = random.sample(escuderias, 2)
    return Auto(a1.nombre, a1.rendimiento), Auto(a2.nombre, a2.rendimiento)


def _reset_exploring_starts(env, n_sectores):
    """
    Exploring Starts: inicializa el episodio en un estado aleatorio cubriendo
    todos los niveles de gap, batería, gomas y sectores para visitar los 630,000 estados.
    """
    return env.reset(
        bat_agente=random.uniform(0.0, 100.0),
        goma_agente=random.uniform(0.0, 100.0),
        bat_rival=random.uniform(0.0, 100.0),
        goma_rival=random.uniform(0.0, 100.0),
        gap_inicial=random.uniform(0.05, 2.60),
        sector_inicial=random.randrange(n_sectores),
    )


def evaluar_modelo(agente, mapa, escuderias, n_episodios=100, emparejamiento="reales", gap_inicial=None):
    """
    Evalúa un agente en modo greedy y calcula las métricas del anteproyecto:
    - tasa_exito_pct (%)
    - tasa_choque_pct (%)
    - recompensa_promedio
    - tiempo_prom_overtake_s (segundos simulados en adelantamientos exitosos)
    - tiempo_prom_perdido_fallo_s (segundos perdidos por cada intento fallido)
    """
    exitos = 0
    choques = 0
    recompensa_total = 0.0
    tiempos_overtake = []
    tiempos_perdidos_fallos = []

    for _ in range(n_episodios):
        auto_a, auto_r = _crear_duelo(escuderias, emparejamiento=emparejamiento)
        env = F1Env(mapa, auto_a, auto_r)
        estado = env.reset(gap_inicial=gap_inicial)
        recompensa_ep = 0.0

        while True:
            if isinstance(agente, AgenteQLearning):
                accion = agente.elegir_accion(estado, greedy=True)
            else:
                accion = agente.elegir_accion(estado)

            estado, recompensa, done, info = env.step(accion)
            recompensa_ep += recompensa

            if env.ultimo_intento_fallido:
                tiempos_perdidos_fallos.append(max(0.0, -env.ultimo_delta))

            if done:
                if info == "OVERTAKE":
                    exitos += 1
                    tiempos_overtake.append(env.tiempo_episodio)
                elif info == "CRASH":
                    choques += 1
                break

        recompensa_total += recompensa_ep

    t_ovt = sum(tiempos_overtake) / len(tiempos_overtake) if tiempos_overtake else 0.0
    t_fallo = (
        sum(tiempos_perdidos_fallos) / len(tiempos_perdidos_fallos)
        if tiempos_perdidos_fallos
        else 0.0
    )

    return {
        "tasa_exito_pct": round((exitos / n_episodios) * 100, 2),
        "tasa_choque_pct": round((choques / n_episodios) * 100, 2),
        "recompensa_promedio": round(float(recompensa_total / n_episodios), 2),
        "tiempo_prom_overtake_s": round(float(t_ovt), 2),
        "tiempo_prom_perdido_fallo_s": round(float(t_fallo), 3),
    }


def _guardar_csv(historial, ruta_csv):
    if not historial:
        return
    with open(ruta_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(historial[0].keys()))
        writer.writeheader()
        writer.writerows(historial)


def entrenar(
    n_episodios=4_000_000,
    eval_cada=25000,
    n_eval=100,
    guardar_cada=100000,
    prob_exploring_start_ini=0.75,
    prob_exploring_start_fin=0.25,
    ruta_modelo="modelo_qlearning.pkl",
    ruta_mejor_modelo="mejor_modelo_qlearning.pkl",
    ruta_csv="metricas_entrenamiento.csv",
):
    with open("mapa_bahrain.json", "r", encoding="utf-8") as f:
        mapa = json.load(f)
    escuderias = list(cargar_escuderias("escuderias_bahrain.json").values())
    n_sectores = len(mapa)

    # Decaimiento de epsilon (1.0 -> 0.05 al 70%) y de alpha (0.15 -> 0.02 al 85%)
    pasos_eps = max(1, int(n_episodios * 0.70))
    epsilon_decay = (0.05 / 1.0) ** (1.0 / pasos_eps)

    alpha_ini, alpha_min = 0.15, 0.02
    pasos_alpha = max(1, int(n_episodios * 0.85))
    alpha_decay = (alpha_min / alpha_ini) ** (1.0 / pasos_alpha)

    agente = AgenteQLearning(
        alpha=alpha_ini,
        gamma=0.996,
        epsilon=1.0,
        epsilon_min=0.05,
        epsilon_decay=epsilon_decay,
    )

    historial = []
    mejor_score = -float("inf")
    inicio_t = time.time()

    print(
        f"--- Entrenando Q-Learning ({n_episodios:,} episodios, "
        f"Exploring Starts {int(prob_exploring_start_ini*100)}%->{int(prob_exploring_start_fin*100)}%, "
        f"eval {n_eval} cada {eval_cada:,}) ---"
    )
    print(
        f"{'EP':<9} {'EPS':<6} {'ALPHA':<6} {'ESTADOS':<9} {'ÉXITO(%)':<9} {'CRASH(%)':<9} "
        f"{'RECOMP':<10} {'T_OVT(s)':<9} {'T_FALLO(s)'}"
    )
    print("-" * 88)

    for ep in range(1, n_episodios + 1):
        progreso = ep / n_episodios
        prob_es = prob_exploring_start_ini + (
            prob_exploring_start_fin - prob_exploring_start_ini
        ) * progreso

        # 50% duelos reales/iguales y 50% delta amplio para cubrir los 7 niveles de delta
        modo_duelo = "amplio" if random.random() < 0.5 else "mixto"
        auto_a, auto_r = _crear_duelo(escuderias, emparejamiento=modo_duelo)
        env = F1Env(mapa, auto_a, auto_r)

        if random.random() < prob_es:
            estado = _reset_exploring_starts(env, n_sectores)
        else:
            gap_ep = 2.0 if random.random() < 0.20 else None
            estado = env.reset(gap_inicial=gap_ep)

        while True:
            accion = agente.elegir_accion(estado, greedy=False)
            sig_estado, recompensa, done, _ = env.step(accion)
            agente.aprender(estado, accion, recompensa, sig_estado, done)
            estado = sig_estado
            if done:
                break

        agente.decair_epsilon()
        agente.alpha = max(alpha_min, agente.alpha * alpha_decay)

        if ep % eval_cada == 0:
            m = evaluar_modelo(agente, mapa, escuderias, n_episodios=n_eval, emparejamiento="reales")
            fila = {
                "episodio": ep,
                "epsilon": round(agente.epsilon, 4),
                "alpha": round(agente.alpha, 4),
                "estados_visitados": len(agente.q_table),
                **m,
            }
            historial.append(fila)
            print(
                f"{ep:<9} {fila['epsilon']:<6.3f} {fila['alpha']:<6.3f} {fila['estados_visitados']:<9} "
                f"{fila['tasa_exito_pct']:<9.2f} {fila['tasa_choque_pct']:<9.2f} "
                f"{fila['recompensa_promedio']:<10.2f} {fila['tiempo_prom_overtake_s']:<9.2f} "
                f"{fila['tiempo_prom_perdido_fallo_s']:.3f}"
            )

            # Guardar el mejor modelo una vez que epsilon ya bajó (< 0.15)
            if agente.epsilon <= 0.15 and fila["recompensa_promedio"] > mejor_score:
                mejor_score = fila["recompensa_promedio"]
                agente.guardar(ruta_mejor_modelo)

        if ep % guardar_cada == 0:
            agente.guardar(ruta_modelo)
            _guardar_csv(historial, ruta_csv)

    agente.guardar(ruta_modelo)
    _guardar_csv(historial, ruta_csv)

    print(f"\nEntrenamiento finalizado en {time.time() - inicio_t:.1f}s")
    print(f"Modelo guardado en '{ruta_modelo}' | Métricas en '{ruta_csv}'")

    # Comparativa final contra el Agente Heurístico (200 episodios)
    heuristico = AgenteHeuristico()
    print("\n=== Comparativa Final (200 episodios en Bahrain 2025) ===")
    for nombre_esc, modo, gap in [
        ("Autos iguales (1.0 vs 1.0)", "iguales", None),
        ("Escuderías 2025 aleatorias", "reales", None),
        ("Gap inicial 2.0s (1.0 vs 1.0)", "iguales", 2.0),
    ]:
        m_h = evaluar_modelo(heuristico, mapa, escuderias, 200, modo, gap)
        m_q = evaluar_modelo(agente, mapa, escuderias, 200, modo, gap)
        print(f"\n[{nombre_esc}]")
        print(f"  Heurístico -> {m_h}")
        print(f"  Q-Learning -> {m_q}")

    generar_reporte_completo(agente, episodios_por_cruce=20, episodios_1c1=200)


if __name__ == "__main__":
    entrenar(n_episodios=4_000_000, eval_cada=25000, n_eval=100)
