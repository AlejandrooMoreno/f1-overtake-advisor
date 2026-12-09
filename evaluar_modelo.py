import json
import random
from agente_heuristico import ABREV_EQUIPOS, AgenteHeuristico
from agente_qlearning import AgenteQLearning
from simulador_f1 import Auto, F1Env, PERFILES_RIVAL, cargar_escuderias


CONDICIONES_MATRIZ = [
    ("Condición 1: Recursos iguales (100/100 vs 100/100)", 100, 100, 100, 100, None),
    ("Condición 2: Menor batería (20/100 vs 90/100)", 20, 100, 90, 100, None),
    ("Condición 3: Peor neumático -20% (100/80 vs 100/100)", 100, 80, 100, 100, None),
    ("Condición 4: Ambas en desventaja (20/80 vs 90/100)", 20, 80, 90, 100, None),
    ("Condición 5: Gap inicial 2.0s (100/100 vs 100/100)", 100, 100, 100, 100, 2.0),
]


def _correr_episodio(agente, env, **reset_kwargs):
    estado = env.reset(**reset_kwargs)
    recompensa_ep = 0.0
    t_fallos = []

    while True:
        if isinstance(agente, AgenteQLearning):
            accion = agente.elegir_accion(estado, greedy=True)
        else:
            accion = agente.elegir_accion(estado)

        estado, recompensa, done, info = env.step(accion)
        recompensa_ep += recompensa

        if env.ultimo_intento_fallido:
            t_fallos.append(max(0.0, -env.ultimo_delta))

        if done:
            return info, recompensa_ep, env.tiempo_episodio, t_fallos


def evaluar_matriz_condicion(
    agente, mapa, escuderias, episodios_por_cruce=20,
    bat_a=100, goma_a=100, bat_r=100, goma_r=100, gap_inicial=None
):
    """Evalúa matriz 10x10 (% de éxito de cada escudería contra cada rival) bajo una condición."""
    matriz = {}
    for a_ag in escuderias:
        matriz[a_ag.nombre] = {}
        for a_rv in escuderias:
            exitos = 0
            for _ in range(episodios_por_cruce):
                env = F1Env(
                    mapa,
                    Auto(a_ag.nombre, a_ag.rendimiento),
                    Auto(a_rv.nombre, a_rv.rendimiento),
                )
                info, _, _, _ = _correr_episodio(
                    agente, env,
                    bat_agente=bat_a, goma_agente=goma_a,
                    bat_rival=bat_r, goma_rival=goma_r,
                    gap_inicial=gap_inicial,
                )
                if info == "OVERTAKE":
                    exitos += 1
            matriz[a_ag.nombre][a_rv.nombre] = round((exitos / episodios_por_cruce) * 100, 1)
    return matriz


def imprimir_matriz(titulo, matriz, nombres):
    print(f"\n=== {titulo} ===")
    cabecera = f"{'AGENTE \\ RIVAL':<17} " + " ".join(f"{ABREV_EQUIPOS[n]:>5}" for n in nombres)
    print(cabecera)
    print("-" * len(cabecera))
    for n_ag in nombres:
        fila = f"{n_ag:<17} " + " ".join(f"{matriz[n_ag][n_rv]:5.1f}" for n_rv in nombres)
        print(fila)


def evaluar_1c1_escenario(
    agente, mapa, n_episodios=200, perfil_rival=None,
    bat_a=100, goma_a=100, bat_r=100, goma_r=100, gap_inicial=None
):
    """Evalúa un escenario 1v1 con autos iguales (1.0 vs 1.0)."""
    exitos = 0
    choques = 0
    recompensa_total = 0.0
    tiempos_ovt = []
    tiempos_fallo = []

    for _ in range(n_episodios):
        env = F1Env(mapa, Auto("Agente", 1.0), Auto("Rival", 1.0), perfil_rival=perfil_rival)
        info, rec, t_ep, t_f = _correr_episodio(
            agente, env,
            bat_agente=bat_a, goma_agente=goma_a,
            bat_rival=bat_r, goma_rival=goma_r,
            gap_inicial=gap_inicial,
        )
        recompensa_total += rec
        tiempos_fallo.extend(t_f)
        if info == "OVERTAKE":
            exitos += 1
            tiempos_ovt.append(t_ep)
        elif info == "CRASH":
            choques += 1

    return {
        "exito": round((exitos / n_episodios) * 100, 1),
        "crash": round((choques / n_episodios) * 100, 1),
        "recomp": round(float(recompensa_total / n_episodios), 1),
        "t_ovt": round(float(sum(tiempos_ovt) / len(tiempos_ovt)), 1) if tiempos_ovt else 0.0,
        "t_fallo": round(float(sum(tiempos_fallo) / len(tiempos_fallo)), 3) if tiempos_fallo else 0.0,
    }


def _imprimir_tabla_1c1(titulo, filas_datos):
    print(f"\n=== {titulo} ===")
    print(
        f"{'ESCENARIO':<36} {'AGENTE':<11} {'ÉXITO(%)':<9} "
        f"{'RECOMP':<10} {'T_OVT(s)':<9} {'T_FALLO(s)'}"
    )
    print("-" * 85)
    for nombre, m_q, m_h in filas_datos:
        print(
            f"{nombre:<36} {'Q-Learning':<11} {m_q['exito']:<9.1f} "
            f"{m_q['recomp']:<10.1f} {m_q['t_ovt']:<9.1f} {m_q['t_fallo']:.3f}"
        )
        print(
            f"{'':<36} {'Heurístico':<11} {m_h['exito']:<9.1f} "
            f"{m_h['recomp']:<10.1f} {m_h['t_ovt']:<9.1f} {m_h['t_fallo']:.3f}"
        )


def generar_reporte_completo(
    agente_q,
    ruta_mapa="mapa_bahrain.json",
    ruta_escuderias="escuderias_bahrain.json",
    episodios_por_cruce=20,
    episodios_1c1=200,
):
    """Imprime las matrices 10x10 por condición y las tablas 1c1 (1.0 vs 1.0)."""
    with open(ruta_mapa, "r", encoding="utf-8") as f:
        mapa = json.load(f)
    escuderias = list(cargar_escuderias(ruta_escuderias).values())
    nombres = [e.nombre for e in escuderias]
    heuristico = AgenteHeuristico()

    print("\n" + "=" * 85)
    print("REPORTE DETALLADO: MATRICES 10x10 POR CONDICIÓN (Q-LEARNING)")
    print("=" * 85)

    for titulo, bat_a, goma_a, bat_r, goma_r, gap in CONDICIONES_MATRIZ:
        matriz = evaluar_matriz_condicion(
            agente_q, mapa, escuderias,
            episodios_por_cruce=episodios_por_cruce,
            bat_a=bat_a, goma_a=goma_a, bat_r=bat_r, goma_r=goma_r, gap_inicial=gap,
        )
        imprimir_matriz(f"{titulo} ({episodios_por_cruce} ep/cruce)", matriz, nombres)

    print("\n" + "=" * 85)
    print("REPORTE 1c1 EN IGUALDAD DE RENDIMIENTO BASE (1.0 vs 1.0)")
    print("=" * 85)

    # Tabla A: Por condición de batería y neumáticos
    condiciones_1c1 = [
        ("Sin desventaja (100/100 vs 100/100)", 100, 100, 100, 100),
        ("Menor batería (20/100 vs 90/100)", 20, 100, 90, 100),
        ("Peor goma -20% (100/80 vs 100/100)", 100, 80, 100, 100),
        ("Ambas desventajas (20/80 vs 90/100)", 20, 80, 90, 100),
    ]
    filas_recursos = []
    for nombre, ba, ga, br, gr in condiciones_1c1:
        mq = evaluar_1c1_escenario(agente_q, mapa, episodios_1c1, bat_a=ba, goma_a=ga, bat_r=br, goma_r=gr)
        mh = evaluar_1c1_escenario(heuristico, mapa, episodios_1c1, bat_a=ba, goma_a=ga, bat_r=br, goma_r=gr)
        filas_recursos.append((nombre, mq, mh))
    _imprimir_tabla_1c1("1c1 (1.0 vs 1.0) según batería y neumáticos", filas_recursos)

    # Tabla B: Por gap inicial
    filas_gap = []
    for g in (0.4, 0.8, 1.2, 1.6, 2.0):
        mq = evaluar_1c1_escenario(agente_q, mapa, episodios_1c1, gap_inicial=g)
        mh = evaluar_1c1_escenario(heuristico, mapa, episodios_1c1, gap_inicial=g)
        filas_gap.append((f"Gap inicial {g:.1f}s", mq, mh))
    _imprimir_tabla_1c1("1c1 (1.0 vs 1.0) según gap inicial", filas_gap)

    # Tabla C: Por perfil del rival
    filas_perfil = []
    for perfil in PERFILES_RIVAL:
        mq = evaluar_1c1_escenario(agente_q, mapa, episodios_1c1, perfil_rival=perfil)
        mh = evaluar_1c1_escenario(heuristico, mapa, episodios_1c1, perfil_rival=perfil)
        filas_perfil.append((f"Rival {perfil}", mq, mh))
    _imprimir_tabla_1c1("1c1 (1.0 vs 1.0) según perfil del rival", filas_perfil)


if __name__ == "__main__":
    agente = AgenteQLearning.cargar("modelo_qlearning.pkl")
    generar_reporte_completo(agente, episodios_por_cruce=20, episodios_1c1=200)
