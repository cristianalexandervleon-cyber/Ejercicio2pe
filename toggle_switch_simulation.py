"""
Toggle Switch - Sistema Multi-estable
Simulación Estocástica usando el Algoritmo de Gillespie

Procesos Estocásticos - Problema 2
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

def g_R(x, K_R=1.0, n=2):
    """
    Función de represión de Hill
    
    Parámetros:
    -----------
    x : float
        Concentración normalizada del represor
    K_R : float
        Constante de disociación (fuerza del represor)
    n : int
        Coeficiente de Hill (cooperatividad)
    
    Retorna:
    --------
    float : Nivel de expresión (0 a 1)
    """
    return 1.0 / (1.0 + (x / K_R)**n)


def propensities(r1, r2, Omega, alpha=2.0, beta=1.0, K_R=1.0, n=2):
    """
    Calcula las propensidades de las 4 reacciones del toggle switch
    
    Reacciones:
    1. r1 -> r1 + 1  (producción de r1, reprimida por r2)
    2. r2 -> r2 + 1  (producción de r2, reprimida por r1)
    3. r1 -> r1 - 1  (degradación de r1)
    4. r2 -> r2 - 1  (degradación de r2)
    
    Parámetros:
    -----------
    r1, r2 : int
        Número de moléculas de cada especie
    Omega : int
        Tamaño del sistema (volumen)
    alpha : float
        Tasa de producción
    beta : float
        Tasa de degradación
    K_R : float
        Constante de represión
    n : int
        Cooperatividad
    
    Retorna:
    --------
    numpy.array : Vector de 4 propensidades [nu1, nu2, nu3, nu4]
    """
    nu1 = alpha * g_R(r2/Omega, K_R, n)
    nu2 = alpha * g_R(r1/Omega, K_R, n)
    nu3 = beta * r1 / Omega
    nu4 = beta * r2 / Omega
    return np.array([nu1, nu2, nu3, nu4])


def gillespie_toggle_switch(r1_init, r2_init, Omega, t_max, 
                             alpha=2.0, beta=1.0, K_R=1.0, n=2, 
                             seed=None):
    """
    Implementación del Algoritmo de Gillespie para el toggle switch
    
    Parámetros:
    -----------
    r1_init, r2_init : int
        Condiciones iniciales (número de moléculas)
    Omega : int
        Tamaño del sistema
    t_max : float
        Tiempo máximo de simulación
    alpha, beta, K_R, n : float
        Parámetros del modelo
    seed : int, optional
        Semilla para reproducibilidad
    
    Retorna:
    --------
    times : numpy.array
        Vector de tiempos
    r1_trajectory : numpy.array
        Trayectoria de r1(t)
    r2_trajectory : numpy.array
        Trayectoria de r2(t)
    """
    if seed is not None:
        np.random.seed(seed)
    
    # Matriz estequiométrica (2 especies x 4 reacciones)
    # Fila 1: cambios en r1
    # Fila 2: cambios en r2
    S = np.array([[1, 0, -1, 0],   # r1: +1, 0, -1, 0
                  [0, 1, 0, -1]])  # r2: 0, +1, 0, -1
    
    # Inicialización
    t = 0.0
    r1, r2 = r1_init, r2_init
    
    # Listas para guardar la trayectoria
    times = [t]
    r1_trajectory = [r1]
    r2_trajectory = [r2]
    
    # Contador de eventos
    reaction_counts = np.zeros(4, dtype=int)
    
    while t < t_max:
        # Paso 1: Calcular propensidades
        nu = propensities(r1, r2, Omega, alpha, beta, K_R, n)
        nu0 = np.sum(nu)
        
        # Si no hay reacciones posibles, terminar
        if nu0 == 0 or nu0 < 1e-10:
            # Extender con el estado actual hasta t_max
            times.append(t_max)
            r1_trajectory.append(r1)
            r2_trajectory.append(r2)
            break
        
        # Paso 2: Generar números aleatorios
        u1, u2 = np.random.rand(2)
        
        # Paso 3: Calcular tiempo hasta la próxima reacción
        tau = -np.log(u1) / nu0
        t_new = t + tau
        
        # Si el próximo evento excede t_max, terminar
        if t_new > t_max:
            times.append(t_max)
            r1_trajectory.append(r1)
            r2_trajectory.append(r2)
            break
        
        t = t_new
        
        # Paso 4: Seleccionar cuál reacción ocurre
        cumsum = np.cumsum(nu)
        j = np.searchsorted(cumsum, u2 * nu0)
        
        # Paso 5: Actualizar el estado
        r1 += S[0, j]
        r2 += S[1, j]
        
        # Asegurar que no sean negativos (por seguridad)
        r1 = max(0, r1)
        r2 = max(0, r2)
        
        # Contar la reacción
        reaction_counts[j] += 1
        
        # Guardar el nuevo estado
        times.append(t)
        r1_trajectory.append(r1)
        r2_trajectory.append(r2)
    
    return (np.array(times), 
            np.array(r1_trajectory), 
            np.array(r2_trajectory),
            reaction_counts)


def deterministic_odes(y, t, Omega, alpha=2.0, beta=1.0, K_R=1.0, n=2):
    """
    Sistema de EDOs determinista para el toggle switch
    
    dy/dt = S * nu(y)
    """
    r1, r2 = y
    dr1dt = alpha * g_R(r2/Omega, K_R, n) - beta * r1 / Omega
    dr2dt = alpha * g_R(r1/Omega, K_R, n) - beta * r2 / Omega
    return [dr1dt, dr2dt]


def plot_toggle_switch_comparison(Omegas, alpha=2.0, beta=1.0, K_R=1.0, n=2, 
                                   t_max=100, n_traj=1):
    """
    Grafica comparación de simulaciones para diferentes valores de Omega
    """
    n_plots = len(Omegas)
    n_rows = (n_plots + 1) // 2
    n_cols = min(2, n_plots)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(14, 5*n_rows))
    if n_plots == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for idx, Omega in enumerate(Omegas):
        ax = axes[idx]
        
        # Condición inicial: cerca del punto simétrico inestable
        r1_init = int(Omega * 1.0)
        r2_init = int(Omega * 1.0)
        
        # Múltiples trayectorias
        for traj in range(n_traj):
            times, r1_traj, r2_traj, _ = gillespie_toggle_switch(
                r1_init, r2_init, Omega, t_max, alpha, beta, K_R, n
            )
            
            # Normalizar por Omega
            alpha_val = 0.8 if n_traj == 1 else 0.5
            ax.plot(times, r1_traj/Omega, 'b-', linewidth=1.5, 
                   alpha=alpha_val, label=r'$r_1/\Omega$' if traj == 0 else '')
            ax.plot(times, r2_traj/Omega, 'r-', linewidth=1.5, 
                   alpha=alpha_val, label=r'$r_2/\Omega$' if traj == 0 else '')
        
        # Solución determinista (opcional)
        t_det = np.linspace(0, t_max, 1000)
        y0 = [r1_init, r2_init]
        sol = odeint(deterministic_odes, y0, t_det, args=(Omega, alpha, beta, K_R, n))
        ax.plot(t_det, sol[:, 0]/Omega, 'b--', linewidth=2, alpha=0.5, label='Determinista')
        ax.plot(t_det, sol[:, 1]/Omega, 'r--', linewidth=2, alpha=0.5)
        
        ax.set_xlabel('Tiempo', fontsize=12)
        ax.set_ylabel('Concentración normalizada', fontsize=12)
        ax.set_title(f'$\\Omega = {Omega}$', fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-0.1, 3.5)
    
    # Ocultar axes extras
    for idx in range(n_plots, len(axes)):
        axes[idx].set_visible(False)
    
    plt.tight_layout()
    plt.savefig('toggle_switch_comparison.png', dpi=300, bbox_inches='tight')
    print("Figura guardada: toggle_switch_comparison.png")
    plt.show()


def analyze_spontaneous_switching(Omegas, alpha=2.0, beta=1.0, K_R=1.0, n=2,
                                  t_max=100, n_trajectories=20):
    """
    Analiza la frecuencia de switching espontáneo para diferentes Omega
    """
    print("\n" + "="*60)
    print("ANÁLISIS DE SWITCHING ESPONTÁNEO")
    print("="*60)
    print(f"Parámetros: α={alpha}, β={beta}, K_R={K_R}, n={n}")
    print(f"Tiempo de simulación: {t_max}")
    print(f"Número de trayectorias por Ω: {n_trajectories}")
    print("-"*60)
    
    results = {}
    
    for Omega in Omegas:
        switching_count = 0
        switch_times = []
        
        for traj_num in range(n_trajectories):
            # Iniciar en estado dominado por r1
            r1_init = int(Omega * 1.8)
            r2_init = int(Omega * 0.3)
            
            times, r1_traj, r2_traj, _ = gillespie_toggle_switch(
                r1_init, r2_init, Omega, t_max, alpha, beta, K_R, n
            )
            
            # Detectar switching: r2 supera significativamente a r1
            threshold = 1.3
            switched = np.any(r2_traj > r1_traj * threshold)
            
            if switched:
                switching_count += 1
                # Encontrar el tiempo de switching
                switch_idx = np.where(r2_traj > r1_traj * threshold)[0]
                if len(switch_idx) > 0:
                    switch_times.append(times[switch_idx[0]])
        
        switching_freq = switching_count / n_trajectories
        avg_switch_time = np.mean(switch_times) if switch_times else np.inf
        
        results[Omega] = {
            'frequency': switching_freq,
            'count': switching_count,
            'avg_time': avg_switch_time
        }
        
        print(f"Ω = {Omega:4d}: Switching en {switching_count:2d}/{n_trajectories} "
              f"trayectorias ({switching_freq*100:5.1f}%)", end="")
        if switch_times:
            print(f" | Tiempo promedio: {avg_switch_time:.2f}")
        else:
            print(" | No switching observado")
    
    print("="*60)
    
    return results


def plot_phase_portrait(Omega, alpha=2.0, beta=1.0, K_R=1.0, n=2):
    """
    Grafica el retrato de fase con nullclinas y campo vectorial
    """
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Crear grilla
    r1_range = np.linspace(0, 3*Omega, 50)
    r2_range = np.linspace(0, 3*Omega, 50)
    R1, R2 = np.meshgrid(r1_range, r2_range)
    
    # Calcular campo vectorial
    DR1 = np.zeros_like(R1)
    DR2 = np.zeros_like(R2)
    
    for i in range(len(r1_range)):
        for j in range(len(r2_range)):
            rates = deterministic_odes([R1[j,i], R2[j,i]], 0, Omega, alpha, beta, K_R, n)
            DR1[j,i] = rates[0]
            DR2[j,i] = rates[1]
    
    # Normalizar vectores para mejor visualización
    magnitude = np.sqrt(DR1**2 + DR2**2)
    magnitude[magnitude == 0] = 1  # Evitar división por cero
    DR1_norm = DR1 / magnitude
    DR2_norm = DR2 / magnitude
    
    # Campo vectorial
    skip = 3
    ax.quiver(R1[::skip, ::skip]/Omega, R2[::skip, ::skip]/Omega, 
              DR1_norm[::skip, ::skip], DR2_norm[::skip, ::skip],
              magnitude[::skip, ::skip], cmap='coolwarm', alpha=0.6)
    
    # Nullclinas
    r1_nullcline = (alpha * Omega / beta) * np.array([g_R(r2/Omega, K_R, n) for r2 in r2_range])
    r2_nullcline = (alpha * Omega / beta) * np.array([g_R(r1/Omega, K_R, n) for r1 in r1_range])
    
    ax.plot(r1_nullcline/Omega, r2_range/Omega, 'b-', linewidth=2.5, 
            label=r'Nullclina $r_1$ ($dr_1/dt=0$)')
    ax.plot(r1_range/Omega, r2_nullcline/Omega, 'r-', linewidth=2.5, 
            label=r'Nullclina $r_2$ ($dr_2/dt=0$)')
    
    # Línea de simetría
    ax.plot([0, 3], [0, 3], 'k--', linewidth=1, alpha=0.5, label='$r_1 = r_2$')
    
    ax.set_xlabel(r'$r_1/\Omega$', fontsize=14)
    ax.set_ylabel(r'$r_2/\Omega$', fontsize=14)
    ax.set_title(f'Retrato de Fase - Toggle Switch ($\\Omega = {Omega}$)', 
                 fontsize=15, fontweight='bold')
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    
    plt.tight_layout()
    plt.savefig('toggle_switch_phase_portrait.png', dpi=300, bbox_inches='tight')
    print("Figura guardada: toggle_switch_phase_portrait.png")
    plt.show()


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================

if __name__ == "__main__":
    # Parámetros del problema
    alpha = 2.0
    beta = 1.0
    K_R = 1.0
    n = 2
    t_max = 100
    
    # Diferentes tamaños de sistema
    Omegas = [10, 50, 100, 500]
    
    print("\n" + "="*60)
    print("TOGGLE SWITCH - SIMULACIÓN ESTOCÁSTICA")
    print("="*60)
    print(f"Parámetros: α = {alpha}, β = {beta}, K_R = {K_R}, n = {n}")
    print("="*60 + "\n")
    
    # 1. Graficar comparación para diferentes Omegas
    print("1. Generando gráficas de comparación...")
    plot_toggle_switch_comparison(Omegas, alpha, beta, K_R, n, t_max, n_traj=3)
    
    # 2. Analizar switching espontáneo
    print("\n2. Analizando switching espontáneo...")
    switching_results = analyze_spontaneous_switching(
        Omegas, alpha, beta, K_R, n, t_max, n_trajectories=20
    )
    
    # 3. Retrato de fase
    print("\n3. Generando retrato de fase...")
    plot_phase_portrait(Omega=100, alpha=alpha, beta=beta, K_R=K_R, n=n)
    
    # 4. Simulación individual detallada
    print("\n4. Simulación detallada para Ω = 50...")
    times, r1, r2, counts = gillespie_toggle_switch(
        r1_init=50, r2_init=50, Omega=50, t_max=t_max, 
        alpha=alpha, beta=beta, K_R=K_R, n=n, seed=42
    )
    
    print(f"\nEstadísticas de la simulación:")
    print(f"  - Tiempo final: {times[-1]:.2f}")
    print(f"  - Número de eventos: {len(times)-1}")
    print(f"  - Estado final: r1 = {r1[-1]}, r2 = {r2[-1]}")
    print(f"  - Conteo de reacciones:")
    print(f"      Producción r1: {counts[0]}")
    print(f"      Producción r2: {counts[1]}")
    print(f"      Degradación r1: {counts[2]}")
    print(f"      Degradación r2: {counts[3]}")
    
    print("\n" + "="*60)
    print("SIMULACIÓN COMPLETADA")
    print("="*60)
