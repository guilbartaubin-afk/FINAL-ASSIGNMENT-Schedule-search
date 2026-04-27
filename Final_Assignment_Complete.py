# =============================================================================
#  FINAL ASSIGNMENT – Real-Time Scheduling
#  Non-preemptive schedule search at job level
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from math import gcd
from functools import reduce

# =============================================================================
# 1. WCET MEASUREMENT – Task τ1
# =============================================================================
df = pd.read_csv('mesures_wcet.csv')
temps = df['Execution_Time_ms']

print("=" * 55)
print("  STATISTIQUES DE LA TÂCHE τ1 (multiplication GMP)")
print("=" * 55)
print(f"  Min          : {np.min(temps):.4f} ms")
print(f"  Q1  (25 %)   : {np.percentile(temps, 25):.4f} ms")
print(f"  Q2  (médiane): {np.percentile(temps, 50):.4f} ms")
print(f"  Q3  (75 %)   : {np.percentile(temps, 75):.4f} ms")
print(f"  Max / WCET C1: {np.max(temps):.4f} ms")
print()

C1 = np.max(temps)   # WCET de τ1 (pire cas observé sur 500 runs)

# =============================================================================
# 2. TASK SET DEFINITION
# =============================================================================
#  Task   C (ms)   T (ms)
#  τ1     C1       10
#  τ2     3        10
#  τ3     2        20
#  τ4     2        20
#  τ5     2        40
#  τ6     2        40
#  τ7     3        80

TASK_NAMES = ["τ1", "τ2", "τ3", "τ4", "τ5", "τ6", "τ7"]
C  = [C1,  3.0,  2.0,  2.0,  2.0,  2.0,  3.0]   # WCETs (ms)
T  = [10,  10,   20,   20,   40,   40,   80  ]    # Periods (ms)
n  = len(C)

# =============================================================================
# 3. HELPER – LCM / hyperperiod
# =============================================================================
def lcm(a, b):
    return a * b // gcd(int(a), int(b))

def lcm_list(lst):
    return reduce(lcm, lst)

HYPERPERIOD = lcm_list(T)   # = 80 ms

# =============================================================================
# 4. SCHEDULABILITY ANALYSIS
# =============================================================================
print("=" * 55)
print("  ANALYSE D'ORDONNANÇABILITÉ")
print("=" * 55)

U = sum(c / t for c, t in zip(C, T))
total_work = sum(c * (HYPERPERIOD // t) for c, t in zip(C, T))

print(f"  Hyperpériode H = {HYPERPERIOD} ms")
print(f"  Travail total  = {total_work:.4f} ms  (sur {HYPERPERIOD} ms)")
print(f"  Utilisation U  = {U:.4f}")
print()
for i, (name, c, t) in enumerate(zip(TASK_NAMES, C, T)):
    print(f"    {name}: C={c:.4f} ms, T={t} ms, U_i={c/t:.4f}")
print()

if U <= 1.0:
    print("  → U ≤ 1 : ordonnançable (condition suffisante EDF)")
else:
    print(f"  → U = {U:.4f} > 1 : NON ordonnançable à toutes les échéances !")
    print(f"     Le système est surchargé de {total_work - HYPERPERIOD:.4f} ms / hyperpériode.")
    print(f"     Certaines échéances seront forcément manquées.")

# RM bound for reference
rm_bound = n * (2 ** (1 / n) - 1)
print(f"\n  Borne Liu & Layland (RM, n={n}): {rm_bound:.4f}")
if U <= rm_bound:
    print("  → U ≤ borne RM : ordonnançable avec Rate Monotonic aussi")
else:
    print("  → U > borne RM : RM ne peut pas garantir l'ordonnancement")

# =============================================================================
# 5. RESPONSE-TIME ANALYSIS (formule de l'assignment)
#
#  Rⁿᵢ = Cᵢ + max(Rⁿ⁻¹ᵢ − (aⁿᵢ − aⁿ⁻¹ᵢ), 0)
#
#  Pour une tâche périodique : aⁿᵢ − aⁿ⁻¹ᵢ = Tᵢ
#  → Rⁿᵢ = Cᵢ + max(Rⁿ⁻¹ᵢ − Tᵢ, 0)
#
#  Un job respecte son échéance ssi Rⁿᵢ ≤ Tᵢ
# =============================================================================
print()
print("=" * 55)
print("  ANALYSE DES TEMPS DE RÉPONSE (formule récursive)")
print("=" * 55)

def response_time_analysis(C, T, task_names, n_jobs=None):
    """
    Compute response times Rn for each task using the recurrence:
        R[n] = C + max(R[n-1] - T, 0)
    Returns a dict: task_name -> list of (job_index, R_n, deadline_missed)
    """
    results = {}
    for i, (name, c, t) in enumerate(zip(task_names, C, T)):
        if n_jobs is None:
            k = HYPERPERIOD // t   # number of jobs per hyperperiod
        else:
            k = n_jobs
        R_prev = 0.0
        jobs_rt = []
        for j in range(1, k + 1):
            R_n = c + max(R_prev - t, 0)
            missed = R_n > t
            jobs_rt.append((j, R_n, missed))
            R_prev = R_n
        results[name] = jobs_rt
    return results

rta = response_time_analysis(C, T, TASK_NAMES)
print(f"  {'Tâche':<5} {'Job':>4}  {'Rⁿ (ms)':>10}  {'Échéance (ms)':>14}  Statut")
print("  " + "-" * 48)
for name, jobs in rta.items():
    idx = TASK_NAMES.index(name)
    deadline = T[idx]
    for j, rn, missed in jobs:
        status = "❌ MANQUÉE" if missed else "✓ OK"
        print(f"  {name:<5} {j:>4}  {rn:>10.4f}  {deadline:>14.1f}  {status}")

# =============================================================================
# 6. NON-PREEMPTIVE SCHEDULER (event-driven simulation)
#
#  Algorithme : EDF non-préemptif
#  • À chaque libération du CPU, on choisit parmi les jobs prêts
#    celui dont l'échéance absolue est la plus proche (EDF).
#  • Une fois lancé, un job s'exécute jusqu'à sa fin (non-préemptif).
#  • En cas d'égalité d'échéance, on choisit la tâche de plus haute
#    priorité statique (période la plus courte = RM tie-break).
#
#  Complexité : O(J² ) avec J = nombre total de jobs sur H
#               (J ≤ Σ H/Tᵢ , ici J = 29 pour H=80 ms)
# =============================================================================

def generate_jobs(C, T, task_names, hyperperiod, excluded_tasks=None):
    """Generate all periodic jobs over [0, hyperperiod)."""
    jobs = []
    for i, (name, c, t) in enumerate(zip(task_names, C, T)):
        if excluded_tasks and name in excluded_tasks:
            continue
        k = hyperperiod // t
        for job_idx in range(k):
            jobs.append({
                'task_id'   : i,
                'task_name' : name,
                'job_idx'   : job_idx,
                'arrival'   : job_idx * t,
                'deadline'  : (job_idx + 1) * t,
                'wcet'      : c,
                'priority'  : t,   # shorter T = higher priority (RM tie-break)
            })
    jobs.sort(key=lambda j: (j['arrival'], j['priority']))
    return jobs


def non_preemptive_edf(C, T, task_names, hyperperiod,
                        allow_miss_tasks=None):
    """
    Non-preemptive EDF scheduler (event-driven).

    Parameters
    ----------
    allow_miss_tasks : set of task names allowed to miss their deadlines.
        These tasks are given LOWEST priority (scheduled last among ready jobs).

    Returns
    -------
    executed : list of job dicts with 'start', 'finish', 'waiting', 'missed'.
    idle_time : total idle CPU time (ms).
    """
    if allow_miss_tasks is None:
        allow_miss_tasks = set()

    all_jobs   = generate_jobs(C, T, task_names, hyperperiod)
    pending    = sorted(all_jobs, key=lambda j: j['arrival'])
    ready      = []
    executed   = []
    current    = 0.0

    while pending or ready:
        # Pull all jobs that have arrived by now into ready queue
        still_pending = []
        for j in pending:
            if j['arrival'] <= current + 1e-9:
                ready.append(j)
            else:
                still_pending.append(j)
        pending = still_pending

        if not ready:
            # CPU idle – jump to next arrival
            if pending:
                current = pending[0]['arrival']
            continue

        # EDF selection with two tiers:
        #   tier-1 : tasks NOT in allow_miss (must-meet)
        #   tier-2 : tasks in allow_miss (best-effort)
        must_meet = [j for j in ready if j['task_name'] not in allow_miss_tasks]
        best_effort = [j for j in ready if j['task_name'] in allow_miss_tasks]

        if must_meet:
            # Among must-meet jobs, choose earliest deadline; tie-break: shortest period
            chosen = min(must_meet,
                         key=lambda j: (j['deadline'], j['priority']))
        else:
            # Only best-effort jobs remain
            chosen = min(best_effort,
                         key=lambda j: (j['deadline'], j['priority']))

        ready.remove(chosen)

        start  = current
        finish = current + chosen['wcet']

        result = dict(chosen)
        result['start']         = start
        result['finish']        = finish
        result['waiting']       = start - chosen['arrival']
        result['response_time'] = finish - chosen['arrival']
        result['missed']        = finish > chosen['deadline'] + 1e-9
        executed.append(result)

        current = finish

    idle_time = hyperperiod - sum(j['wcet'] for j in executed)
    return executed, idle_time


# =============================================================================
# 7. RUN PART A – All deadlines enforced (EDF non-préemptif)
# =============================================================================
print()
print("=" * 55)
print("  PARTIE A – EDF NON-PRÉEMPTIF (toutes échéances)")
print("=" * 55)

exec_A, idle_A = non_preemptive_edf(C, T, TASK_NAMES, HYPERPERIOD)

total_waiting_A = sum(j['waiting'] for j in exec_A)
missed_A        = [j for j in exec_A if j['missed']]
met_A           = [j for j in exec_A if not j['missed']]

print(f"  Hyperpériode   : {HYPERPERIOD} ms")
print(f"  Jobs totaux    : {len(exec_A)}")
print(f"  Jobs OK        : {len(met_A)}")
print(f"  Échéances manquées : {len(missed_A)}")
print(f"  Attente totale : {total_waiting_A:.4f} ms")
print(f"  Temps inactif  : {idle_A:.4f} ms")
print()

# Per-job table
print(f"  {'Tâche':<5} {'Job':>3}  {'Arr':>6}  {'Start':>7}  {'Finish':>7}  "
      f"{'Dead':>6}  {'Wait':>6}  {'Rt':>7}  Statut")
print("  " + "-" * 70)
for j in exec_A:
    status = "❌" if j['missed'] else "✓"
    print(f"  {j['task_name']:<5} {j['job_idx']+1:>3}  "
          f"{j['arrival']:>6.2f}  {j['start']:>7.4f}  {j['finish']:>7.4f}  "
          f"{j['deadline']:>6.1f}  {j['waiting']:>6.4f}  "
          f"{j['response_time']:>7.4f}  {status}")

# =============================================================================
# 8. RUN PART B – τ5 allowed to miss deadlines
# =============================================================================
print()
print("=" * 55)
print("  PARTIE B – EDF NP, τ5 autorisée à manquer ses échéances")
print("=" * 55)

exec_B, idle_B = non_preemptive_edf(C, T, TASK_NAMES, HYPERPERIOD,
                                     allow_miss_tasks={"τ5"})

total_waiting_B = sum(j['waiting'] for j in exec_B)
missed_B        = [j for j in exec_B if j['missed']]
met_B           = [j for j in exec_B if not j['missed']]

print(f"  Jobs OK             : {len(met_B)}")
print(f"  Échéances manquées  : {len(missed_B)}")
print(f"    dont τ5 : {sum(1 for j in missed_B if j['task_name']=='τ5')}")
print(f"    dont autres : {sum(1 for j in missed_B if j['task_name']!='τ5')}")
print(f"  Attente totale      : {total_waiting_B:.4f} ms")
print(f"  Temps inactif       : {idle_B:.4f} ms")
print()

print(f"  {'Tâche':<5} {'Job':>3}  {'Arr':>6}  {'Start':>7}  {'Finish':>7}  "
      f"{'Dead':>6}  {'Wait':>6}  {'Rt':>7}  Statut")
print("  " + "-" * 70)
for j in exec_B:
    status = "❌" if j['missed'] else "✓"
    print(f"  {j['task_name']:<5} {j['job_idx']+1:>3}  "
          f"{j['arrival']:>6.2f}  {j['start']:>7.4f}  {j['finish']:>7.4f}  "
          f"{j['deadline']:>6.1f}  {j['waiting']:>6.4f}  "
          f"{j['response_time']:>7.4f}  {status}")

# =============================================================================
# 9. COMPARISON SUMMARY
# =============================================================================
print()
print("=" * 55)
print("  COMPARAISON A vs B")
print("=" * 55)
print(f"  {'Métrique':<35} {'Partie A':>10}  {'Partie B':>10}")
print("  " + "-" * 58)
print(f"  {'Échéances manquées':<35} {len(missed_A):>10}  {len(missed_B):>10}")
print(f"  {'Attente totale (ms)':<35} {total_waiting_A:>10.4f}  {total_waiting_B:>10.4f}")
print(f"  {'Temps inactif CPU (ms)':<35} {idle_A:>10.4f}  {idle_B:>10.4f}")
print()
if total_waiting_B < total_waiting_A:
    gain = total_waiting_A - total_waiting_B
    print(f"  → Partie B réduit l'attente de {gain:.4f} ms "
          f"en autorisant τ5 à manquer ses échéances.")
else:
    print("  → L'attente totale est équivalente (τ5 ne bloque pas les autres).")

# =============================================================================
# 10. GANTT CHART
# =============================================================================
COLORS = {
    "τ1": "#E63946",
    "τ2": "#457B9D",
    "τ3": "#2A9D8F",
    "τ4": "#E9C46A",
    "τ5": "#F4A261",
    "τ6": "#A8DADC",
    "τ7": "#6D6875",
}

def gantt(executed, hyperperiod, title, filename, allow_miss=None):
    fig, ax = plt.subplots(figsize=(18, 4))
    ax.set_xlim(0, hyperperiod)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("Temps (ms)", fontsize=11)
    ax.set_title(title, fontsize=13, fontweight='bold')
    ax.set_yticks([])

    for j in executed:
        color  = COLORS.get(j['task_name'], 'grey')
        alpha  = 1.0
        hatch  = None
        if j['missed']:
            hatch = '//'
            alpha = 0.75
        rect = mpatches.FancyBboxPatch(
            (j['start'], 0.2), j['wcet'], 0.8,
            boxstyle="round,pad=0.01",
            linewidth=0.8,
            edgecolor='black',
            facecolor=color,
            alpha=alpha,
            hatch=hatch,
        )
        ax.add_patch(rect)
        cx = j['start'] + j['wcet'] / 2
        ax.text(cx, 0.6, j['task_name'],
                ha='center', va='center', fontsize=7, fontweight='bold')

        # Deadline marker
        dl = j['deadline']
        ax.annotate('', xy=(dl, 0.18), xytext=(dl, 0.0),
                    arrowprops=dict(arrowstyle='->', color='red', lw=1))

    # Legend
    patches = [mpatches.Patch(color=COLORS[t], label=t) for t in TASK_NAMES]
    patches.append(mpatches.Patch(facecolor='white', edgecolor='black',
                                  hatch='//', label='Échéance manquée'))
    ax.legend(handles=patches, loc='upper right', fontsize=8, ncol=4)
    ax.set_xticks(range(0, hyperperiod + 1, 5))
    ax.grid(axis='x', linestyle='--', alpha=0.4)

    plt.tight_layout()
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Gantt sauvegardé : {filename}")


print()
print("Génération des diagrammes de Gantt...")
gantt(exec_A, HYPERPERIOD,
      f"Partie A – EDF Non-Préemptif (U={U:.3f} > 1, H={HYPERPERIOD} ms)",
      "gantt_partieA.png")
gantt(exec_B, HYPERPERIOD,
      f"Partie B – EDF NP, τ5 autorisée à manquer (attente={total_waiting_B:.2f} ms)",
      "gantt_partieB.png",
      allow_miss={"τ5"})

# Histogram of τ1 execution times
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(temps, bins=40, color='#457B9D', edgecolor='white', linewidth=0.5)
ax.axvline(np.max(temps),   color='red',    linestyle='--', label=f"WCET C1 = {np.max(temps):.4f} ms")
ax.axvline(np.percentile(temps, 75), color='orange', linestyle='--',
           label=f"Q3 = {np.percentile(temps, 75):.4f} ms")
ax.axvline(np.percentile(temps, 50), color='green',  linestyle='--',
           label=f"Médiane = {np.percentile(temps, 50):.4f} ms")
ax.set_xlabel("Temps d'exécution (ms)")
ax.set_ylabel("Fréquence")
ax.set_title("Distribution des temps d'exécution – τ1 (500 runs)")
ax.legend()
plt.tight_layout()
plt.savefig("histogram_tau1.png", dpi=150)
plt.close()
print("  Histogramme sauvegardé : histogram_tau1.png")

print()
print("=" * 55)
print("  TERMINÉ")
print("=" * 55)
