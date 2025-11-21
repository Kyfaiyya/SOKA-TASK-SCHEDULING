import random
from typing import Dict, List

def pdcoea_scheduler(
    tasks,
    vms,
    population_size: int = 40,
    generations: int = 100,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.15,
    elitism: int = 4,
    capacity_unit: float = 50000.0,   # capacity = cpu_cores * capacity_unit
    w_imbalance: float = 1.0,
    w_makespan: float = 1.0,
    w_overload: float = 5.0
) -> Dict[int, str]:
    vm_names = [vm.name for vm in vms]
    task_ids = [t.id for t in tasks]
    task_by_id = {t.id: t for t in tasks}

    # compute capacity per vm (higher = can take more cpu_load)
    vm_capacity = {vm.name: max(1.0, vm.cpu_cores) * capacity_unit for vm in vms}
    # precompute eligible VM list per task (hard constraint preference)
    eligible_vms_per_task = {}
    max_cap_vm = max(vm_capacity.items(), key=lambda kv: kv[1])[0]

    for t in tasks:
        load = float(t.cpu_load)
        eligible = [vmn for vmn, cap in vm_capacity.items() if cap >= load]
        if not eligible:
            # fallback: put eligible as VM with largest capacity (so heavy tasks prefer big VM)
            eligible = [max_cap_vm]
        eligible_vms_per_task[t.id] = eligible

    def random_solution():
        # choose from eligible sets
        return {tid: random.choice(eligible_vms_per_task[tid]) for tid in task_ids}

    def loads_of(solution):
        loads = {vmn: 0.0 for vmn in vm_names}
        for tid, vmn in solution.items():
            loads[vmn] += float(task_by_id[tid].cpu_load)
        return loads

    def estimated_makespan(loads):
        est = 0.0
        for vmn, load in loads.items():
            cap = vm_capacity.get(vmn, capacity_unit)
            est = max(est, load / cap)
        return est

    def imbalance_metric(loads):
        vals = list(loads.values())
        if not vals:
            return 0.0
        avg = sum(vals) / len(vals)
        var = sum((x - avg) ** 2 for x in vals) / len(vals)
        return var

    def overload_penalty(loads):
        pen = 0.0
        for vmn, load in loads.items():
            cap = vm_capacity.get(vmn, capacity_unit)
            if load > cap:
                pen += (load - cap) / cap
        return pen

    def fitness(solution):
        loads = loads_of(solution)
        imb = imbalance_metric(loads)
        makespan = estimated_makespan(loads)
        overload = overload_penalty(loads)
        return w_imbalance * imb + w_makespan * makespan + w_overload * overload

    def tournament_select(pop, k=3):
        sample = random.sample(pop, k)
        sample.sort(key=lambda s: fitness(s))
        return sample[0].copy()

    def crossover(p1, p2):
        child = {}
        for tid in task_ids:
            # ensure child chooses from eligible VMs for that task when possible:
            chosen = p1[tid] if random.random() < 0.5 else p2[tid]
            # if chosen not eligible for this task, prefer an eligible one
            if chosen not in eligible_vms_per_task[tid]:
                chosen = random.choice(eligible_vms_per_task[tid])
            child[tid] = chosen
        return child

    def mutate(sol):
        for tid in task_ids:
            if random.random() < mutation_rate:
                sol[tid] = random.choice(eligible_vms_per_task[tid])
        return sol

    # initialize population
    population = [random_solution() for _ in range(population_size)]

    # evolutionary loop
    for gen in range(generations):
        population.sort(key=lambda s: fitness(s))
        next_pop = [population[i].copy() for i in range(min(elitism, len(population)))]
        while len(next_pop) < population_size:
            p1 = tournament_select(population)
            p2 = tournament_select(population)
            if random.random() < crossover_rate:
                child = crossover(p1, p2)
            else:
                child = p1.copy()
            child = mutate(child)
            next_pop.append(child)
        population = next_pop

        # occasional diversification
        if gen > 0 and gen % 30 == 0:
            population.sort(key=lambda s: fitness(s))
            keep = population[:population_size // 2]
            population = keep + [random_solution() for _ in range(population_size - len(keep))]

    # final best
    population.sort(key=lambda s: fitness(s))
    best = population[0].copy()

    # greedy repair: move tasks from overloaded VMs to eligible VMs with slack
    best = _repair_overloaded(best, task_by_id, vm_capacity, eligible_vms_per_task)

    return best

def _repair_overloaded(solution, task_by_id, vm_capacity, eligible_vms_per_task):
    # compute loads
    loads = {vmn: 0.0 for vmn in vm_capacity.keys()}
    for tid, vmn in solution.items():
        loads[vmn] += float(task_by_id[tid].cpu_load)

    changed = True
    while changed:
        changed = False
        # find overloaded VMs
        overloaded = [(vmn, loads[vmn] - vm_capacity[vmn]) for vmn in loads.keys() if loads[vmn] > vm_capacity[vmn]]
        if not overloaded:
            break
        # sort overloaded by highest overload first
        overloaded.sort(key=lambda x: x[1], reverse=True)
        vm_over, _ = overloaded[0]

        # find candidate tasks assigned to vm_over, pick the largest task to move
        tasks_on_vm = [tid for tid, v in solution.items() if v == vm_over]
        if not tasks_on_vm:
            break
        tasks_on_vm.sort(key=lambda tid: task_by_id[tid].cpu_load, reverse=True)
        moved = False
        for tid in tasks_on_vm:
            # find eligible VMs other than current with enough slack
            candidates = []
            for vmn, cap in vm_capacity.items():
                if vmn == vm_over:
                    continue
                if vmn in eligible_vms_per_task[tid] and (loads[vmn] + task_by_id[tid].cpu_load) <= cap:
                    candidates.append((vmn, cap - loads[vmn]))
            # prefer candidate with largest slack
            if candidates:
                candidates.sort(key=lambda x: x[1], reverse=True)
                target = candidates[0][0]
                # move
                loads[vm_over] -= task_by_id[tid].cpu_load
                loads[target] += task_by_id[tid].cpu_load
                solution[tid] = target
                changed = True
                moved = True
                break
        if not moved:
            # nothing could be moved safely; stop
            break
    return solution
