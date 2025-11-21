import asyncio
import httpx
import time
from datetime import datetime
import csv
import pandas as pd
import sys
import os
from dotenv import load_dotenv
from collections import namedtuple

from pdcoea_algorithm import pdcoea_scheduler

# --- Konfigurasi Lingkungan ---
load_dotenv()

VM_SPECS = {
    'vm1': {'ip': os.getenv("VM1_IP"), 'cpu': 1, 'ram_gb': 1},
    'vm2': {'ip': os.getenv("VM2_IP"), 'cpu': 2, 'ram_gb': 2},
    'vm3': {'ip': os.getenv("VM3_IP"), 'cpu': 4, 'ram_gb': 4},
    'vm4': {'ip': os.getenv("VM4_IP"), 'cpu': 8, 'ram_gb': 4},
}

VM_PORT = int(os.getenv("VM_PORT", 5000))
DATASET_FILE = 'dataset.txt'
RESULTS_FILE = 'pdcoea_results.csv'

POPULATION_SIZE = int(os.getenv("PDCOEA_POPULATION", 40))
GENERATIONS = int(os.getenv("PDCOEA_GENERATIONS", 100))

VM = namedtuple('VM', ['name', 'ip', 'cpu_cores', 'ram_gb'])
Task = namedtuple('Task', ['id', 'name', 'index', 'cpu_load'])

def get_task_load(index: int):
    cpu_load = (index * index * 10000)
    return cpu_load

def load_tasks(dataset_path: str) -> list[Task]:
    if not os.path.exists(dataset_path):
        print(f"Error: File dataset '{dataset_path}' tidak ditemukan.", file=sys.stderr)
        sys.exit(1)
        
    tasks = []
    with open(dataset_path, 'r') as f:
        for i, line in enumerate(f):
            try:
                index = int(line.strip())
                if not 1 <= index <= 10:
                    print(f"Peringatan: Task index {index} di baris {i+1} di luar rentang (1-10).")
                    continue
                
                cpu_load = get_task_load(index)
                task_name = f"task-{index}-{i}"
                tasks.append(Task(
                    id=i,
                    name=task_name,
                    index=index,
                    cpu_load=cpu_load,
                ))
            except ValueError:
                print(f"Peringatan: Mengabaikan baris {i+1} yang tidak valid: '{line.strip()}'")
    
    print(f"Berhasil memuat {len(tasks)} tugas dari {dataset_path}")
    return tasks

# --- Eksekutor dengan retry dan failover ---
async def execute_task_on_vm(task: Task, initial_vm: VM, all_vms: list, client: httpx.AsyncClient,
                             vm_semaphores: dict, results_list: list, max_retries: int = 3):
    """
    Try to execute task on initial_vm. On HTTP 500 or RequestError, retry on other VMs.
    vm_semaphores: dict vm_name -> Semaphore (to acquire capacity)
    """
    tried = set()
    current_vm = initial_vm
    attempts = 0
    final_exec_time = -1.0
    final_wait_time = -1.0
    start_time = None
    finish_time = None

    # helper: choose next VM (prefer available capacity and not tried)
    def choose_alternative(task, tried_set):
        # sort VMs by cpu cores desc (prefer bigger machines), then by name
        candidates = [vm for vm in all_vms if vm.name not in tried_set]
        if not candidates:
            return None
        candidates.sort(key=lambda v: v.cpu_cores, reverse=True)
        return candidates[0]

    while attempts < max_retries:
        vm = current_vm
        tried.add(vm.name)
        sem = vm_semaphores[vm.name]
        url = f"http://{vm.ip}:{VM_PORT}/task/{task.index}"

        wait_start = time.monotonic()
        try:
            async with sem:
                # record wait time until semaphore acquired
                wait_time = time.monotonic() - wait_start
                print(f"Mengeksekusi {task.name} (idx: {task.id}) di {vm.name} (IP: {vm.ip})...")
                start_time_local = datetime.now()
                start_mono = time.monotonic()

                response = await client.get(url, timeout=300.0)
                response.raise_for_status()

                exec_time = time.monotonic() - start_mono
                finish_time_local = datetime.now()

                print(f"Selesai {task.name} (idx: {task.id}) di {vm.name}. Waktu: {exec_time:.4f}s")

                # success -> record and return
                final_exec_time = exec_time
                final_wait_time = wait_time
                start_time = start_time_local
                finish_time = finish_time_local
                break

        except httpx.HTTPStatusError as e:
            # server returned HTTP error (e.g. 500). Try another VM if available.
            print(f"Error HTTP pada {task.name} di {vm.name}: {e}", file=sys.stderr)
            attempts += 1
            alt = choose_alternative(task, tried)
            if alt is None:
                # no alternative vm, abort
                break
            current_vm = alt
            continue

        except httpx.RequestError as e:
            # network/connection error
            print(f"Error Request pada {task.name} di {vm.name}: {e}", file=sys.stderr)
            attempts += 1
            alt = choose_alternative(task, tried)
            if alt is None:
                break
            current_vm = alt
            continue

        except Exception as e:
            print(f"Error tidak diketahui pada {task.name} di {vm.name}: {e}", file=sys.stderr)
            attempts += 1
            alt = choose_alternative(task, tried)
            if alt is None:
                break
            current_vm = alt
            continue

    # finalize timestamps if not set
    if start_time is None:
        start_time = datetime.now()
    if finish_time is None:
        finish_time = datetime.now()

    results_list.append({
        "index": task.id,
        "task_name": task.name,
        "vm_assigned": current_vm.name if final_exec_time > 0 else "failed",
        "start_time": start_time,
        "exec_time": final_exec_time,
        "finish_time": finish_time,
        "wait_time": final_wait_time
    })

# --- Paska-proses & Metrik (sama seperti sebelumnya) ---
def write_results_to_csv(results_list: list):
    if not results_list:
        print("Tidak ada hasil untuk ditulis ke CSV.", file=sys.stderr)
        return

    results_list.sort(key=lambda x: x['index'])
    headers = ["index", "task_name", "vm_assigned", "start_time", "exec_time", "finish_time", "wait_time"]
    formatted_results = []
    min_start = min(item['start_time'] for item in results_list)
    for r in results_list:
        new_r = r.copy()
        new_r['start_time'] = (r['start_time'] - min_start).total_seconds()
        new_r['finish_time'] = (r['finish_time'] - min_start).total_seconds()
        formatted_results.append(new_r)

    formatted_results.sort(key=lambda item: item['start_time'])
    try:
        with open(RESULTS_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(formatted_results)
        print(f"\nData hasil eksekusi disimpan ke {RESULTS_FILE}")
    except IOError as e:
        print(f"Error menulis ke CSV {RESULTS_FILE}: {e}", file=sys.stderr)

def calculate_and_print_metrics(results_list: list, vms: list[VM], total_schedule_time: float):
    try:
        df = pd.DataFrame(results_list)
    except pd.errors.EmptyDataError:
        print("Error: Hasil kosong, tidak ada metrik untuk dihitung.", file=sys.stderr)
        return

    df['start_time'] = pd.to_datetime(df['start_time'])
    df['finish_time'] = pd.to_datetime(df['finish_time'])
    success_df = df[df['exec_time'] > 0].copy()
    if success_df.empty:
        print("Tidak ada tugas yang berhasil diselesaikan. Metrik tidak dapat dihitung.")
        return

    num_tasks = len(success_df)
    total_cpu_time = success_df['exec_time'].sum()
    total_wait_time = success_df['wait_time'].sum()
    avg_exec_time = success_df['exec_time'].mean()
    avg_wait_time = success_df['wait_time'].mean()
    min_start = success_df['start_time'].min()
    success_df['rel_start_time'] = (success_df['start_time'] - min_start).dt.total_seconds()
    success_df['rel_finish_time'] = (success_df['finish_time'] - min_start).dt.total_seconds()
    avg_start_time = success_df['rel_start_time'].mean()
    avg_finish_time = success_df['rel_finish_time'].mean()
    makespan = total_schedule_time
    throughput = num_tasks / makespan if makespan > 0 else 0
    vm_exec_times = success_df.groupby('vm_assigned')['exec_time'].sum()
    max_load = vm_exec_times.max()
    min_load = vm_exec_times.min()
    avg_load = vm_exec_times.mean()
    imbalance_degree = (max_load - min_load) / avg_load if avg_load > 0 else 0
    total_cores = sum(vm.cpu_cores for vm in vms)
    total_available_cpu_time = makespan * total_cores
    resource_utilization = total_cpu_time / total_available_cpu_time if total_available_cpu_time > 0 else 0

    print("\n--- Hasil ---")
    print(f"Total Tugas Selesai       : {num_tasks}")
    print(f"Makespan (Waktu Total)    : {makespan:.4f} detik")
    print(f"Throughput                : {throughput:.4f} tugas/detik")
    print(f"Total CPU Time            : {total_cpu_time:.4f} detik")
    print(f"Total Wait Time           : {total_wait_time:.4f} detik")
    print(f"Average Start Time (rel)  : {avg_start_time:.4f} detik")
    print(f"Average Execution Time    : {avg_exec_time:.4f} detik")
    print(f"Average Finish Time (rel) : {avg_finish_time:.4f} detik")
    print(f"Imbalance Degree          : {imbalance_degree:.4f}")
    print(f"Resource Utilization (CPU): {resource_utilization:.4%}")

# --- Main ---
async def main():
    vms = [VM(name, spec['ip'], spec['cpu'], spec['ram_gb']) for name, spec in VM_SPECS.items()]

    tasks = load_tasks(DATASET_FILE)
    if not tasks:
        print("Tidak ada tugas untuk dijadwalkan. Keluar.", file=sys.stderr)
        return

    tasks_dict = {task.id: task for task in tasks}
    vms_dict = {vm.name: vm for vm in vms}

    # PDCoEA scheduling
    best_assignment = pdcoea_scheduler(tasks, vms,
                                      population_size=POPULATION_SIZE,
                                      generations=GENERATIONS)

    # fallback safety
    for t in tasks:
        if t.id not in best_assignment:
            best_assignment[t.id] = 'vm1'

    print("\nPenugasan Tugas Terbaik Ditemukan:")
    for i in range(min(10, len(best_assignment))):
        print(f"  - Tugas {i} -> {best_assignment[i]}")
    if len(best_assignment) > 10:
        print("  - ... etc.")

    results_list = []
    vm_semaphores = {vm.name: asyncio.Semaphore(vm.cpu_cores) for vm in vms}

    async with httpx.AsyncClient() as client:
        all_task_coroutines = []
        for task_id, vm_name in best_assignment.items():
            task = tasks_dict[task_id]
            # initial vm object (if name missing fallback to vm1)
            init_vm = vms_dict.get(vm_name, list(vms_dict.values())[0])
            all_task_coroutines.append(
                execute_task_on_vm(task, init_vm, vms, client, vm_semaphores, results_list, max_retries=len(vms))
            )

        print(f"\nMemulai eksekusi {len(all_task_coroutines)} tugas secara paralel...")
        schedule_start = time.monotonic()
        await asyncio.gather(*all_task_coroutines)
        schedule_end = time.monotonic()
        total_schedule_time = schedule_end - schedule_start

        print(f"\nSemua eksekusi tugas selesai dalam {total_schedule_time:.4f} detik.")

    write_results_to_csv(results_list)
    calculate_and_print_metrics(results_list, vms, total_schedule_time)

if __name__ == "__main__":
    asyncio.run(main())
