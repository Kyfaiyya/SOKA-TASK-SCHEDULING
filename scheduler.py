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

# Asumsi ini ada dan mengimplementasikan fungsi pdcoea_scheduler(tasks, vms, ...)
from pdcoea_algorithm import pdcoea_scheduler 

# --- Konfigurasi Lingkungan ---
load_dotenv()

# Definisikan NamedTuple di sini untuk konsistensi
VM_T = namedtuple('VM', ['name', 'ip', 'cpu_cores', 'ram_gb'])
Task_T = namedtuple('Task', ['id', 'name', 'index', 'cpu_load'])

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

def get_task_load(index: int):
    # Fungsi ini harus memetakan index tugas ke beban CPU
    cpu_load = (index * index * 10000)
    return cpu_load

def load_tasks(dataset_path: str) -> list[Task_T]:
    """Memuat data tugas dari file dataset."""
    if not os.path.exists(dataset_path):
        print(f"Error: File dataset '{dataset_path}' tidak ditemukan.", file=sys.stderr)
        # Menghindari sys.exit dalam fungsi untuk kemudahan pengujian
        return [] 
        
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
                tasks.append(Task_T(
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
async def execute_task_on_vm(task: Task_T, initial_vm: VM_T, all_vms: list[VM_T], client: httpx.AsyncClient,
                             vm_semaphores: dict, results_list: list, max_retries: int = 3):
    """
    Mengeksekusi tugas. Coba di initial_vm. Jika gagal (HTTP/Request Error), 
    coba ulang di VM lain yang belum dicoba hingga max_retries.
    """
    tried = set()
    current_vm = initial_vm
    attempts = 0
    final_exec_time = -1.0
    final_wait_time = -1.0
    start_time = None
    finish_time = None

    # Helper: pilih VM alternatif (VM dengan core CPU terbesar yang belum dicoba)
    def choose_alternative(tried_set):
        candidates = [vm for vm in all_vms if vm.name not in tried_set]
        if not candidates:
            return None
        # Prioritaskan VM dengan core terbanyak
        candidates.sort(key=lambda v: v.cpu_cores, reverse=True)
        return candidates[0]

    while attempts < max_retries:
        vm = current_vm
        tried.add(vm.name)
        sem = vm_semaphores[vm.name]
        url = f"http://{vm.ip}:{VM_PORT}/task/{task.index}"

        wait_start = time.monotonic()
        
        try:
            # Dapatkan izin dari semaphore (kapasitas VM)
            async with sem:
                # Catat waktu tunggu sampai semaphore diperoleh
                wait_time = time.monotonic() - wait_start
                print(f"Mengeksekusi {task.name} (idx: {task.id}) di {vm.name} ({vm.ip})...")
                
                start_time_local = datetime.now()
                start_mono = time.monotonic()

                # Request HTTP ke VM
                response = await client.get(url, timeout=300.0)
                response.raise_for_status()

                exec_time = time.monotonic() - start_mono
                finish_time_local = datetime.now()

                print(f"Selesai {task.name} (idx: {task.id}) di {vm.name}. Waktu: {exec_time:.4f}s")

                # Sukses -> rekam dan keluar dari loop
                final_exec_time = exec_time
                final_wait_time = wait_time
                start_time = start_time_local
                finish_time = finish_time_local
                break

        except httpx.HTTPStatusError as e:
            # Kesalahan server (mis. 500)
            print(f"Error HTTP pada {task.name} di {vm.name}: {e}. Mencoba VM lain...", file=sys.stderr)
        except httpx.RequestError as e:
            # Kesalahan koneksi/jaringan/timeout
            print(f"Error Request pada {task.name} di {vm.name}: {e}. Mencoba VM lain...", file=sys.stderr)
        except Exception as e:
            # Kesalahan tidak diketahui
            print(f"Error tidak diketahui pada {task.name} di {vm.name}: {e}. Mencoba VM lain...", file=sys.stderr)
        
        # Logika Retry/Failover
        attempts += 1
        alt = choose_alternative(tried)
        if alt is None or attempts >= max_retries:
            # Tidak ada VM alternatif atau batas percobaan tercapai, keluar
            print(f"Gagal mengeksekusi {task.name} setelah {attempts} percobaan.", file=sys.stderr)
            break
        
        current_vm = alt
        # Lanjutkan ke iterasi berikutnya (coba di VM alternatif)

    # Rekam hasil, termasuk yang gagal
    assigned_vm_name = current_vm.name if final_exec_time > 0 else "FAILED"
    
    # Finalisasi timestamps jika gagal
    if start_time is None: start_time = datetime.now()
    if finish_time is None: finish_time = datetime.now()

    results_list.append({
        "index": task.id,
        "task_name": task.name,
        "vm_assigned": assigned_vm_name,
        "start_time": start_time,
        "exec_time": final_exec_time,
        "finish_time": finish_time,
        "wait_time": final_wait_time
    })

# --- Paska-proses & Metrik ---
# Fungsi write_results_to_csv dan calculate_and_print_metrics sudah baik,
# tidak ada perubahan signifikan selain memastikan penggunaan VM_T.

def write_results_to_csv(results_list: list):
    """Menulis hasil eksekusi ke file CSV."""
    if not results_list:
        print("Tidak ada hasil untuk ditulis ke CSV.", file=sys.stderr)
        return

    # Urutkan berdasarkan index tugas asli
    results_list.sort(key=lambda x: x['index'])
    headers = ["index", "task_name", "vm_assigned", "start_time", "exec_time", "finish_time", "wait_time"]
    formatted_results = []
    
    # Ambil waktu mulai minimum untuk menghitung waktu relatif (rel_start, rel_finish)
    try:
        min_start = min(item['start_time'] for item in results_list)
    except ValueError:
        min_start = datetime.now()

    for r in results_list:
        new_r = r.copy()
        # Konversi waktu absolut ke waktu relatif (detik)
        new_r['start_time'] = (r['start_time'] - min_start).total_seconds()
        new_r['finish_time'] = (r['finish_time'] - min_start).total_seconds()
        formatted_results.append(new_r)

    # Urutkan kembali berdasarkan waktu mulai relatif
    formatted_results.sort(key=lambda item: item['start_time'])
    try:
        with open(RESULTS_FILE, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(formatted_results)
        print(f"\nData hasil eksekusi disimpan ke {RESULTS_FILE}")
    except IOError as e:
        print(f"Error menulis ke CSV {RESULTS_FILE}: {e}", file=sys.stderr)

def calculate_and_print_metrics(results_list: list, vms: list[VM_T], total_schedule_time: float):
    """Menghitung dan mencetak metrik kinerja penjadwalan."""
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
    
    # Makespan dihitung dari waktu total eksekusi task (schedule_end - schedule_start)
    makespan = total_schedule_time
    
    # Metrik Load Balancing dan Resource
    vm_exec_times = success_df.groupby('vm_assigned')['exec_time'].sum()
    
    # Pastikan semua VM ada di vm_exec_times untuk perhitungan imbalance
    for vm in vms:
        if vm.name not in vm_exec_times:
            vm_exec_times[vm.name] = 0.0

    max_load = vm_exec_times.max()
    min_load = vm_exec_times.min()
    avg_load = vm_exec_times.mean()
    
    # Degree of Imbalance: (Max Load - Min Load) / Avg Load
    imbalance_degree = (max_load - min_load) / avg_load if avg_load > 0 else 0
    
    # Resource Utilization
    total_cores = sum(vm.cpu_cores for vm in vms)
    total_available_cpu_time = makespan * total_cores
    resource_utilization = total_cpu_time / total_available_cpu_time if total_available_cpu_time > 0 else 0

    print("\n--- Hasil ---")
    print(f"Total Tugas Selesai             : {num_tasks}")
    print(f"Makespan (Waktu Total Schedule) : {makespan:.4f} detik")
    print(f"Throughput                      : {num_tasks / makespan:.4f} tugas/detik")
    print(f"Total CPU Time (Eksekusi Net)   : {total_cpu_time:.4f} detik")
    print(f"Total Wait Time (Semaphore)     : {total_wait_time:.4f} detik")
    print(f"Average Execution Time          : {avg_exec_time:.4f} detik")
    print(f"Average Wait Time (Semaphore)   : {avg_wait_time:.4f} detik")
    print(f"Imbalance Degree                : {imbalance_degree:.4f} (Ideal: 0)")
    print(f"Resource Utilization (CPU)      : {resource_utilization:.4%}")

# --- Main ---
async def main():
    # Inisialisasi list VM dari spesifikasi
    vms = [VM_T(name, spec['ip'], spec['cpu'], spec['ram_gb']) for name, spec in VM_SPECS.items()]
    
    # Load Tasks
    tasks = load_tasks(DATASET_FILE)
    if not tasks:
        print("Tidak ada tugas untuk dijadwalkan. Keluar.", file=sys.stderr)
        return

    tasks_dict = {task.id: task for task in tasks}
    vms_dict = {vm.name: vm for vm in vms}
    
    # VM default jika penugasan PDCoEA gagal atau tidak lengkap
    default_vm_name = list(vms_dict.keys())[0]

    # PDCoEA scheduling
    print("\n--- Memulai Penjadwalan PDCoEA ---")
    best_assignment = pdcoea_scheduler(tasks, vms,
                                           population_size=POPULATION_SIZE,
                                           generations=GENERATIONS)
    print("--- Penjadwalan Selesai ---")

    # Finalisasi Penugasan (memastikan semua tugas memiliki VM)
    final_assignments = {}
    for task in tasks:
        vm_name = best_assignment.get(task.id, default_vm_name)
        # Tambahkan validasi jika VM name dari PDCoEA tidak ada
        if vm_name not in vms_dict:
            vm_name = default_vm_name
        final_assignments[task.id] = vm_name


    print("\nPenugasan Tugas Terbaik Ditemukan (Sampel):")
    for i in range(min(10, len(tasks))):
        print(f"  - Tugas {tasks[i].name} (ID: {tasks[i].id}) -> {final_assignments[tasks[i].id]}")
    if len(tasks) > 10:
        print("  - ... dst.")

    results_list = []
    # Semaphore untuk membatasi jumlah eksekusi paralel (sesuai core CPU) per VM
    vm_semaphores = {vm.name: asyncio.Semaphore(vm.cpu_cores) for vm in vms}

    # Eksekusi Asinkron
    async with httpx.AsyncClient() as client:
        all_task_coroutines = []
        for task_id, vm_name in final_assignments.items():
            task = tasks_dict[task_id]
            init_vm = vms_dict[vm_name] # VM awal sesuai hasil PDCoEA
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
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nPenjadwalan dihentikan oleh pengguna.")