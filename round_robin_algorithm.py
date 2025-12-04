from collections import deque

def run_round_robin(tasks_data, quantum=3):
    """
    Mengimplementasikan algoritma Round Robin.
    tasks_data: list of (id, arrival_time, burst_time)
    quantum: time slice/jatah waktu
    """
    tasks = sorted([list(t) + [t[2], 0] for t in tasks_data], key=lambda x: x[1])
    # Format tugas: [id, arrival, burst_original, burst_remaining, completion_time]

    queue = deque()
    current_time = 0
    completed_tasks = []
    task_index = 0

    while len(completed_tasks) < len(tasks):
        # 1. Tambahkan tugas baru yang sudah tiba ke queue
        while task_index < len(tasks) and tasks[task_index][1] <= current_time:
            queue.append(tasks[task_index])
            task_index += 1

        if queue:
            task = queue.popleft()
            burst_remaining = task[3]

            # 2. Eksekusi tugas
            execution_time = min(burst_remaining, quantum)
            current_time += execution_time
            task[3] -= execution_time

            # 3. Tambahkan tugas baru yang tiba selama eksekusi
            while task_index < len(tasks) and tasks[task_index][1] <= current_time:
                queue.append(tasks[task_index])
                task_index += 1

            # 4. Cek penyelesaian
            if task[3] == 0:
                task[4] = current_time # Completion Time
                completed_tasks.append(task)
            else:
                queue.append(task) # Masukkan kembali ke akhir antrian
        else:
            # Jika queue kosong, dan masih ada tugas yang belum tiba
            if task_index < len(tasks):
                current_time = tasks[task_index][1]
            else:
                break # Semua tugas selesai/diproses

    # Hitung metrik
    total_waiting = 0
    for task in completed_tasks:
        id, arrival, burst_original, burst_remaining, completion_time = task
        turnaround_time = completion_time - arrival
        waiting_time = turnaround_time - burst_original
        total_waiting += waiting_time

    avg_waiting = total_waiting / len(completed_tasks) if completed_tasks else 0

    return avg_waiting, completed_tasks

if __name__ == '__main__':
    # Contoh penggunaan
    data = [('T1', 0, 10), ('T2', 1, 5), ('T3', 2, 8), ('T4', 3, 3)]
    avg_w, res = run_round_robin(data, quantum=3)
    print("--- Round Robin Results (Q=3) ---")
    print(f"Average Waiting Time: {avg_w:.2f}")
    # print(res)    