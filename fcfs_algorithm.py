def run_fcfs(tasks_data):
    """
    Mengimplementasikan algoritma FCFS.
    tasks_data: list of (id, arrival_time, burst_time)
    """
    # Urutkan tugas berdasarkan waktu kedatangan (Arrival Time)
    tasks_data.sort(key=lambda x: x[1])

    completion_time = 0
    results = []

    for id, arrival, burst in tasks_data:
        # Waktu mulai (Start Time) adalah maksimum antara waktu kedatangan dan waktu completion sebelumnya
        start_time = max(completion_time, arrival)
        completion_time = start_time + burst
        turnaround_time = completion_time - arrival
        waiting_time = turnaround_time - burst

        results.append({
            'id': id,
            'arrival': arrival,
            'burst': burst,
            'start': start_time,
            'completion': completion_time,
            'turnaround': turnaround_time,
            'waiting': waiting_time
        })

    total_waiting = sum(r['waiting'] for r in results)
    avg_waiting = total_waiting / len(results)

    return avg_waiting, results

if __name__ == '__main__':
    # Contoh penggunaan
    data = [('T1', 0, 10), ('T2', 1, 5), ('T3', 2, 8), ('T4', 3, 3)]
    avg_w, res = run_fcfs(data)
    print("--- FCFS Results ---")
    print(f"Average Waiting Time: {avg_w:.2f}")
    # print(res)    