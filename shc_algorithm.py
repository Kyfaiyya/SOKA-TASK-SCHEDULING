import random

def create_initial_solution(size=4):
    """Contoh: solusi adalah urutan 4 tugas (permutasi)"""
    solution = list(range(1, size + 1))
    random.shuffle(solution)
    return solution

def evaluate_solution(solution):
    """
    Fungsi fitness (contoh: semakin besar fitness, semakin baik)
    Ini adalah fungsi placeholder, ganti dengan fungsi fitness masalah Anda.
    Misalnya, menghitung total waktu penyelesaian yang dinormalisasi.
    """
    # Nilai fitness acak berbasis urutan untuk contoh
    return sum(solution) * random.uniform(0.9, 1.1)

def get_neighbor(solution):
    """Menghasilkan solusi tetangga (swap 2 elemen secara acak)"""
    neighbor = solution[:]
    i, j = random.sample(range(len(neighbor)), 2)
    neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
    return neighbor

def run_shc(max_iterations=1000, solution_size=4):
    """Algoritma Stochastic Hill Climbing"""
    current_solution = create_initial_solution(solution_size)
    current_fitness = evaluate_solution(current_solution)
    
    best_solution = current_solution
    best_fitness = current_fitness
    
    for _ in range(max_iterations):
        neighbor = get_neighbor(current_solution)
        neighbor_fitness = evaluate_solution(neighbor)
        
        # Pindah ke solusi tetangga jika fitness-nya lebih baik
        if neighbor_fitness > current_fitness:
            current_solution = neighbor
            current_fitness = neighbor_fitness
            
            # Update solusi terbaik global
            if current_fitness > best_fitness:
                best_solution = current_solution
                best_fitness = current_fitness

    return best_fitness, best_solution

if __name__ == '__main__':
    best_f, best_s = run_shc()
    print("--- SHC Results ---")
    print(f"Best Fitness: {best_f:.2f}")
    print(f"Best Solution: {best_s}")