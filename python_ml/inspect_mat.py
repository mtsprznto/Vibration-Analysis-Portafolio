import h5py

file_path = "../data/proc/HealthySignal_1_proc.mat"  # cambia por un archivo real

with h5py.File(file_path, "r") as f:
    # Listar las claves de nivel superior
    print("Top-level keys:", list(f.keys()))

    # Si existe 'proc', inspecciona dentro
    if "proc" in f:
        print("Keys inside 'proc':", list(f["proc"].keys()))

        # Mirar qué hay en 'acc' y 't'
        if "acc" in f["proc"]:
            acc = f["proc"]["acc"]
            print("acc shape:", acc.shape, "dtype:", acc.dtype)

        if "t" in f["proc"]:
            t = f["proc"]["t"]
            print("t shape:", t.shape, "dtype:", t.dtype)