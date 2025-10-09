# Parallelization Report — Sobel Edge Detection with OpenMPI

## Team Information

-   **Team ID: MyLittleCUDA**
-   **Class: K3**

### Members

| Name                   | Student ID |
| ---------------------- | ---------- |
| Andrew Tedjapratama    | 13523142   |
| Muhammad Farrel Wibowo | 13523153   |
| Theo Kurniady          | 13523154   |

## List of Contents

1. [Introduction](#1-introduction)
2. [Theory: Parallelizable Operations](#2-theory-parallelizable-operations)
3. [Code Changes and Implementation](#3-code-changes-and-implementation)
4. [Results and Evaluation](#4-results-and-evaluation)
    - [Correctness](#41-correctness)
    - [Performance Comparison](#42-performance-comparison)
    - [Speedup and Efficiency](#43-speedup-and-efficiency)
5. [Discussion](#5-discussion)
6. [Conclusion](#6-conclusion)
7. [Additional Notes (Optional)](#7-additional-notes-optional)
8. [References](#8-references)
9. [How to Run](#9-how-to-run)

## 1. Introduction

Tujuan tugas ini adalah menerapkan Sobel edge detection pada citra grayscale yang telah diberikan dalam serial dengan parallelisasi menggunakan OpenMPI. Program membaca gambar input, menghitung gradien menggunakan kernel Sobel, dan menghasilkan gambar output dengan edge detection. Tujuan parallelisasi adalah mempercepat pemrosesan gambar besar dengan membagi pekerjaan antar beberapa proses MPI.

## 2. Theory: Parallelizable Operations

1. Pixel-by-pixel convolution menggunakan kernel Sobel: setiap pixel dapat dihitung independently, sehingga bisa dibagi per baris antar proses.

2. Gradient magnitude dan thresholding: setiap pixel independen, cocok untuk distribusi paralel.

3. Distribusi baris ke setiap rank memungkinkan setiap proses mengerjakan subset baris secara simultan.

4. Broadcast input image: meski ada overhead, diperlukan agar semua proses punya data citra penuh.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Dalam program dengan paralelisasi OpenMPI, gambar dipecah per baris dan didistribusi ke tiap proses (rank) compared to program serial yang menghitung semua pixel berurutan dalam 1 proses.

-   Rank 0 bertanggung jawab membagi data dan menggabungkan hasil dari semua rank, serta membaca gambar.

-   Rank lain (selain rank 0) menerima potongan data dengan halo. Halo digunakan untuk menyimpan baris (atau kolom) tambahan dari tetangga agar setiap rank tetap bisa menghitung konvolusi di tepi bagiannya dengan valid tanpa kehilangan konteks piksel sekitar.

### 3.2 Code Modifications

#### 3.2.1 Data Distribution

**Serial:** memakai 1 array penuh dari gambar yang langsung diproses (in), tidak butuh halo karena akses `in.at(x,y)` langsung

**MPI:** menghitung pembagian baris:

```cpp
   // MPI: hitung jumlah baris per rank
    int base = H / size;
    int rem  = H % size;
    int rows = base + (rank < rem ? 1 : 0);
    int start = (rank < rem) ? rank * (base+1) : rank * base + rem;

   // Halo
    int halo_up  = (start > 0) ? 1 : 0;
    int halo_down= (start + rows < H) ? 1 : 0;
    int recv_rows = rows + halo_up + halo_down;
```

Setiap proses dapat tambahan `halo_up` dan `halo_down`, sehingga total baris yang dikerjakan tiap rank adalah sejumlah `recv_rows`.

-   `base`: jumlah minimum baris tiap rank (dibagi rata)
-   `rem`: sisa baris yang tidak bisa dibagi rata (rem proses pertama dapat 1 baris tambahan)
-   `rows`: total baris yang dikerjakan tiap proses dengan rank tertentu
-   `start`: menghitung baris awal dari proses. Jika rank < rem, artinya dia di proses yang dapat baris tambahan, maka dihitung -> base+1. Jika tidak, dihitung pakai base + - offset rem (karena baris awal geser akibat sisa yang dialokasikan ke rank lain)

#### 3.2.2 Sobel Loop

**Serial**: loop seluruh baris dan kolom array

```cpp
for (int y = 1; y < in.h-1; y++)
    for (int x = 1; x < in.w-1; x++) {
        ...
        out.at(x,y) = val;
    }
```

**MPI**:
Loop berjalan di baris lokal (rows) yang sudah termasuk halo, tapi hasil disimpan hanya untuk baris yang benar-benar dimiliki proses.

```cpp
for (int y_local = halo_up; y_local < halo_up + rows; ++y_local)
    for (int x = 1; x < W - 1; ++x) {
        ...
        out_local[(y_local - halo_up) * W + x] = val;
    }
```

#### 3.2.3 Communication between Rank (MPI only)

Untuk serial, tidak ada komunikasi antar proses.

Untuk MPI:

`Rank 0`: kirim rows, start, dan potongan data ke tiap rank.
MPI_Send(ptr, send_rows \* W, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD);

`Rank != 0`: terima data potongan, calculate Sobel, lalu kirim hasil ke rank 0.
MPI_Recv(local.data(), recv_rows \* W, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

**Langkah**:

1. Broadcast ukuran gambar

```cpp

int W = 0, H = 0;
if (rank == 0) { W = in.w; H = in.h; }
MPI_Bcast(&W, 1, MPI_INT, 0, MPI_COMM_WORLD);
MPI_Bcast(&H, 1, MPI_INT, 0, MPI_COMM_WORLD);
```

2. Kirim potongan gambar (dari rank 0 ke tiap rank)

```cpp

if (rank == 0) {
        for (int r = 0; r < size; ++r) {
            int r_rows = base + (r < rem ? 1 : 0);
            int r_start = (r < rem) ? r * (base+1) : r * base + rem;
            int r_up = (r_start > 0) ? 1 : 0;
            int r_down = (r_start + r_rows < H) ? 1 : 0;
            int send_rows = r_rows + r_up + r_down;
            const unsigned char* ptr = in.p.data() + (r_start - r_up) * W;

            if (r == 0) {
                // simpan potongan untuk rank 0
                std::copy(ptr, ptr + send_rows * W, local.begin());
            } else {
                MPI_Send(&r_rows, 1, MPI_INT, r, 0, MPI_COMM_WORLD);
                MPI_Send(&r_start,1, MPI_INT, r, 0, MPI_COMM_WORLD);
                MPI_Send(ptr, send_rows * W, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD);
            }
        }
    }
```

3. Terima potongan gambar

```cpp
else {
// worker terima ingpo
int r_rows=0, r_start=0;
MPI_Recv(&r_rows, 1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
MPI_Recv(&r_start,1, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // bikin halo ama recv_rows
        halo_up  = (r_start > 0) ? 1 : 0;
        halo_down= (r_start + r_rows < H) ? 1 : 0;
        recv_rows = r_rows + halo_up + halo_down;
        local.resize(recv_rows * W);
        MPI_Recv(local.data(), recv_rows * W, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        // update local rows ama start
        rows = r_rows;
        start = r_start;

}
```

4. Kumpulkan hasil

```cpp

std::vector<unsigned char> out*local(rows * W, 0);
// merge ke rank 0
Image out;
if (rank == 0) {
   out.w = W; out.h = H; out.p.assign(W _ H, 0);
   if (rows > 0) std::copy(out_local.begin(), out_local.end(), out.p.begin() + start _ W);
   for (int r = 1; r < size; ++r) {
      int r*rows = 0, r_start = 0;
      MPI_Recv(&r_rows, 1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      MPI_Recv(&r_start,1, MPI_INT, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      if (r_rows > 0) {
         std::vector<unsigned char> tmp(r_rows * W);
         MPI_Recv(tmp.data(), r_rows * W, MPI_UNSIGNED_CHAR, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
         std::copy(tmp.begin(), tmp.end(), out.p.begin() + r_start * W);
      }
   }
} else {
   MPI_Send(&rows, 1, MPI_INT, 0, 1, MPI_COMM_WORLD);
   MPI_Send(&start,1, MPI_INT, 0, 1, MPI_COMM_WORLD);
   if (rows > 0) MPI_Send(out_local.data(), rows * W, MPI_UNSIGNED_CHAR, 0, 1, MPI_COMM_WORLD);
}
```

Inti pengumpulan hasil:

```cpp
// rank != 0
MPI_Send(out_local.data(), rows * W, MPI_UNSIGNED_CHAR, 0, 1, MPI_COMM_WORLD);

// rank 0
MPI_Recv(tmp.data(), r_rows * W, MPI_UNSIGNED_CHAR, r, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
```

#### 3.2.4 Thresholding (mode 0/1/2)

Bagian threshold tidak berubah banyak, hanya dibawa ke setiap proses untuk diterapkan di hasil Sobel.

#### 3.2.5 Timing Measurement

**Serial:** Waktu input, processing, output dicatat 1 kali.

**MPI:** Hanya rank 0 catat waktu input & output.

```cpp
if(rank==0) img=loadJPG(inputFile);
```

Waktu processing dihitung dari start hingga end seluruh proses (pakai barrier implicit di MPI_Finalize). Secara program & output sama.

## 4. Results and Evaluation

### 4.1 Correctness

Program versi paralel mampu menghasilkan gambar yang sama dengan serial. Contoh di bawah adalah perbandingan gambar input, serial dengan jml threshold = 3 dan paralel MPI dengan jml threshold = 3.

Contoh:

| Input Image                     | Serial Output                              | Parallel Output                              |
| ------------------------------- | ------------------------------------------ | -------------------------------------------- |
| ![input](/test_cases/birds.jpg) | ![serial](/public/for-mpi/serial-bird.jpg) | ![parallel](/public/for-mpi/mpi-birds-4.jpg) |

### 4.2 Performance Comparison

#### Serial Version

| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 2               | 23                   | 2                | 27              |
| fish.jpg   | 191             | 2053                 | 199              | 2443            |
| lion.jpg   | 13              | 223                  | 17               | 253             |
| snake.jpg  | 19              | 234                  | 22               | 275             |
| view.jpg   | 43              | 507                  | 40               | 590             |

#### Parallel Version

| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ----------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 2           | 44              | 20                   | 7                | 71              |
|            | 4           | 31              | 40                   | 3                | 74              |
|            | 8           | 11              | 111                  | 1                | 123             |
| fish.jpg   | 2           | 283             | 383                  | 119              | 773             |
|            | 4           | 286             | 244                  | 122              | 652             |
|            | 8           | 351             | 327                  | 129              | 807             |
| lion.jpg   | 2           | 96              | 95                   | 14               | 204             |
|            | 4           | 49              | 68                   | 22               | 139             |
|            | 8           | 36              | 123                  | 18               | 177             |
| snake.jpg  | 2           | 92              | 57                   | 15               | 164             |
|            | 4           | 52              | 87                   | 19               | 158             |
|            | 8           | 50              | 108                  | 21               | 179             |
| view.jpg   | 2           | 125             | 105                  | 31               | 261             |
|            | 4           | 130             | 93                   | 33               | 256             |
|            | 8           | 98              | 160                  | 34               | 292             |

### 4.3 Speedup and Efficiency

-   **Speedup** = Serial Time / Parallel Time
-   **Efficiency** = Speedup / Number of Processes

| Image Name | Cores | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
| ---------- | ----- | ---------------- | ------------------ | ------- | ---------- |
| birds.jpg  | 2     | 27               | 71                 | 0.38    | 0.19       |
|            | 4     | 27               | 74                 | 0.36    | 0.09       |
|            | 8     | 27               | 123                | 0.22    | 0.03       |
| fish.jpg   | 2     | 2443             | 773                | 3.16    | 1.58       |
|            | 4     | 2443             | 652                | 3.75    | 0.94       |
|            | 8     | 2443             | 807                | 3.03    | 0.38       |
| lion.jpg   | 2     | 253              | 204                | 1.24    | 0.62       |
|            | 4     | 253              | 139                | 1.82    | 0.46       |
|            | 8     | 253              | 177                | 1.43    | 0.18       |
| snake.jpg  | 2     | 275              | 164                | 1.68    | 0.84       |
|            | 4     | 275              | 158                | 1.74    | 0.44       |
|            | 8     | 275              | 179                | 1.54    | 0.19       |
| view.jpg   | 2     | 590              | 261                | 2.26    | 1.13       |
|            | 4     | 590              | 256                | 2.30    | 0.58       |
|            | 8     | 590              | 292                | 2.02    | 0.25       |

## 5. Discussion

-   What worked well in your parallelization approach?

    Distribusi baris yang dilakukan dengan membagi jumlah baris yang sama untuk setiap rank terlihat cukup efektif untuk gambar berukuran besar. Konvolusi per-pixel tetap parallel sehingga setiap proses dapat mengerjakan bagiannya tanpa konflik data.

-   What challenges did you face (data distribution, communication, synchronization)?

    1. Penanganan halo / padding exchange agar konvolusi tetap valid di batas baris.
    2. Load balancing pada gambar kecil tidak optimal, karena pembagian ke banyak core menghasilkan overhead yang lebih besar daripada waktu komputasi. Contohnya seperti test case birds.
    3. Komunikasi MPI (send/recv) menambah latensi yang cukup besar, terutama saat jumlah core bertambah.

-   Did you notice any overhead, and how did it affect performance?

    Overhead komunikasi jelas terlihat dari hasil benchmark: untuk gambar kecil, total waktu paralel lebih lambat daripada serial. Hal ini menunjukkan bahwa paralelisasi lebih menguntungkan hanya pada kasus data besar atau lebih dari batas tertentu.

## 6. Conclusion

Summarize your findings:

-   Was parallelization effective?

    Paralelisasi Sobel dengan MPI efektif hanya pada gambar besar. Pada gambar kecil, serial lebih efisien karena overhead komunikasi MPI mendominasi.

-   Did it improve performance significantly?

    Performa meningkat secara lumayan signifikan pada beberapa test case seperti fish yang mencapai speedup maksimal sebesar ~3.75x dengan 4 core.

-   Any tradeoffs between computation speed and communication overhead?

    Terdapat tradeoff yang jelas antara kecepatan komputasi dan overhead komunikasi. Walaupun paralelisasi membagi beban konvolusi ke banyak proses sehingga waktu komputasi berkurang pada gambar berukuran besar, hal ini menambah biaya komunikasi berupa distribusi data, pertukaran halo, dan pengumpulan hasil. Pada gambar kecil, overhead komunikasi lebih dominan sehingga versi paralel justru lebih lambat dibanding serial, sedangkan pada gambar besar beban komputasi yang tinggi mampu menutupi biaya komunikasi sehingga paralelisasi MPI memberikan speedup yang signifikan.

## 7. Additional Notes (Optional)

-   Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).

    Optimasi lebih lanjut mungkin dapat dilakukan dengan hybrid parallelization (MPI antar node + OpenMP dalam node) agar overhead komunikasi berkurang.

-   Observations for different input sizes (small vs large images).

    Load balancing mungkin bisa ditingkatkan dengan pembagian tugas berbasis dynamic scheduling ketimbang pembagian statis per baris.

## 8. References

1. https://www.open-mpi.org/doc/
2. https://www.virtualbox.org/

## 9. How to Run

### Serial

1. Compile

```bash
g++ -O2 sobel_serial.cpp -o sobel_serial `pkg-config --cflags --libs opencv4`
```

2. Run

```bash
time ./serial n input.jpg output.jpg > output.txt
```

dengan catatan n = jumlah threshold, n >= 0

### Paralel

1. Compile

```bash
mpic++ mpi.cpp -o mpi `pkg-config --cflags --libs opencv4`
```

2. Run

#### Versi Normal

```bash
mpirun -n 2 ./mpi n input.jpg output.jpg  > output.txt
```

catatan: pada contoh diatas, 2 adalah jumlah core dan n adalah mode.

#### Versi VM

##### Note:

Program akan dijalankan dengan beberapa VM. Pastikan sejumlah VM telah dibuat dengan jumlah core yang diinginkan. (Contoh: kalau ingin menggunakan 8 core, bisa pakai 2 core x 4 VM). Beberapa hal yang harus diperhatikan adalah:

-   Pastikan setiap VM memiliki file .cpp dan hasil compilenya.
-   VM master (yang ngerun) harus memiliki file bernama hostfile yang berisi ip address dan core dari VM yang akan digunakan untuk run.

    Contoh isi hostfile dari 2 core x 2 VM:

```bash
    192.168.56.101 slots=2
    192.168.56.102 slots=2
```

-   VM master bisa melakukan koneksi ssh pada semua VM lainnya tanpa dimintai password.

Tips: kalau ingin membuat banyak VM, buat satu dulu, setup VM nya, lalu linked clone sebanyak yang diinginkan (lebih ringan dari full clone).

Untuk run, jalankan:

```bash
mpirun --hostfile hostfile ./mpi n input.jpg output.jpg  > output.txt
```

catatan: n adalah mode
