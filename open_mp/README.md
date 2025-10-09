# Parallelization Report — Sobel Edge Detection with OpenMP

## Team Information

-   **Team ID:** MyLittleCUDA
-   **Class:**K3

### Members

| Name                   | Student ID |
| ---------------------- | ---------- |
| Andrew Tedjapratama    | 13523148   |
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

Tujuan tugas ini adalah melakukan paralelisasi algoritma Sobel Edge Detection pada citra grayscale menggunakan OpenMP, yang berfokus pada pemanfaatan shared memory parallelism. Program membaca gambar input (.jpg), menghitung gradien intensitas pixel menggunakan kernel Sobel, dan menulis kembali hasilnya ke gambar output. Tujuan paralelisasi adalah mempercepat proses konvolusi pixel-by-pixel pada gambar berukuran besar dengan membagi pekerjaan antar thread di CPU.

OpenMP kali ini digunakan sebagai pendekatan paralelisme dengan shared-memory untuk membagi pekerjaan per-pixel dan per-row di dalam satu mesin multicore, memanfaatkan threads tanpa komunikasi antar proses (distributed memory) seperti pada OpenMPI.

## 2. Theory: Parallelizable Operations

Operasi yang dapat diparalelkan dan alasannya:

1. Pixel-by-pixel convolution

    - Perhitungan gradien Sobel untuk setiap pixel independen dari pixel lain (hanya butuh 3×3 tetangga lokal).
    - Cocok untuk loop-level parallelism dengan OpenMP (#pragma omp parallel for).

2. Gradient magnitude dan thresholding

-   Setelah gradien dihitung, tiap pixel dapat diproses secara independen untuk thresholding atau quantization (multi-level).

3. Image I/O (optional parallel)

-   Load (imread) dan Save (imwrite) menggunakan OpenCV tidak signifikan untuk paralelisasi, tapi transformasi data (array ke cv::Mat dan sebaliknya) bisa di-loop-parallel untuk sedikit mempercepat proses.

## 3. Code Changes and Implementation

### 3.1 Parallelization Strategy

Pendekatan yang digunakan adalah loop-level parallelism menggunakan shared memory.
Semua threads memiliki akses ke memori gambar yang sama, sehingga tidak ada komunikasi antar proses seperti di MPI.

-   OpenMP secara otomatis membagi iterasi loop pixel antar thread melalui #pragma omp parallel for.
-   Variabel lokal seperti sx, sy, g, dan idx bersifat private untuk setiap thread.
-   Parallelism diaktifkan terutama pada fungsi sobel() dan sedikit pada loadJPG() serta saveJPG() untuk mempercepat proses.

### 3.2 Code Modifications

#### 3.2.1 Serial vs Parallel Loop

**Serial Version:**

```cpp
// Serial version loop
for (int y = 1; y < in.h - 1; y++) {
    for (int x = 1; x < in.w - 1; x++) {
        ...
    }
}
```

**Parallel Version:**

```cpp
// Parallel version with MP
#pragma omp parallel for collapse(2) schedule(static)
for (int y = 1; y < in.h - 1; y++)
    for (int x = 1; x < in.w - 1; x++) {
        int sx = 0, sy = 0;
        for (int ky = -1; ky <= 1; ky++)
            for (int kx = -1; kx <= 1; kx++) {
                int px = in.at(x + kx, y + ky);
                sx += px * Gx[ky + 1][kx + 1];
                sy += px * Gy[ky + 1][kx + 1];
            }
        int g = std::sqrt(sx * sx + sy * sy);
        ...
    }

```

-   collapse(2) → menggabungkan dua loop (y, x) menjadi satu loop besar agar distribusi load antar thread lebih merata.

-   schedule(static) → membagi pekerjaan secara merata antar thread tanpa overhead penjadwalan dinamis.

#### 3.2.2 Parallel I/O Sections

Agar lebih cepat dan efisien meskipun sedikit, konversi antara array dan cv::Mat juga di-paralelkan di I/O:

```cpp
#pragma omp parallel for
for (int y = 0; y < mat.rows; y++)
    for (int x = 0; x < mat.cols; x++)
        img.at(x, y) = mat.at<uchar>(y, x);
```

#### 3.2.3 Threshold Handling

Logika thresholding tidak berubah, namun tetap dijalankan dalam loop paralel:

```cpp
if (mode == 0)
    out.at(x, y) = (g > 255) ? 255 : g;
else if (mode == 1)
    out.at(x, y) = (g > thresholds[0]) ? 0 : 255;
else {
    int idx = 0;
    while (idx < thresholds.size() && g > thresholds[idx]) idx++;
    out.at(x, y) = (255 * idx) / thresholds.size();
}
```

## 4. Results and Evaluation

### 4.1 Correctness

Hasil output dari OpenMP identik dengan versi serial di semua mode (n = 0, n = 1, dan n > 1).

| Input Image                    | Serial Output                             | Parallel Output                         |
| ------------------------------ | ----------------------------------------- | --------------------------------------- |
| ![input](/test_cases/lion.jpg) | ![serial](/public/for-mp/serial-lion.jpg) | ![parallel](/public/for-mp/mp-lion.jpg) |

### 4.2 Performance Comparison
Seluruh pengujian performa dilakukan pada mode 2 (multi-level threshold).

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
| birds.jpg  | 2           | 7               | 5                    | 3                | 15              |
|            | 4           | 8               | 3                    | 4                | 15              |
|            | 8           | 9               | 2                    | 4                | 15              |
| fish.jpg   | 2           | 128             | 627                  | 61               | 816             |
|            | 4           | 129             | 395                  | 45               | 569             |
|            | 8           | 117             | 269                  | 43               | 429             |
| lion.jpg   | 2           | 12              | 63                   | 16               | 91              |
|            | 4           | 12              | 31                   | 20               | 63              |
|            | 8           | 13              | 21                   | 22               | 56              |
| snake.jpg  | 2           | 27              | 67                   | 40               | 134             |
|            | 4           | 25              | 33                   | 45               | 103             |
|            | 8           | 25              | 29                   | 43               | 97              |
| view.jpg   | 2           | 44              | 146                  | 37               | 227             |
|            | 4           | 37              | 80                   | 31               | 148             |
|            | 8           | 39              | 63                   | 32               | 134             |


### 4.3 Speedup and Efficiency

-   **Speedup** = Serial Time / Parallel Time
-   **Efficiency** = Speedup / Number of Processes

| Image Name | Cores | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
| ---------- | ----- | ---------------- | ------------------ | ------- | ---------- |
| birds.jpg  | 2     | 27               | 15                 | 1.80    | 0.90       |
|            | 4     | 27               | 15                 | 1.80    | 0.45       |
|            | 8     | 27               | 15                 | 1.80    | 0.23       |
| fish.jpg   | 2     | 2443             | 816                | 2.99    | 1.50       |
|            | 4     | 2443             | 569                | 4.29    | 1.07       |
|            | 8     | 2443             | 429                | 5.69    | 0.71       |
| lion.jpg   | 2     | 253              | 91                 | 2.78    | 1.39       |
|            | 4     | 253              | 63                 | 4.02    | 1.01       |
|            | 8     | 253              | 56                 | 4.52    | 0.56       |
| snake.jpg  | 2     | 275              | 134                | 2.05    | 1.02       |
|            | 4     | 275              | 103                | 2.67    | 0.67       |
|            | 8     | 275              | 97                 | 2.84    | 0.36       |
| view.jpg   | 2     | 590              | 227                | 2.60    | 1.30       |
|            | 4     | 590              | 148                | 3.99    | 1.00       |
|            | 8     | 590              | 134                | 4.40    | 0.55       |

## 5. Discussion

### What worked well:

Paralelisasi Sibel Detection menggunakan OpenMP terbukti efektif dalam meningkatkan kinerja di semua citra yang diuji. Untuk citra yang lebih besar (misalnya, fish.jpg, view.jpg), total waktu eksekusi berkurang hingga 5,7 kali lipat pada 8 core, menunjukkan skalabilitas yang kuat dan distribusi beban yang efisien. Namun, untuk citra yang lebih kecil seperti birds.jpg, overhead manajemen utas mendominasi, sehingga menghasilkan sedikit atau bahkan tidak ada peningkatan kecepatan.

Dalam beberapa kasus (misalnya, fish.jpg, lion.jpg), efisiensinya melebihi 1,0, yang dapat terjadi karena operasi I/O yang tumpang tindih dan manfaat lokalitas cache ketika working set berada di cache L2/L3. Namun, seiring bertambahnya jumlah thread, manfaatnya berkurang karena saturasi bandwidth memori. Penjadwalan statis tetap optimal karena kernel Sobel menghitung pekerjaan seragam per piksel.

Secara keseluruhan, OpenMP memberikan akselerasi yang signifikan dengan perubahan kode yang minimal, menunjukkan keunggulan paralelisme shared memory.

Dalam tabel berikut, disediakan short *Performance Graph Summary - Speedup vs Core Count* (dibulatkan 1 angka dibelakang koma) untuk setiap gambar dengan jumlah core berbeda, untuk lebih mudah membandingkan efektivitas paralelisasi.
| Cores | birds | fish | lion | snake | view |
| ----- | ----- | ---- | ---- | ----- | ---- |
| 2     | 1.8   | 3.0  | 2.8  | 2.0   | 2.6  |
| 4     | 1.8   | 4.3  | 4.0  | 2.7   | 4.0  |
| 8     | 1.8   | 5.7  | 4.5  | 2.8   | 4.4  |


### Challenges:

-   False sharing antar cache line saat banyak thread menulis berdekatan.
-   Penurunan efisiensi di gambar kecil (overhead thread > waktu komputasi).
-   Memory bandwidth menjadi bottleneck pada gambar besar.

### Overhead:

Kecil dibanding MPI karena tanpa komunikasi, tapi thread management tetap ada — terutama saat jumlah thread terlalu banyak untuk workload kecil.

## 6. Conclusion

Paralelisasi algoritma Sobel Edge Detection menggunakan OpenMP terbukti efektif dalam meningkatkan performa program secara signifikan. Hasil pengujian menunjukkan bahwa untuk citra berukuran besar seperti fish.jpg dan view.jpg, waktu eksekusi total dapat dipercepat hingga 5,7× dengan 8 core, dengan efisiensi berkisar antara 0,5–1,0~ tergantung ukuran citra. 

Namun, untuk citra berukuran kecil seperti birds.jpg, overhead manajemen thread dan pembagian tugas yang terlalu halus menyebabkan peningkatan performa yang minim.  Secara umum, OpenMP memberikan akselerasi substansial dengan perubahan kode yang relatif kecil dibandingkan versi serial,  menunjukkan bahwa pendekatan shared-memory parallelism sangat efektif untuk workload pixel-level seperti Sobel Edge Detection.

Trade-off utama terdapat pada penurunan efisiensi ketika jumlah thread melebihi ukuran workload yang ideal, serta potensi bottleneck pada bandwidth memori saat jumlah core tinggi.  Secara keseluruhan, hasil ini memperlihatkan bahwa OpenMP adalah solusi yang efisien dan scalable untuk pemrosesan berbasis CPU multicore.

## 7. Additional Notes (Optional)

-   Bisa dikombinasikan dengan MPI (Hybrid Model) untuk cluster multi-node.
-   Uji variasi schedule(dynamic) dapat meningkatkan load balancing untuk gambar tidak seragam.
-   Selain schedule(static) dan collapse(2), beberapa variasi pragma seperti schedule(guided) dan schedule(static) telah diuji.
Hasil pengujian menunjukkan bahwa untuk workload Sobel yang relatif seragam per-pixel, schedule(static) memberikan performa paling cepat (dan juga lebih rendah overhead dibanding dynamic), walaupun perbedaannya hanya sedikit dalam waktu eksekusi.

## 8. References

https://www.openmp.org/resources/tutorials-articles/
https://610yilingliu.github.io/2020/07/15/ScheduleinOpenMP/
https://www.geeksforgeeks.org/installation-guide/openmp-introduction-with-installation-guide/

## 9. How to Run

### Compile

```bash
cd open_mp
g++ mp.cpp -fopenmp -o mp `pkg-config --cflags --libs opencv4`
```

### Run

```bash
./mp n input.jpg output.jpg > output.txt
```

n = 0 → gradient magnitude

n = 1 → binary threshold

n > 1 → multi-level threshold

### Control number of threads

```bash
export OMP_NUM_THREADS=4

# or

OMP_NUM_THREADS=4 ./mp 0 ../test_cases/fish.jpg output.jpg > output.txt
```

Contoh Langsung (Tambahan)
```bash
(Compile Serial) g++ mp.cpp -fopenmp -o mp `pkg-config --cflags --libs opencv4`
(Compile Parallel) ./mp 0 ../test_cases/lion.jpg out.jpg > out.txt
(Langsung) OMP_NUM_THREADS=4 ./mp 2 ../test_cases/lion.jpg output1.jpg > output1.txt
(Manual) export OMP_NUM_THREADS=4
```