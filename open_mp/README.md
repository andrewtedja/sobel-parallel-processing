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

````cpp
if (mode == 0)
    out.at(x, y) = (g > 255) ? 255 : g;
else if (mode == 1)
    out.at(x, y) = (g > thresholds[0]) ? 0 : 255;
else {
    int idx = 0;
    while (idx < thresholds.size() && g > thresholds[idx]) idx++;
    out.at(x, y) = (255 * idx) / thresholds.size();
}```

## 4. Results and Evaluation

### 4.1 Correctness

Hasil output dari OpenMP identik dengan versi serial di semua mode (n = 0, n = 1, dan n > 1).

Example (replace with actual images):

| Input Image                 | Serial Output                        | Parallel Output                          |
| --------------------------- | ------------------------------------ | ---------------------------------------- |
| ![input](path/to/input.jpg) | ![serial](path/to/serial_output.jpg) | ![parallel](path/to/parallel_output.jpg) |

### 4.2 Performance Comparison

#### Serial Version

| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| image1.jpg |                 |                      |                  |                 |
| image2.jpg |                 |                      |                  |                 |
| image3.jpg |                 |                      |                  |                 |

#### Parallel Version

| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | ----------- | --------------- | -------------------- | ---------------- | --------------- |
| image1.jpg | 2           |                 |                      |                  |                 |
| image1.jpg | 4           |                 |                      |                  |                 |
| image1.jpg | 8           |                 |                      |                  |                 |
| image2.jpg | 2           |                 |                      |                  |                 |
| image2.jpg | 4           |                 |                      |                  |                 |
| image2.jpg | 8           |                 |                      |                  |                 |

### 4.3 Speedup and Efficiency

-   **Speedup** = Serial Time / Parallel Time
-   **Efficiency** = Speedup / Number of Processes

## 5. Discussion

-   What worked well in your parallelization approach?
-   What challenges did you face (data distribution, communication, synchronization)?
-   Did you notice any overhead, and how did it affect performance?

## 6. Conclusion

Summarize your findings:

-   Was parallelization effective?
-   Did it improve performance significantly?
-   Any tradeoffs between computation speed and communication overhead?

## 7. Additional Notes (Optional)

-   Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).
-   Observations for different input sizes (small vs large images).
-   Any optimizations beyond the basic parallelization.

## 8. References

List any references you used (books, lecture notes, research papers, or online sources).

## 9. How to Run

How to run the programs (compiling and running process must atleast)
````
