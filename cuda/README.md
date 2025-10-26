# Parallelization Report — Sobel Edge Detection with AVX2

## Team Information
-   **Team ID:** MyLittleCUDA
-   **Class:** K3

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
Tugas ini membahas penerapan paralelisasi pada algoritma deteksi tepi Sobel dengan menggunakan CUDA (Compute Unified Device Architecture). Tujuannya adalah untuk meningkatkan kinerja pengolahan citra dengan memanfaatkan ribuan thread pemrosesan paralel yang tersedia pada GPU NVIDIA. Deteksi tepi Sobel adalah operasi lokal (membutuhkan data 3x3 di sekitar piksel), menjadikannya kandidat ideal untuk paralelisasi data-level di mana setiap piksel dapat dihitung secara independen dan simultan.

## 2. Theory: Parallelizable Operations
Operasi yang dapat diparalelkan dan alasannya:
1. Pixel-by-pixel convolution
    - Proses konvolusi Sobel untuk setiap piksel bersifat independen.
    - Setiap thread CUDA dapat ditugaskan untuk menghitung Sobel dan gradien magnitude dari satu piksel, memungkinkan paralelisme masif (sesuai jumlah piksel gambar).
2. Gradient magnitude dan thresholding
    - Perhitungan magnitude gradien dan penerapan thresholding juga dapat diproses secara paralel, karena setiap piksel dapat dihitung secara terpisah.
3. Image I/O (optional parallel)
    - Tidak dilakukan paralelisasi pada I/O (loadJPG dan saveJPG) karena operasi ini dikerjakan oleh CPU menggunakan OpenCV dan memiliki overhead yang signifikan, sehingga tidak memberikan keuntungan kinerja saat diparalelkan di GPU.
4. Koefisien Kernel
    - Matriks kernel Gx​ dan Gy​ bersifat konstan dan kecil. Dalam implementasi CUDA, data ini dimuat ke Constant Memory GPU, yang memastikan akses data yang sangat cepat oleh semua thread kernel.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Untuk implementasi CUDA, kami memetakan setiap piksel dalam image ke satu thread CUDA. Strategi ini memaksimalkan pemanfaatan GPU dengan membagi pekerjaan piksel ke ratusan hingga ribuan thread yang berjalan bersamaan.

**Pendekatan Implementasi:**
1. **Kernel Init**: Fungsi __global__ void sobel_kernel(...) didefinisikan untuk dijalankan di GPU.
2. **Thread Mapping**:
    - Setiap thread diidentifikasi menggunakan blockIdx.x atau blockIdx.y dan threadIdxx atau threadIdx.y untuk mendapatkan koordinat piksel (x, y).
    - Jumlah block dan thread per block diatur untuk menutupi seluruh dimensi image. (misal: block 16x16)

3. **Data Transfer**: Gambar ditransfer antar CPU dan GPU
    - Data dari image input (in.p) ditransfer dari host (CPU) ke device (GPU) dengan cudaMemcpy(d_in, ..., cudaMemcpyHostToDevice)
    - Kernel Gx dan Gy disalin ke constant memory dengan cudaMemcpyToSymbol sebelum eksekusi kernel
    - Setelah komputasi, hasil output (d_out) ditransfer kembali ke host (out.p) menggunakan cudaMemcpy(out.p.data(), ..., cudaMemcpyDeviceToHost)

4. **Synchronization**: cudaDeviceSynchronize() dipanggil setelah pemanggilan kernel untuk memastikan semua thread GPU telah selesai sebelum hasil dibaca kembali ke host.

### 3.2 Code Modifications

#### 3.2.1 Inisialisasi Array Sobel
**Serial Version:**
```cpp
int Gx[3][3] = {{-1, 0, 1}, {-2, 0, 2}, {-1, 0, 1}};
int Gy[3][3] = {{1, 2, 1}, {0, 0, 0}, {-1, -2, -1}};
```

**Parallel Version:**
```cpp
__constant__ int Gx[9];
__constant__ int Gy[9];

int Gx_data[] = {-1,0,1,-2,0,2,-1,0,1};
int Gy_data[] = {1,2,1,0,0,0,-1,-2,-1};
cudaMemcpyToSymbol(Gx, Gx_data, 9*sizeof(int));
cudaMemcpyToSymbol(Gy, Gy_data, 9*sizeof(int));
```

#### 3.2.2 Loop Perhitungan Piksel
**Serial Version:**
```cpp
for(int y=1; y<in.h-1; y++)
    for(int x=1; x<in.w-1; x++)
    {
        int sx=0, sy=0;
        for(int ky=-1; ky<=1; ky++)
            for(int kx=-1; kx<=1; kx++)
            {
                int px = in.at(x+kx, y+ky);
                sx += px * Gx[ky+1][kx+1];
                sy += px * Gy[ky+1][kx+1];
            }
        out.at(x,y) = std::sqrt(sx*sx + sy*sy);
    }
```

**Parallel Version:**
```cpp
__global__ void sobel_kernel(int in_w, int in_h, const unsigned char *in_data,
                             int mode, int n_thresholds, const int *thresholds,
                             unsigned char *out_data) 
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if(x<1 || x>=in_w-1 || y<1 || y>=in_h-1) return;

    int sx=0, sy=0;
    for(int ky=-1; ky<=1; ky++)
        for(int kx=-1; kx<=1; kx++)
        {
            int px = in_data[(y+ky)*in_w + (x+kx)];
            sx += px * Gx[(ky+1)*3 + (kx+1)];
            sy += px * Gy[(ky+1)*3 + (kx+1)];
        }
    int g = sqrtf(float(sx*sx + sy*sy));
    out_data[y*in_w + x] = g;
}
```

#### 3.2.3 Memory Handling
**Serial Version:**
Menggunakan std::vector di host (CPU), tidak ada copy ke device (GPU)

**Parallel Version:**
```cpp
unsigned char *d_in, *d_out;
int *d_thresh = nullptr;

cudaMalloc(&d_in, img_size);
cudaMalloc(&d_out, img_size);
if(!thresholds.empty()) cudaMalloc(&d_thresh, thresh_size);

cudaMemcpy(d_in, in.p.data(), img_size, cudaMemcpyHostToDevice);
if(!thresholds.empty())
    cudaMemcpy(d_thresh, thresholds.data(), thresh_size, cudaMemcpyHostToDevice);

sobel_kernel<<<grid, block>>>(in.w, in.h, d_in, mode, thresholds.size(), d_thresh, d_out);
cudaDeviceSynchronize();

cudaMemcpy(out.p.data(), d_out, img_size, cudaMemcpyDeviceToHost);
```

#### 3.2.4 Parallel Execution
**Serial Version:**
Perhitungan secara sekuensial di CPU

**Parallel Version:**
```cpp
dim3 block(16,16);
dim3 grid((in.w+15)/16, (in.h+15)/16);
sobel_kernel<<<grid, block>>>(...);
cudaDeviceSynchronize();
```

## 4. Results and Evaluation

### 4.1 Correctness
hasil output dari CUDA identik dengan versi serial di semua mode  (n = 0, n = 1, dan n > 1).

Example (replace with actual images):

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
![input](/test_cases/view.jpg) | ![serial](/public/for-cuda/serial-view.jpg) | ![parallel](/public/for-cuda/cuda-view.jpg) |

### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 1               | 16                   | 1                | 18              |
| fish.jpg   | 210             | 1827                 | 134              | 2171            |
| lion.jpg   | 15              | 203                  | 21               | 239             |
| snake.jpg  | 16              | 195                  | 20               | 231             |
| view.jpg   | 36              | 445                  | 44               | 525             |

#### Parallel Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 7               | 0                    | 1                | 8               |
| fish.jpg   | 172             | 7                    | 131              | 310             |
| lion.jpg   | 13              | 0                    | 14               | 27              |
| snake.jpg  | 21              | 0                    | 16               | 37              |
| view.jpg   | 35              | 1                    | 33               | 69              |


### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes

- Perhitungan efisiensi didasarkan pada eksekusi paralel dengan jumlah core NVIDIA GeForce GTX 1650 sebanyak 896 core.

| Image Name | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
| ---------- | ---------------- | ------------------ | ------- | ---------- |
| birds.jpg  | 18               | 8                  | 2.25    | 0.0025     |
| fish.jpg   | 2171             | 310                | 7.00    | 0.0070     |
| lion.jpg   | 239              | 27                 | 8.85    | 0.0098     |
| snake.jpg  | 231              | 37                 | 6.78    | 0.0075     |
| view.jpg   | 525              | 69                 | 7.60    | 0.0084     |


## 5. Discussion
- What worked well in your parallelization approach?
Pendekatan paralelisasi menggunakan CUDA bekerja sangat efektif karena seluruh operasi konvolusi Sobel dapat dijalankan secara massively parallel pada ribuan core GPU.
Setiap thread GPU bertanggung jawab atas satu piksel output, sehingga seluruh piksel gambar dapat diproses secara serentak.
Penggunaan constant memory (__constant__) untuk matriks kernel Sobel (Gx dan Gy) mempercepat akses data karena nilai kernel dibaca berulang kali oleh semua thread dan tersimpan di cache khusus yang cepat.
Selain itu, konfigurasi block (16×16) dan grid yang menyesuaikan ukuran gambar memungkinkan distribusi kerja GPU yang efisien tanpa perlu pembagian manual seperti pada CPU multithreading.

- What challenges did you face (data distribution, communication, synchronization)? 
Tantangan utama terdapat pada manajemen memori antara host (CPU) dan device (GPU). Sebelum kernel GPU dijalankan, data citra (piksel) harus disalin dari host ke device menggunakan cudaMemcpy(). Proses ini menimbulkan overhead, terutama untuk gambar berukuran besar, karena transfer data antar-memori relatif lambat dibanding komputasi GPU. Selain itu, penanganan batas piksel perlu diatur agar thread yang berada di tepi gambar tidak membaca indeks di luar rentang memori. 

- Did you notice any overhead, and how did it affect performance?  
Ya, terdapat beberapa overhead penting yang memengaruhi performa:
    1. Memory Transfer Overhead : proses cudaMemcpy() antara host dan device bisa menjadi bottleneck jika ukuran citra sangat besar.
    2. Kernel Launch Overhead : setiap kali kernel dijalankan, CUDA memerlukan waktu untuk menyiapkan grid dan block thread, meskipun kecil.
    3. Device Synchronization : pemanggilan cudaDeviceSynchronize() menunggu seluruh thread GPU selesai, yang dapat memperlambat jika kernel sangat ringan (gambar kecil).

Namun, karena GPU memiliki ratusan atau ribuan core yang dapat berjalan paralel, overhead tersebut relatif kecil dibandingkan peningkatan kecepatan untuk citra besar. Secara keseluruhan, waktu komputasi GPU jauh lebih efisien dibanding CPU.


## 6. Conclusion
Berdasarkan hasil pengujian pada Tabel 4.2 dan 4.3, implementasi CUDA Sobel Edge Detection menunjukkan peningkatan performa yang signifikan dibanding versi serial CPU. Versi serial membutuhkan waktu pemrosesan antara 200–1800 ms, sementara versi CUDA mampu menurunkannya hingga 0–7 ms pada bagian processing. Peningkatan paling mencolok terjadi pada citra beresolusi besar seperti fish.jpg dan view.jpg, dengan speedup mencapai lebih dari 7x.

GPU sangat unggul untuk beban komputasi yang besar karena mampu memproses ribuan piksel secara bersamaan, sedangkan CPU bekerja secara sekuensial. Namun, efisiensi absolut masih rendah (sekitar 0.007–0.009) karena jumlah core GPU (896) jauh lebih banyak dibanding workload yang bisa dimaksimalkan oleh kernel Sobel berukuran kecil. Selain itu, waktu transfer data host-device menjadi faktor pembatas utama ketika ukuran citra kecil.

Secara keseluruhan, pendekatan CUDA terbukti sangat efektif untuk parallel image processing, terutama ketika ukuran citra cukup besar untuk menutupi overhead transfer memori dan sinkronisasi. Metode ini juga menjaga akurasi hasil karena logika Sobel tetap sama seperti versi serial, hanya mekanisme komputasinya yang dialihkan ke GPU.

## 7. Additional Notes (Optional)
Performa mungkin dapat ditingkatkan lebih lanjut dengan menggunakan:

- Shared memory untuk menyimpan tile piksel dalam satu block, agar mengurangi akses global memory.
- Ukuran block (32×32) dapat diuji sebagai alternatif untuk memaksimalkan occupancy GPU.


## 8. References
- https://docs.nvidia.com/cuda/

## 9. How to Run

### Compile
```bash
cd cuda
nvcc cuda.cu -o cuda `pkg-config --cflags --libs opencv4`
```

### Run
```bash
./cuda n input.jpg output.jpg > output.txt
```
n = 0 → gradient magnitude

n = 1 → binary threshold

n > 1 → multi-level threshold
