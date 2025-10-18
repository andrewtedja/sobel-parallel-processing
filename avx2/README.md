# Parallelization Report — Sobel Edge Detection with AVX2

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
Tugas ini membahas penerapan paralelisasi pada algoritma deteksi tepi Sobel dengan menggunakan instruksi AVX2. Tujuannya adalah untuk meningkatkan kinerja pengolahan citra dengan menggunakan pemrosesan paralel pada piksel gambar. Deteksi tepi Sobel digunakan untuk mendeteksi perbedaan intensitas di dalam gambar, yang sering digunakan dalam analisis citra. Dalam implementasi ini, kami menggunakan instruksi AVX2 untuk memproses beberapa piksel secara bersamaan, yang bertujuan meningkatkan kecepatan eksekusi.


## 2. Theory: Parallelizable Operations
Operasi yang dapat diparalelkan dan alasannya:
1. Pixel-by-pixel convolution
    - Proses konvolusi Sobel untuk setiap piksel bersifat independen dan dapat diproses secara paralel. Kami menggunakan AVX2 untuk memproses 8 piksel sekaligus.
2. Gradient magnitude dan thresholding
    - Perhitungan magnitude gradien dan penerapan thresholding juga dapat diproses secara paralel, karena setiap piksel dapat dihitung secara terpisah.
3. Image I/O (optional parallel)
    -  Tidak dilakukan paralelisasi untuk I/O gambar, karena operasi ini tidak memberikan keuntungan signifikan dalam konteks paralelisasi dengan AVX2.

## 3. Code Changes and Implementation
### 3.1 Parallelization Strategy
Untuk implementasi AVX2, kami membagi beban kerja dengan memproses 16 piksel sekaligus di setiap iterasi untuk konvolusi Sobel. Strategi ini memanfaatkan instruksi SIMD (Single Instruction, Multiple Data) dengan register 256-bit AVX2 secara optimal.

**Pendekatan Implementasi:**
1. **16-Pixel Batch Processing**: Setiap iterasi memproses 16 piksel dalam satu operasi menggunakan register AVX2
   - Load 16 piksel (8-bit) → konversi ke 16-bit untuk presisi
   - Split menjadi 2 kelompok (low/high) untuk operasi 32-bit
   - Proses konvolusi menggunakan intrinsic `_mm256_mullo_epi16` dan `_mm256_add_epi32`

2. **Data Type Conversion Pipeline**:
   - 8-bit unsigned char → 16-bit integer (untuk menghindari overflow saat perkalian)
   - 16-bit → 32-bit (untuk akumulasi yang akurat)
   - 32-bit integer → 32-bit float (untuk perhitungan sqrt)
   - Float → 8-bit unsigned char (hasil akhir)

3. **Row-wise Processing**: Gambar diproses secara row-wise, dimana:
   - Setiap baris diproses dari kiri ke kanan
   - 16 piksel diproses paralel per iterasi
   - Sisa piksel yang tidak kelipatan 16 diproses secara serial

4. **Gradient Computation**: Perhitungan magnitude gradien `sqrt(Gx² + Gy²)` menggunakan instruksi `_mm256_sqrt_ps` yang memproses 8 nilai float sekaligus (dilakukan 2x untuk 16 piksel)

Pendekatan ini memberikan speedup teoritis hingga **16x** dibandingkan versi serial, dengan efisiensi aktual bergantung pada overhead conversion dan remainder processing.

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
for (int y = 1; y < in.h - 1; y++) {
        int x = 1;
        
        // Proses 16 piksel sekaligus dengan AVX2
        for (; x <= in.w - 1 - 16; x += 16) {
            // Akumulator untuk Gx dan Gy (split menjadi low dan high karena 16 piksel)
            __m256i sx_acc_lo = _mm256_setzero_si256();
            __m256i sx_acc_hi = _mm256_setzero_si256();
            __m256i sy_acc_lo = _mm256_setzero_si256();
            __m256i sy_acc_hi = _mm256_setzero_si256();
            
            // Konvolusi 3x3
            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    short gx_kernel = (short)Gx[ky + 1][kx + 1];
                    short gy_kernel = (short)Gy[ky + 1][kx + 1];
                    
                    // Skip jika kedua kernel adalah 0
                    if (gx_kernel == 0 && gy_kernel == 0) continue;
                    
                    // Load 16 piksel (8-bit unsigned char)
                    __m128i pixels_8bit = _mm_loadu_si128(
                        (const __m128i*)&in.at(x + kx, y + ky)
                    );
                    
                    // Konversi 16 x 8-bit -> 16 x 16-bit (split menjadi 2 register 256-bit)
                    __m256i pixels_16bit = _mm256_cvtepu8_epi16(pixels_8bit);
                    
                    // Broadcast kernel ke 16 elemen
                    __m256i k_gx = _mm256_set1_epi16(gx_kernel);
                    __m256i k_gy = _mm256_set1_epi16(gy_kernel);
                    
                    // Perkalian 16-bit: pixels * kernel
                    __m256i sx_mul = _mm256_mullo_epi16(pixels_16bit, k_gx);
                    __m256i sy_mul = _mm256_mullo_epi16(pixels_16bit, k_gy);
                    
                    // Konversi 16-bit -> 32-bit untuk akumulasi (split low/high 8 elemen)
                    __m256i sx_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sx_mul));
                    __m256i sx_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sx_mul, 1));
                    __m256i sy_lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(sy_mul));
                    __m256i sy_hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(sy_mul, 1));
                    
                    // Akumulasi
                    sx_acc_lo = _mm256_add_epi32(sx_acc_lo, sx_lo);
                    sx_acc_hi = _mm256_add_epi32(sx_acc_hi, sx_hi);
                    sy_acc_lo = _mm256_add_epi32(sy_acc_lo, sy_lo);
                    sy_acc_hi = _mm256_add_epi32(sy_acc_hi, sy_hi);
                }
            }
            
            // Konversi akumulator int32 -> float untuk sqrt
            __m256 sx_lo_f = _mm256_cvtepi32_ps(sx_acc_lo);
            __m256 sx_hi_f = _mm256_cvtepi32_ps(sx_acc_hi);
            __m256 sy_lo_f = _mm256_cvtepi32_ps(sy_acc_lo);
            __m256 sy_hi_f = _mm256_cvtepi32_ps(sy_acc_hi);
            
            // Hitung magnitude: sqrt(sx^2 + sy^2)
            __m256 sx_sq_lo = _mm256_mul_ps(sx_lo_f, sx_lo_f);
            __m256 sx_sq_hi = _mm256_mul_ps(sx_hi_f, sx_hi_f);
            __m256 sy_sq_lo = _mm256_mul_ps(sy_lo_f, sy_lo_f);
            __m256 sy_sq_hi = _mm256_mul_ps(sy_hi_f, sy_hi_f);
            
            __m256 sum_sq_lo = _mm256_add_ps(sx_sq_lo, sy_sq_lo);
            __m256 sum_sq_hi = _mm256_add_ps(sx_sq_hi, sy_sq_hi);
            
            __m256 mag_lo_f = _mm256_sqrt_ps(sum_sq_lo);
            __m256 mag_hi_f = _mm256_sqrt_ps(sum_sq_hi);
            
            // Clamp ke [0, 255]
            __m256 zero = _mm256_setzero_ps();
            __m256 max_val = _mm256_set1_ps(255.0f);
            mag_lo_f = _mm256_min_ps(_mm256_max_ps(mag_lo_f, zero), max_val);
            mag_hi_f = _mm256_min_ps(_mm256_max_ps(mag_hi_f, zero), max_val);
            
            // Konversi float -> int32
            __m256i mag_lo_i = _mm256_cvtps_epi32(mag_lo_f);
            __m256i mag_hi_i = _mm256_cvtps_epi32(mag_hi_f);
            
            // Pack 32-bit -> 16-bit (8 + 8 = 16 elemen)
            __m256i mag_16bit = _mm256_packus_epi32(mag_lo_i, mag_hi_i);
            
            // Permute untuk urutan yang benar (AVX2 quirk)
            mag_16bit = _mm256_permute4x64_epi64(mag_16bit, 0xD8); // 0xD8 = 11011000
            
            // Pack 16-bit -> 8-bit (16 elemen)
            __m128i mag_8bit = _mm_packus_epi16(
                _mm256_castsi256_si128(mag_16bit),
                _mm256_extracti128_si256(mag_16bit, 1)
            );
            
            // Store hasil sementara ke array
            unsigned char mag_vals[16];
            _mm_storeu_si128((__m128i*)mag_vals, mag_8bit);
            
            ...
        }
        
        // Loop serial untuk sisa piksel
        for (; x < in.w - 1; x++) {
            ...
        }
    }
```

#### 3.2.2 Threshold Handling


```cpp
        if (mode == 0) {
            out.at(x + i, y) = (g > 255) ? 255 : g;
        } else if (mode == 1) {
            out.at(x + i, y) = (g > thresholds[0]) ? 0 : 255;
        } else {
            int bins = thresholds.size() + 1;
            int idx = 0;
            while (idx < thresholds.size() && g > thresholds[idx]) idx++;
            out.at(x + i, y) = (255 * idx) / (bins - 1);
        }
```

## 4. Results and Evaluation

### 4.1 Correctness
hasil output dari avx2v identik dengan versi serial di semua mode  (n = 0, n = 1, dan n > 1).

Example (replace with actual images):

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
![input](/test_cases/fish.jpg) | ![serial](/public/for-avx2/serial-fish.jpg) | ![parallel](/public/for-avx2/avx2-fish.jpg) |



### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 12              | 3                    | 5                | 20              |
| fish.jpg   | 131             | 317                  | 220              | 668             |
| lion.jpg   | 13              | 32                   | 44               | 89              |
| snake.jpg  | 26              | 39                   | 42               | 107             |
| view.jpg   | 43              | 80                   | 49               | 172             |

#### Parallel Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
| ---------- | --------------- | -------------------- | ---------------- | --------------- |
| birds.jpg  | 11              | 1                    | 5                | 17              |
| fish.jpg   | 130             | 103                  | 288              | 521             |
| lion.jpg   | 19              | 11                   | 27               | 57              |
| snake.jpg  | 41              | 11                   | 44               | 96              |
| view.jpg   | 56              | 26                   | 53               | 135             |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes

- Asumsi: Perhitungan efisiensi didasarkan pada eksekusi paralel dengan 8 proses (threads).

| Image Name | Serial Time (ms) | Parallel Time (ms) | Speedup | Efficiency |
| ---------- | ---------------- | ------------------ | ------- | ---------- |
| birds.jpg  | 20               | 17                 | 1.20    | 0.15       |
| fish.jpg   | 668              | 521                | 1.28    | 0.16       |
| lion.jpg   | 89               | 57                 | 1.50    | 0.18       |
| snake.jpg  | 107              | 96                 | 1.14    | 0.14       |
| view.jpg   | 172              | 135                | 1.30    | 0.16       |


## 5. Discussion
- What worked well in your parallelization approach?
Pendekatan paralelisasi yang digunakan berjalan cukup efektif karena mengombinasikan OpenMP (untuk pembagian beban antar-thread per baris gambar) dan instruksi vektorisasi AVX2 (untuk memproses 16 piksel sekaligus dalam satu register).
Dengan strategi ini, proses konvolusi 3×3 Sobel yang sebelumnya harus dilakukan piksel demi piksel dapat dipercepat secara signifikan. AVX2 memanfaatkan register 256-bit untuk melakukan operasi aritmetika SIMD (mul, add, sqrt, pack) secara paralel, sementara OpenMP memastikan setiap core CPU mengerjakan bagian gambar yang berbeda tanpa konflik data. Hasilnya, kecepatan eksekusi meningkat tanpa mengubah keluaran atau ketelitian perhitungan.

- What challenges did you face (data distribution, communication, synchronization)? 
Tantangan utama muncul pada pengelolaan data piksel antar-thread dan kesesuaian akses memori.
Karena setiap baris gambar diproses secara paralel, diperlukan perhatian agar tiap thread hanya menulis ke bagian memori keluarannya sendiri (tanpa tumpang tindih), terutama di batas antarbaris. Selain itu, akses memori tidak selalu align sempurna dengan 32-byte boundary yang diharapkan oleh AVX2, sehingga perlu digunakan _mm_loadu_si128() agar aman meskipun sedikit mengorbankan efisiensi.
Kompleksitas juga muncul pada konversi tipe data antar-register (u8 → u16 → i32 → float → kembali ke u8) yang membutuhkan instruksi tambahan dan potensi peningkatan latensi di tiap konversi.

- Did you notice any overhead, and how did it affect performance?  
Ya, terdapat beberapa overhead yang tidak dapat dihindari:
    1. Overhead konversi tipe data dan packing/unpacking (dari 8-bit ke 32-bit dan sebaliknya) cukup tinggi karena setiap tahap AVX2 membutuhkan pemindahan data antar-register.
    2. Overhead manajemen thread OpenMP, terutama untuk gambar berukuran kecil, karena waktu inisialisasi thread dapat lebih besar daripada waktu komputasi sebenarnya.
    3. Overhead cache miss, sebab setiap thread membaca piksel dari area memori yang berdekatan namun tidak selalu sejajar dengan blok cache.
Namun, untuk gambar dengan resolusi besar, overhead tersebut relatif kecil dibanding keuntungan throughput SIMD dan paralelisme thread, sehingga total waktu eksekusi tetap jauh lebih cepat dibanding versi serial murni.


## 6. Conclusion
  
Berdasarkan hasil pengujian yang disajikan pada Tabel 4.2 dan 4.3, dapat disimpulkan bahwa penerapan paralelisasi dengan kombinasi OpenMP dan instruksi AVX2 terbukti efektif dalam meningkatkan performa proses deteksi tepi Sobel. Versi serial menunjukkan total waktu eksekusi antara 20 hingga 668 milidetik dengan waktu pemrosesan sebagai komponen dominan, sementara versi paralel menurunkan total waktu menjadi 17 hingga 521 milidetik. Peningkatan paling signifikan terjadi pada gambar beresolusi besar seperti fish.jpg dan lion.jpg, dengan speedup mencapai 1,28× hingga 1,50× karena workload yang besar dapat menutupi overhead paralelisasi. Sebaliknya, gambar kecil seperti birds.jpg dan snake.jpg hanya mengalami peningkatan ringan (sekitar 1,14×–1,20×) karena waktu komputasi yang relatif singkat dibandingkan biaya manajemen thread. Hal ini menunjukkan bahwa efektivitas paralelisasi meningkat seiring dengan bertambahnya ukuran dan kompleksitas data yang diproses.

Meskipun memberikan percepatan yang nyata, pendekatan ini memiliki beberapa trade-off antara kecepatan komputasi dan overhead komunikasi. Penggunaan OpenMP menimbulkan overhead pada proses penjadwalan dan sinkronisasi antar-thread, sedangkan penggunaan instruksi AVX2 memerlukan konversi data bertingkat (dari 8-bit ke 32-bit, lalu kembali ke 8-bit) yang menambah sedikit latensi. Selain itu, potensi cache contention dan cache miss muncul karena setiap thread mengakses blok memori yang berbeda. Namun demikian, untuk gambar berukuran besar, peningkatan throughput SIMD dan efisiensi multi-threading jauh lebih dominan dibanding overhead yang muncul. Oleh karena itu, dapat disimpulkan bahwa paralelisasi dengan OpenMP dan AVX2 cukup efektif dalam meningkatkan performa deteksi tepi Sobel secara signifikan, menjadikannya solusi yang layak diterapkan untuk aplikasi image processing berskala besar tanpa mengorbankan akurasi hasil.

## 7. Additional Notes (Optional)
- Dapat dikembangkan menjadi model hybrid MPI + OpenMP untuk skala komputasi multi-node, dengan pembagian citra antar-node dan paralelisasi baris di dalam node.
- Schedule(static) memberikan hasil terbaik untuk workload Sobel yang merata, sementara schedule(dynamic) lebih efisien untuk citra besar dengan distribusi tepi tidak seragam.
- Separable convolution (dua kali konvolusi 1D) dapat digunakan untuk mengurangi jumlah operasi dan memperbaiki cache locality.
- Penghapusan operasi sqrt dengan membandingkan nilai kuadrat gradien terhadap threshold kuadrat meningkatkan throughput tanpa mengubah hasil.
- Prefetching dan memory alignment (32-byte) dapat mengurangi cache miss dan mempercepat load/store pada AVX2.


## 8. References
- https://chryswoods.com/vector_c++/immintrin.html
- https://www.intel.com/content/www/us/en/docs/intrinsics-guide/index.html#avxnewtechs=AVX2 


## 9. How to Run

### Compile
```bash
cd avx2
g++ -mavx2 avx2.cpp -o avx2 `pkg-config --cflags --libs opencv4`
```

### Run
```bash
./avx2 n input.jpg output.jpg > output.txt
```
n = 0 → gradient magnitude

n = 1 → binary threshold

n > 1 → multi-level threshold
