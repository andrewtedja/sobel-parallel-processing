# Parallelization Report — Sobel Edge Detection with OpenMPI

## Team Information
- **Team ID: MyLittleCUDA**  
- **Class: K3**  

### Members
| Name                      | Student ID |
|---------------------------|------------|
| Andrew Tedjapratama       | 13523142   |
| Muhammad Farrel Wibowo    | 13523153   |
| Theo Kurniady             | 13523154   |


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
Strategi melibatkan pembagian baris ke tiap MPI process (chunk = rows / size).
Rank 0 mengeksekusi baris 0 sampai chunk-1, rank 1 mengeksekusi baris berikutnya sampau chunk-2, dst.
Rank selain 0 mengirim hasil lokal (local_result) kembali ke rank 0 menggunakan MPI_Send. Rank 0 menerima menggunakan MPI_Recv dan menggabungkan ke result.

### 3.2 Code Modifications


## 4. Results and Evaluation

### 4.1 Correctness
Program versi paralel mampu menghasilkan gambar yang sama dengan serial. Contoh di bawah adalah perbandingan gambar input, serial dengan jml threshold = 6 dan paralel MPI dengan mode 6.

Contoh:

| Input Image | Serial Output | Parallel Output |
|-------------|---------------|-----------------|
| ![input](/test_cases/birds.jpg) | ![serial](/results/serial-6.jpg) | ![parallel](/results/mpi-6.jpg) |


### 4.2 Performance Comparison

#### Serial Version
| Image Name | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 1               | 19                    | 2                | 22              |
| fish.jpg |                 |                       |                  |                 |
| lion.jpg |                 |                       |                  |                 |

#### Parallel Version
| Image Name | Core Number | Input Time (ms) | Processing Time (ms) | Output Time (ms) | Total Time (ms) |
|------------|-------------|-----------------|-----------------------|------------------|-----------------|
| birds.jpg | 2           |                 |                       |                  |                 |
| birds.jpg | 4           |                 |                       |                  |                 |
| birds.jpg | 8           |                 |                       |                  |                 |
| fish.jpg | 2           |                 |                       |                  |                 |
| fish.jpg | 4           |                 |                       |                  |                 |
| fish.jpg | 8           |                 |                       |                  |                 |



### 4.3 Speedup and Efficiency
- **Speedup** = Serial Time / Parallel Time  
- **Efficiency** = Speedup / Number of Processes  



## 5. Discussion
- What worked well in your parallelization approach?  
- What challenges did you face (data distribution, communication, synchronization)?  
- Did you notice any overhead, and how did it affect performance?  



## 6. Conclusion
Summarize your findings:  
- Was parallelization effective?  
- Did it improve performance significantly?  
- Any tradeoffs between computation speed and communication overhead?  



## 7. Additional Notes (Optional)
- Suggestions for further improvement (e.g., using hybrid MPI + OpenMP).  
- Observations for different input sizes (small vs large images).  
- Any optimizations beyond the basic parallelization.  



## 8. References
List any references you used (books, lecture notes, research papers, or online sources).



## 9. How to Run
How to run the programs (compiling and running process must atleast)