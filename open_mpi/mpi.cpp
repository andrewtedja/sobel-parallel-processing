#include <mpi.h>
#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <chrono>

using namespace cv;
using namespace std;

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 4) {
        if (rank == 0) {
            cerr << "Usage:\n";
            cerr << "  mpirun -n P ./mpi 0 input.jpg output.jpg\n";
            cerr << "  mpirun -n P ./mpi 1 input.jpg output.jpg\n";
            cerr << "  mpirun -n P ./mpi n input.jpg output.jpg t1 t2 ... tM\n";
            cerr << "  (If no t1..tM provided and n>=2, thresholds are auto-generated same as serial)\n";
        }
        MPI_Finalize();
        return -1;
    }

    int mode = stoi(argv[1]);
    string input_file = argv[2];
    string output_file = argv[3];

    // --- THRESHOLD PARSING (only on rank 0) ---
    vector<int> thresholds;
    if (mode >= 2) {
        if (rank == 0) {
            // if user provided extra args, treat them as explicit thresholds
            if (argc > 4) {
                for (int i = 4; i < argc; i++) {
                    thresholds.push_back(stoi(argv[i]));
                }
            } else {
                // no thresholds provided: auto-generate exactly like serial:
                // for n = mode, create thresholds at (255*i)/n for i=1..n-1
                for (int i = 1; i < mode; i++) {
                    thresholds.push_back((255 * i) / mode);
                }
            }
            sort(thresholds.begin(), thresholds.end());
        }
        // Broadcast thresholds size and values to all ranks
        int tsize = (int)thresholds.size();
        MPI_Bcast(&tsize, 1, MPI_INT, 0, MPI_COMM_WORLD);
        if (rank != 0) thresholds.resize(tsize);
        if (tsize > 0) {
            MPI_Bcast(thresholds.data(), tsize, MPI_INT, 0, MPI_COMM_WORLD);
        }
    }

    Mat input_img;
    auto start_input = chrono::high_resolution_clock::now();
    if (rank == 0) {
        input_img = imread(input_file, IMREAD_GRAYSCALE);
        if (input_img.empty()) {
            cerr << "Error: cannot open input image.\n";
            MPI_Abort(MPI_COMM_WORLD, -1);
        }
    }

    // broadcast ukuran gambar
    int rows, cols;
    if (rank == 0) {
        rows = input_img.rows;
        cols = input_img.cols;
    }
    MPI_Bcast(&rows, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&cols, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // siapkan buffer untuk seluruh image (pada rank != 0)
    if (rank != 0) input_img = Mat(rows, cols, CV_8UC1);
    MPI_Bcast(input_img.data, rows * cols, MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);
    auto end_input = chrono::high_resolution_clock::now();

    // distribusi baris (row-wise)
    int chunk = rows / size;
    int start_row = rank * chunk;
    int end_row = (rank == size - 1) ? rows : (rank + 1) * chunk;
    cerr << "Rank " << rank << " mengerjakan baris " << start_row << " sampai " << end_row-1 << endl;

    Mat local_result = Mat::zeros(end_row - start_row, cols, CV_8UC1);

    auto start_proc = chrono::high_resolution_clock::now();

    // kernel Sobel (note Gy order matches serial: vertical)
    int Gx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    int Gy[3][3] = {{1,2,1},{0,0,0},{-1,-2,-1}};

    for (int i = start_row; i < end_row; i++) {
        for (int j = 0; j < cols; j++) {
            if (i == 0 || j == 0 || i == rows - 1 || j == cols - 1) {
                local_result.at<uchar>(i - start_row, j) = 0;
                continue;
            }
            int gx = 0, gy = 0;
            for (int m = -1; m <= 1; m++) {
                for (int n = -1; n <= 1; n++) {
                    int pixel = input_img.at<uchar>(i + m, j + n);
                    gx += Gx[m+1][n+1] * pixel;
                    gy += Gy[m+1][n+1] * pixel;
                }
            }
            int grad = (int) std::sqrt((double)gx*gx + (double)gy*gy);
            grad = std::min(255, std::max(0, grad));

            if (mode == 0) {
                local_result.at<uchar>(i - start_row, j) = (unsigned char)grad;
            } else if (mode == 1) {
                local_result.at<uchar>(i - start_row, j) = (grad > 128 ? 0 : 255);
            } else {
                // multi-threshold: make levels exactly like serial version
                int bins = (int)thresholds.size() + 1;
                vector<int> levels(bins);
                if (bins == 1) {
                    levels[0] = 0;
                } else {
                    for (int k = 0; k < bins; k++) {
                        levels[k] = (255 * k) / (bins - 1);
                    }
                }
                int idx = 0;
                while (idx < (int)thresholds.size() && grad > thresholds[idx]) idx++;
                local_result.at<uchar>(i - start_row, j) = (unsigned char)levels[idx];
            }
        }
    }

    auto end_proc = chrono::high_resolution_clock::now();

    // gabung hasil ke rank 0
    Mat result;
    if (rank == 0) result = Mat(rows, cols, CV_8UC1);

    if (rank == 0) {
        local_result.copyTo(result.rowRange(start_row, end_row));
        for (int r = 1; r < size; r++) {
            int r_start = r * chunk;
            int r_end = (r == size - 1) ? rows : (r+1)*chunk;
            int r_rows = r_end - r_start;
            Mat recv_chunk(r_rows, cols, CV_8UC1);
            MPI_Recv(recv_chunk.data, r_rows*cols, MPI_UNSIGNED_CHAR, r, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            recv_chunk.copyTo(result.rowRange(r_start, r_end));
        }
    } else {
        MPI_Send(local_result.data, local_result.rows*cols, MPI_UNSIGNED_CHAR, 0, 0, MPI_COMM_WORLD);
    }

    auto start_out = chrono::high_resolution_clock::now();
    if (rank == 0) {
        imwrite(output_file, result);
    }
    auto end_out = chrono::high_resolution_clock::now();

    if (rank == 0) {
        double input_time = chrono::duration<double, milli>(end_input - start_input).count();
        double proc_time = chrono::duration<double, milli>(end_proc - start_proc).count();
        double out_time = chrono::duration<double, milli>(end_out - start_out).count();

        std::cout << "================ Sobel Edge Detection ================\n";
        std::cout << "Program Type : MPI Parallel\n";
        std::cout << "------------------------------------------------------\n";
        std::cout << "Mode         : " << mode << "\n";
        if (!thresholds.empty()) {
            std::cout << "Threshold(s) : ";
            for (auto t : thresholds) std::cout << t << " ";
            std::cout << "\n";
        }
        std::cout << "------------------------------------------------------\n";
        std::cout << "Timing (ms)\n";
        std::cout << "  Input      : " << input_time  << "\n";
        std::cout << "  Processing : " << proc_time   << "\n";
        std::cout << "  Output     : " << out_time << "\n";
        std::cout << "======================================================\n";
    }

    MPI_Finalize();
    return 0;
}
