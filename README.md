PDC Assignment 2413645

Sequential CPU (OpenSSL)
g++ -O3 sequential/mining_cpu.cpp -lcrypto -o sequential/mining_cpu
./sequential/mining_cpu --mode mine --difficulty 16
./sequential/mining_cpu --mode fixed --count 262144 --difficulty 16

OpenMP (OpenSSL)
g++ -O3 -fopenmp openmp/mining_openmp.cpp -lcrypto -o openmp/mining_openmp
./openmp/mining_openmp --mode mine --difficulty 16 --threads 2 --schedule static
./openmp/mining_openmp --mode fixed --count 262144 --difficulty 16 --threads 2 --schedule static

Results
results/benchmark.csv
results/seq_runs.txt
results/openmp_runs.txt
results/fw_runs.txt
