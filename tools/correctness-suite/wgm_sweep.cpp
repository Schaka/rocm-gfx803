// Force every rocBLAS solution that applies to a problem, by index, and compare
// it with a CPU product in double. fp32 and fp64, all four transposes, 17
// shapes from 1x1x1 to 2048x2048x1. On gfx803 this is the check for the
// Tensile assembly kernels with WorkGroupMapping > 1, which the default
// solution of a few shapes alone does not reach.
//
// Run it without the SGEMM shim (`env -u LD_PRELOAD`), so that rocBLAS's own
// kernels run. WGMSWEEP_EXTRA=FILE adds the solution indices listed in FILE,
// WGMSWEEP_ONLY=1 runs only those, and WGMSWEEP_ATOMICS=1 allows atomics, which
// the GlobalSplitU > 1 assembly solutions need.
//
// Usage: wgm_sweep [reps] [types: s,d,sd] [ops: NN,NT,TN,TT]
// Output CSV: type,op,M,K,N,solution_index,status,bad_reps,total_reps
//
// From https://github.com/spy1134/rocm-gfx803 (MIT, Copyright (c) 2026 spy1134),
// tools/gate/blas/wgmsweep.cpp.
#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <hip/hip_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
#include <string>
#include <algorithm>

#define CHECK_HIP(x) do { hipError_t e = (x); if (e != hipSuccess) { \
    fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

struct Shape { int M, K, N; };
static const Shape SHAPES[] = {
    {1,1,1},{8,8,8},{32,32,32},{37,91,613},{64,64,512},{100,100,100},{129,129,129},
    {256,256,256},{513,513,513},{768,768,3072},{1024,1024,1024},{1,2048,2048},
    {2048,2048,1},{800,40,72},{72,800,40},{1000,300,1500},{1500,64,1000},
};

template <typename T>
static int run(rocblas_handle h, char tA, char tB, const Shape& s, int reps, const char* tname) {
    const int M = s.M, K = s.K, N = s.N;
    rocblas_datatype dt = sizeof(T) == 4 ? rocblas_datatype_f32_r : rocblas_datatype_f64_r;
    rocblas_operation oA = tA == 'T' ? rocblas_operation_transpose : rocblas_operation_none;
    rocblas_operation oB = tB == 'T' ? rocblas_operation_transpose : rocblas_operation_none;
    int lda = tA == 'T' ? K : M, ldb = tB == 'T' ? N : K, ldc = M;
    size_t ae = (size_t)M * K, be = (size_t)K * N, ce = (size_t)M * N;
    std::vector<T> ha(ae), hb(be), hc(ce);
    std::vector<double> ref(ce);
    T *da, *db, *dc;
    CHECK_HIP(hipMalloc(&da, ae * sizeof(T))); CHECK_HIP(hipMalloc(&db, be * sizeof(T)));
    CHECK_HIP(hipMalloc(&dc, ce * sizeof(T)));
    T alpha = 1, beta = 0;
    rocblas_int n = 0;
    rocblas_gemm_ex_get_solutions(h, oA, oB, M, N, K, &alpha, da, dt, lda, db, dt, ldb, &beta,
        dc, dt, ldc, dc, dt, ldc, dt, rocblas_gemm_algo_solution_index, 0, nullptr, &n);
    std::vector<rocblas_int> sols(n);
    rocblas_gemm_ex_get_solutions(h, oA, oB, M, N, K, &alpha, da, dt, lda, db, dt, ldb, &beta,
        dc, dt, ldc, dc, dt, ldc, dt, rocblas_gemm_algo_solution_index, 0, sols.data(), &n);
    // Solutions named in WGMSWEEP_EXTRA are forced too, whether or not the selection tables offer them
    // for this size; rocBLAS checks their predicates (canSolve) and refuses the ones that do not apply.
    if (getenv("WGMSWEEP_ONLY")) { sols.clear(); n = 0; }  // only the listed solutions
    if (const char* ex = getenv("WGMSWEEP_EXTRA")) {
        FILE* f = fopen(ex, "r"); int v;
        while (f && fscanf(f, "%d", &v) == 1)
            if (std::find(sols.begin(), sols.end(), v) == sols.end()) sols.push_back(v);
        if (f) fclose(f);
        n = (rocblas_int)sols.size();
    }
    for (auto& v : ha) v = (T)((rand() % 1000) / 1000.0 - 0.5);
    for (auto& v : hb) v = (T)((rand() % 1000) / 1000.0 - 0.5);
    CHECK_HIP(hipMemcpy(da, ha.data(), ae * sizeof(T), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(db, hb.data(), be * sizeof(T), hipMemcpyHostToDevice));
    for (int nn = 0; nn < N; nn++)
        for (int m = 0; m < M; m++) {
            double acc = 0;
            for (int k = 0; k < K; k++) {
                double a = tA == 'T' ? ha[(size_t)m * lda + k] : ha[(size_t)k * lda + m];
                double b = tB == 'T' ? hb[(size_t)k * ldb + nn] : hb[(size_t)nn * ldb + k];
                acc += a * b;
            }
            ref[(size_t)nn * ldc + m] = acc;
        }
    int broken = 0;
    for (int i = 0; i < n; i++) {
        int bad_runs = 0; bool inap = false; size_t first_bad = (size_t)-1;
        for (int r = 0; r < reps; r++) {
            CHECK_HIP(hipMemset(dc, 0xff, ce * sizeof(T)));  // NaN fill: an unwritten tile shows
            rocblas_status st = rocblas_gemm_ex(h, oA, oB, M, N, K, &alpha, da, dt, lda, db, dt, ldb,
                &beta, dc, dt, ldc, dc, dt, ldc, dt, rocblas_gemm_algo_solution_index, sols[i], 0);
            if (st != rocblas_status_success) { inap = true; break; }
            CHECK_HIP(hipDeviceSynchronize());
            CHECK_HIP(hipMemcpy(hc.data(), dc, ce * sizeof(T), hipMemcpyDeviceToHost));
            double tol_a = sizeof(T) == 4 ? 0.05 : 1e-9, tol_r = sizeof(T) == 4 ? 1e-2 : 1e-9;
            size_t nbad = 0;
            for (size_t e = 0; e < ce; e++) {
                double ea = fabs((double)hc[e] - ref[e]);
                if (!(ea <= tol_a) && !(ea / (fabs(ref[e]) + 1e-6) <= tol_r)) { if (!nbad) first_bad = e; nbad++; }
            }
            if (nbad) bad_runs++;
        }
        const char* status = inap ? "inapplicable" : (bad_runs ? "broken" : "clean");
        if (inap && getenv("WGMSWEEP_EXTRA")) continue;
        printf("%s,%c%c,%d,%d,%d,%d,%s,%d,%d", tname, tA, tB, M, K, N, sols[i], status, bad_runs, inap ? 0 : reps);
        if (bad_runs) printf(",first_bad m=%zu n=%zu", first_bad % ldc, first_bad / ldc);
        printf("\n");
        fflush(stdout);
        if (bad_runs) broken++;
    }
    hipFree(da); hipFree(db); hipFree(dc);
    return broken;
}

int main(int argc, char** argv) {
    int reps = argc > 1 ? atoi(argv[1]) : 3;
    std::string types = argc > 2 ? argv[2] : "sd";
    std::string ops = argc > 3 ? argv[3] : "NN,NT,TN,TT";
    rocblas_handle h; rocblas_create_handle(&h);
    // GlobalSplitU > 1 assembly kernels need atomics (their DeterministicMode predicate)
    if (getenv("WGMSWEEP_ATOMICS")) rocblas_set_atomics_mode(h, rocblas_atomics_allowed);
    printf("type,op,M,K,N,solution_index,status,bad_reps,total_reps\n");
    for (char t : types)
        for (size_t p = 0; p + 1 < ops.size(); p += 3)
            for (const Shape& s : SHAPES) {
                if (t == 's') run<float>(h, ops[p], ops[p + 1], s, reps, "s");
                else run<double>(h, ops[p], ops[p + 1], s, reps, "d");
            }
    rocblas_destroy_handle(h);
    fprintf(stderr, "WGMSWEEP DONE\n");
    return 0;
}
