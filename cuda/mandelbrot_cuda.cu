#include <cuda_runtime.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>

struct Imagem {
    int width = 4096, height = 4096, max_iter = 1000;
    double re_min = -2.0, re_max = 1.0;
    double im_min = -1.5, im_max = 1.5;
};

struct Configuracao {
    Imagem imagem;
    std::string caso = "padrao";
    std::filesystem::path pasta_saida = "resultados/cuda";
    int bloco_x = 16, bloco_y = 16;
    bool escrever = true, aquecer = false;
    bool medir_fbc = false;
};

struct Tempos {
    double setup_ms = 0.0, total_ms = 0.0, io_ms = 0.0;
    float kernel_ms = 0.0f, d2h_ms = 0.0f;
};

struct Balanceamento {
    unsigned long long ciclos_min = 0, ciclos_max = 0;
    double fator = 0.0;
};

// Cada thread calcula um pixel, seguindo a ordem das operações da serial v2.
static __device__ inline void calcular_pixel(int32_t *count, const Imagem &imagem) {
    unsigned int px = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= (unsigned int)imagem.width || py >= (unsigned int)imagem.height) return;

    // O produto arredondado separadamente evita a contração em FMA na GPU.
    double c_real = imagem.re_min + __dmul_rn((double)px / imagem.width,
                                               imagem.re_max - imagem.re_min);
    double c_imag = imagem.im_max - __dmul_rn((double)py / imagem.height,
                                               imagem.im_max - imagem.im_min);
    double z_real = 0.0, z_imag = 0.0;
    int iter = 0;
    while (iter < imagem.max_iter) {
        double z_real_sq = __dmul_rn(z_real, z_real);
        double z_imag_sq = __dmul_rn(z_imag, z_imag);
        if (z_real_sq + z_imag_sq > 4.0) break;

        double novo_z_imag = __dmul_rn(2.0 * z_real, z_imag) + c_imag;
        z_real = z_real_sq - z_imag_sq + c_real;
        z_imag = novo_z_imag;
        iter++;
    }
    count[(size_t)py * imagem.width + px] = iter;
}

__global__ void calcular_mandelbrot(int32_t *count, Imagem imagem) {
    calcular_pixel(count, imagem);
}

__global__ void calcular_mandelbrot_fbc(int32_t *count, Imagem imagem,
                                        unsigned long long *ciclos_blocos) {
    bool lider = threadIdx.x == 0 && threadIdx.y == 0;
    unsigned long long inicio = 0;
    if (lider) inicio = clock64();
    __syncthreads();

    // Mesmo fora da imagem, a thread volta de calcular_pixel e alcança a barreira.
    calcular_pixel(count, imagem);
    __syncthreads();
    if (lider) {
        unsigned long long fim = clock64();
        size_t id = (size_t)blockIdx.y * gridDim.x + blockIdx.x;
        ciclos_blocos[id] = fim - inicio;
    }
}

static void mostrar_uso(const char *programa) {
    printf("Uso: %s [opcoes]\n"
           "  --case padrao|cavalos   Regiao do plano (padrao: vista completa)\n"
           "  --width N --height N    Dimensoes da imagem (padrao: 4096 x 4096)\n"
           "  --max-iter N            Limite de iteracoes (padrao: 1000 ou 5000)\n"
           "  --block-x N --block-y N Dimensoes do bloco (padrao: 16 x 16)\n"
           "  --output-dir PASTA      Destino do .bin e do .ppm (padrao: resultados/cuda)\n"
           "  --no-write              Mede o calculo e a copia D2H sem gerar arquivos\n"
           "  --warmup                Aquece a GPU no mesmo processo antes da medicao\n"
           "  --fbc                   Mede ciclos por bloco para o fator de balanceamento\n"
           "  --help                  Mostra esta ajuda\n", programa);
}

static int inteiro_positivo(const std::string &opcao, const char *texto) {
    char *fim;
    errno = 0;
    long valor = strtol(texto, &fim, 10);
    if (errno == ERANGE || fim == texto || *fim != '\0' || valor <= 0 || valor > INT_MAX) {
        throw std::invalid_argument(opcao + " exige um inteiro positivo.");
    }
    return (int)valor;
}

static Configuracao ler_argumentos(int argc, char *argv[]) {
    Configuracao config;
    int max_iter = 0;
    for (int i = 1; i < argc; i++) {
        std::string opcao = argv[i];
        if (opcao == "--no-write") {
            config.escrever = false;
            continue;
        }
        if (opcao == "--warmup") {
            config.aquecer = true;
            continue;
        }
        if (opcao == "--fbc") {
            config.medir_fbc = true;
            continue;
        }
        if (i + 1 >= argc || argv[i + 1][0] == '\0' || std::string(argv[i + 1]).rfind("--", 0) == 0) {
            throw std::invalid_argument("Opcao invalida ou sem valor: " + opcao);
        }
        const char *valor = argv[++i];
        if (opcao == "--case") config.caso = valor;
        else if (opcao == "--width") config.imagem.width = inteiro_positivo(opcao, valor);
        else if (opcao == "--height") config.imagem.height = inteiro_positivo(opcao, valor);
        else if (opcao == "--max-iter") max_iter = inteiro_positivo(opcao, valor);
        else if (opcao == "--block-x") config.bloco_x = inteiro_positivo(opcao, valor);
        else if (opcao == "--block-y") config.bloco_y = inteiro_positivo(opcao, valor);
        else if (opcao == "--output-dir") config.pasta_saida = valor;
        else throw std::invalid_argument("Opcao desconhecida: " + opcao);
    }

    Imagem &imagem = config.imagem;
    if (config.caso == "cavalos") {
        double cx = -0.743643887, cy = 0.131825904;
        double meio_x = 3.0e-3 / 2.0;
        double meio_y = meio_x * ((double)imagem.height / imagem.width);
        imagem.re_min = cx - meio_x;
        imagem.re_max = cx + meio_x;
        imagem.im_min = cy - meio_y;
        imagem.im_max = cy + meio_y;
        imagem.max_iter = 5000;
    } else if (config.caso != "padrao") {
        throw std::invalid_argument("--case deve ser padrao ou cavalos.");
    }
    if (max_iter > 0) imagem.max_iter = max_iter;
    return config;
}

static bool verificar_cuda(cudaError_t erro, const char *operacao) {
    if (erro == cudaSuccess) return true;
    fprintf(stderr, "Erro em %s: %s\n", operacao, cudaGetErrorString(erro));
    return false;
}

#define CUDA_OK(chamada) verificar_cuda((chamada), #chamada)

using Relogio = std::chrono::steady_clock;

static double milissegundos_desde(Relogio::time_point inicio) {
    return std::chrono::duration<double, std::milli>(Relogio::now() - inicio).count();
}

static bool executar_gpu(const Imagem &imagem, dim3 grade, dim3 bloco, size_t pixels,
                         std::unique_ptr<int32_t[]> &count, Tempos &tempos, Balanceamento *fbc) {
    auto inicio = Relogio::now();
    size_t bytes = pixels * sizeof(int32_t);
    count.reset(new int32_t[pixels]);
    int32_t *d_count = nullptr;
    size_t total_blocos = (size_t)grade.x * grade.y;
    size_t bytes_ciclos = 0;
    std::unique_ptr<unsigned long long[]> ciclos;
    unsigned long long *d_ciclos = nullptr;
    cudaEvent_t ini = nullptr, fim = nullptr;
    bool ok = false;

    if (fbc) {
        if (total_blocos > SIZE_MAX / sizeof(*d_ciclos)) {
            throw std::invalid_argument("O vetor de ciclos excede o tamanho enderecavel.");
        }
        bytes_ciclos = total_blocos * sizeof(*d_ciclos);
        ciclos.reset(new unsigned long long[total_blocos]);
        if (!CUDA_OK(cudaMalloc(&d_ciclos, bytes_ciclos))) goto liberar;
    }
    if (!CUDA_OK(cudaMalloc(&d_count, bytes))) goto liberar;
    if (!CUDA_OK(cudaEventCreate(&ini)) || !CUDA_OK(cudaEventCreate(&fim))) goto liberar;
    tempos.setup_ms = milissegundos_desde(inicio);

    // A imagem de entrada é definida pelos argumentos do kernel. Só há cópia D2H.
    if (!CUDA_OK(cudaEventRecord(ini))) goto liberar;
    if (fbc) {
        calcular_mandelbrot_fbc<<<grade, bloco>>>(d_count, imagem, d_ciclos);
    } else {
        calcular_mandelbrot<<<grade, bloco>>>(d_count, imagem);
    }
    if (!CUDA_OK(cudaGetLastError()) || !CUDA_OK(cudaEventRecord(fim)) ||
        !CUDA_OK(cudaEventSynchronize(fim)) ||
        !CUDA_OK(cudaEventElapsedTime(&tempos.kernel_ms, ini, fim))) goto liberar;

    if (!CUDA_OK(cudaEventRecord(ini)) ||
        !CUDA_OK(cudaMemcpy(count.get(), d_count, bytes, cudaMemcpyDeviceToHost))) goto liberar;
    if (fbc && !CUDA_OK(cudaMemcpy(ciclos.get(), d_ciclos, bytes_ciclos, cudaMemcpyDeviceToHost))) goto liberar;
    if (!CUDA_OK(cudaEventRecord(fim)) || !CUDA_OK(cudaEventSynchronize(fim)) ||
        !CUDA_OK(cudaEventElapsedTime(&tempos.d2h_ms, ini, fim))) goto liberar;
    if (fbc) {
        auto extremos = std::minmax_element(ciclos.get(), ciclos.get() + total_blocos);
        fbc->ciclos_min = *extremos.first;
        fbc->ciclos_max = *extremos.second;
        if (fbc->ciclos_max == 0) {
            fprintf(stderr, "FBC indefinido: nenhum bloco registrou ciclos.\n");
            goto liberar;
        }
        fbc->fator = (double)(fbc->ciclos_max - fbc->ciclos_min) / fbc->ciclos_max;
    }
    ok = true;

liberar:
    if (fim && !CUDA_OK(cudaEventDestroy(fim))) ok = false;
    if (ini && !CUDA_OK(cudaEventDestroy(ini))) ok = false;
    if (d_count && !CUDA_OK(cudaFree(d_count))) ok = false;
    if (d_ciclos && !CUDA_OK(cudaFree(d_ciclos))) ok = false;
    ciclos.reset();
    tempos.total_ms = milissegundos_desde(inicio);
    return ok;
}

static void mapa_de_cor(int iter, int max_iter, unsigned char rgb[3]) {
    if (iter >= max_iter) {
        rgb[0] = 11; rgb[1] = 29; rgb[2] = 58;
        return;
    }
    double t = (double)(iter % 256) / 256.0;
    double u = 1.0 - t;
    rgb[0] = (unsigned char)(255.0 * (9.0 * u * t * t * t));
    rgb[1] = (unsigned char)(255.0 * (15.0 * u * u * t * t));
    rgb[2] = (unsigned char)(255.0 * (8.5 * u * u * u * t));
}

static void salvar_arquivos(const Configuracao &config, const int32_t *count, size_t pixels) {
    const Imagem &imagem = config.imagem;
    std::filesystem::create_directories(config.pasta_saida);
    std::string nome = config.caso == "padrao" ? "mandelbrot_vista_completa_" :
                                                 "mandelbrot_cavalos_marinhos_";
    nome += std::to_string(imagem.width);
    if (imagem.height != imagem.width) nome += "x" + std::to_string(imagem.height);
    if (imagem.max_iter != (config.caso == "padrao" ? 1000 : 5000)) {
        nome += "_iter" + std::to_string(imagem.max_iter);
    }

    auto caminho_bin = config.pasta_saida / (nome + ".bin");
    std::ofstream bin(caminho_bin, std::ios::binary);
    bin.write(reinterpret_cast<const char *>(count), pixels * sizeof(int32_t));
    bin.close();
    if (!bin) throw std::runtime_error("Falha na escrita de " + caminho_bin.string());

    auto caminho_ppm = config.pasta_saida / (nome + ".ppm");
    std::ofstream ppm(caminho_ppm, std::ios::binary);
    ppm << "P6\n" << imagem.width << ' ' << imagem.height << "\n255\n";
    for (size_t i = 0; i < pixels && ppm; i++) {
        unsigned char rgb[3];
        mapa_de_cor(count[i], imagem.max_iter, rgb);
        ppm.write(reinterpret_cast<const char *>(rgb), sizeof(rgb));
    }
    ppm.close();
    if (!ppm) throw std::runtime_error("Falha na escrita de " + caminho_ppm.string());
}

static void imprimir_string_json(const char *texto) {
    putchar('"');
    for (const unsigned char *p = (const unsigned char *)texto; *p; p++) {
        if (*p < 0x20) {
            printf("\\u%04x", (unsigned int)*p);
        } else {
            if (*p == '"' || *p == '\\') putchar('\\');
            putchar(*p);
        }
    }
    putchar('"');
}

static void imprimir_metricas(const Configuracao &config, const cudaDeviceProp &gpu,
                              int versao_driver, dim3 grade, const Tempos &tempos,
                              const Balanceamento *fbc) {
    printf("{\"status\":\"success\",\"case\":\"%s\",\"device\":", config.caso.c_str());
    imprimir_string_json(gpu.name);
    printf(",\"compute_capability\":\"%d.%d\",\"num_sm\":%d,\"warp_size\":%d,"
           "\"total_memory_bytes\":%zu,\"cuda_driver_api_version\":%d,\"cuda_toolkit_version\":%d,",
           gpu.major, gpu.minor, gpu.multiProcessorCount, gpu.warpSize,
           gpu.totalGlobalMem, versao_driver, CUDART_VERSION);
    printf("\"width\":%d,\"height\":%d,\"max_iter\":%d,"
           "\"block_x\":%d,\"block_y\":%d,\"threads_per_block\":%d,"
           "\"grid_x\":%u,\"grid_y\":%u,\"total_blocks\":%llu,",
           config.imagem.width, config.imagem.height, config.imagem.max_iter,
           config.bloco_x, config.bloco_y, config.bloco_x * config.bloco_y,
           grade.x, grade.y, (unsigned long long)grade.x * grade.y);
    printf("\"fbc_enabled\":%s,", fbc ? "true" : "false");
    if (fbc) {
        printf("\"block_cycles_min\":%llu,\"block_cycles_max\":%llu,\"fbc\":%.17g,",
               fbc->ciclos_min, fbc->ciclos_max, fbc->fator);
    }
    printf("\"time_setup_ms\":%.6f,\"time_h2d_ms\":0,\"time_kernel_ms\":%.6f,"
           "\"time_d2h_ms\":%.6f,\"time_total_ms\":%.6f,\"time_io_ms\":%.6f,"
           "\"warmup\":%s,\"output_written\":%s,\"output_format\":\"int32_row_major\"}\n",
           tempos.setup_ms, tempos.kernel_ms, tempos.d2h_ms, tempos.total_ms, tempos.io_ms,
           config.aquecer ? "true" : "false", config.escrever ? "true" : "false");
}

int main(int argc, char *argv[]) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            mostrar_uso(argv[0]);
            return EXIT_SUCCESS;
        }
        Configuracao config = ler_argumentos(argc, argv);
        const Imagem &imagem = config.imagem;
        if ((size_t)imagem.width > SIZE_MAX / sizeof(int32_t) / (size_t)imagem.height) {
            throw std::invalid_argument("A matriz excede o tamanho enderecavel.");
        }
        size_t pixels = (size_t)imagem.width * imagem.height;
        dim3 bloco(config.bloco_x, config.bloco_y);
        dim3 grade(1 + (imagem.width - 1) / config.bloco_x,
                   1 + (imagem.height - 1) / config.bloco_y);

        // Inicializa o contexto e consulta os limites antes da região cronometrada.
        cudaDeviceProp gpu;
        cudaFuncAttributes kernel;
        int versao_driver;
        if (!CUDA_OK(cudaSetDevice(0)) || !CUDA_OK(cudaGetDeviceProperties(&gpu, 0)) ||
            !CUDA_OK(cudaDriverGetVersion(&versao_driver))) return EXIT_FAILURE;
        if (config.medir_fbc) {
            if (!CUDA_OK(cudaFuncGetAttributes(&kernel, calcular_mandelbrot_fbc))) return EXIT_FAILURE;
        } else if (!CUDA_OK(cudaFuncGetAttributes(&kernel, calcular_mandelbrot))) return EXIT_FAILURE;

        long long threads = (long long)config.bloco_x * config.bloco_y;
        if (config.bloco_x > gpu.maxThreadsDim[0] || config.bloco_y > gpu.maxThreadsDim[1] ||
            threads > gpu.maxThreadsPerBlock || threads > kernel.maxThreadsPerBlock ||
            grade.x > (unsigned int)gpu.maxGridSize[0] || grade.y > (unsigned int)gpu.maxGridSize[1]) {
            throw std::invalid_argument("Bloco ou grade excede os limites da GPU ou do kernel.");
        }

        Tempos tempos;
        Balanceamento balanceamento;
        Balanceamento *fbc = config.medir_fbc ? &balanceamento : nullptr;
        std::unique_ptr<int32_t[]> count;
        if (config.aquecer) {
            if (!executar_gpu(imagem, grade, bloco, pixels, count, tempos, fbc)) return EXIT_FAILURE;
            count.reset();
        }
        if (!executar_gpu(imagem, grade, bloco, pixels, count, tempos, fbc)) return EXIT_FAILURE;
        if (config.escrever) {
            auto inicio_io = Relogio::now();
            salvar_arquivos(config, count.get(), pixels);
            tempos.io_ms = milissegundos_desde(inicio_io);
        }
        imprimir_metricas(config, gpu, versao_driver, grade, tempos, fbc);
        return EXIT_SUCCESS;
    } catch (const std::exception &erro) {
        fprintf(stderr, "Erro: %s\n", erro.what());
        return EXIT_FAILURE;
    }
}
