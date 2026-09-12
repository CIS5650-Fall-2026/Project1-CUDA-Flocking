#include "main.hpp"

#include "benchmark.hpp"
#include "kernel.h"
#include "options.hpp"

#include <GL/glew.h>
#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

#include <cuda_gl_interop.h>
#include <cuda_runtime.h>

#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifndef BOIDS_SHADER_DIR
#define BOIDS_SHADER_DIR "shaders"
#endif

namespace boids_app {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr GLuint kPositionLocation = 0;
constexpr GLuint kVelocityLocation = 1;

void checkCuda(cudaError_t status, const std::string& operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(operation + ": " + cudaGetErrorString(status));
    }
}

std::string glErrorName(GLenum error) {
    switch (error) {
        case GL_INVALID_ENUM:
            return "GL_INVALID_ENUM";
        case GL_INVALID_VALUE:
            return "GL_INVALID_VALUE";
        case GL_INVALID_OPERATION:
            return "GL_INVALID_OPERATION";
        case GL_OUT_OF_MEMORY:
            return "GL_OUT_OF_MEMORY";
        case GL_INVALID_FRAMEBUFFER_OPERATION:
            return "GL_INVALID_FRAMEBUFFER_OPERATION";
        default:
            return "OpenGL error " + std::to_string(error);
    }
}

void checkGl(const std::string& operation) {
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        throw std::runtime_error(operation + ": " + glErrorName(error));
    }
}

std::string readTextFile(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("cannot open shader '" + path.string() + "'");
    }
    std::ostringstream contents;
    contents << input.rdbuf();
    if (!input.good() && !input.eof()) {
        throw std::runtime_error("failed while reading shader '" + path.string() + "'");
    }
    return contents.str();
}

std::string shaderLog(GLuint object, bool program) {
    GLint length = 0;
    if (program) {
        glGetProgramiv(object, GL_INFO_LOG_LENGTH, &length);
    } else {
        glGetShaderiv(object, GL_INFO_LOG_LENGTH, &length);
    }
    if (length <= 1) {
        return {};
    }
    std::vector<GLchar> log(static_cast<std::size_t>(length), '\0');
    if (program) {
        glGetProgramInfoLog(object, length, nullptr, log.data());
    } else {
        glGetShaderInfoLog(object, length, nullptr, log.data());
    }
    return std::string(log.data());
}

GLuint compileShader(GLenum type, const std::filesystem::path& path) {
    const std::string source = readTextFile(path);
    const char* sourcePointer = source.c_str();
    const GLint sourceLength = static_cast<GLint>(source.size());
    const GLuint shader = glCreateShader(type);
    if (shader == 0) {
        throw std::runtime_error("glCreateShader failed for '" + path.string() + "'");
    }

    glShaderSource(shader, 1, &sourcePointer, &sourceLength);
    glCompileShader(shader);
    GLint compiled = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
    if (compiled != GL_TRUE) {
        const std::string log = shaderLog(shader, false);
        glDeleteShader(shader);
        throw std::runtime_error("shader compilation failed for '" + path.string() +
                                 "'" + (log.empty() ? std::string{} : ": " + log));
    }
    return shader;
}

GLuint createBoidProgram() {
    const std::filesystem::path directory(BOIDS_SHADER_DIR);
    std::vector<GLuint> shaders;
    GLuint program = 0;
    try {
        shaders.push_back(compileShader(GL_VERTEX_SHADER, directory / "boid.vert.glsl"));
        shaders.push_back(compileShader(GL_GEOMETRY_SHADER, directory / "boid.geom.glsl"));
        shaders.push_back(compileShader(GL_FRAGMENT_SHADER, directory / "boid.frag.glsl"));

        program = glCreateProgram();
        if (program == 0) {
            throw std::runtime_error("glCreateProgram failed");
        }
        for (GLuint shader : shaders) {
            glAttachShader(program, shader);
        }
        glBindAttribLocation(program, kPositionLocation, "Position");
        glBindAttribLocation(program, kVelocityLocation, "Velocity");
        glLinkProgram(program);

        GLint linked = GL_FALSE;
        glGetProgramiv(program, GL_LINK_STATUS, &linked);
        if (linked != GL_TRUE) {
            const std::string log = shaderLog(program, true);
            throw std::runtime_error("boid shader program failed to link" +
                                     (log.empty() ? std::string{} : ": " + log));
        }
    } catch (...) {
        if (program != 0) {
            glDeleteProgram(program);
        }
        for (GLuint shader : shaders) {
            glDeleteShader(shader);
        }
        throw;
    }

    for (GLuint shader : shaders) {
        glDetachShader(program, shader);
        glDeleteShader(shader);
    }
    return program;
}

void glfwErrorCallback(int error, const char* description) {
    std::cerr << "GLFW error " << error << ": "
              << (description ? description : "unknown error") << '\n';
}

class Viewer {
public:
    explicit Viewer(Options options) : options_(std::move(options)) {}

    ~Viewer() { cleanup(); }

    int run() {
        initialize();
        if (options_.benchmark) {
            runRenderedBenchmark();
        } else {
            runInteractive();
        }
        return 0;
    }

private:
    static Viewer* fromWindow(GLFWwindow* window) {
        return static_cast<Viewer*>(glfwGetWindowUserPointer(window));
    }

    static void keyCallback(GLFWwindow* window, int key, int, int action, int) {
        if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
            glfwSetWindowShouldClose(window, GLFW_TRUE);
        }
    }

    static void mouseButtonCallback(GLFWwindow* window, int button, int action, int) {
        Viewer* viewer = fromWindow(window);
        if (!viewer || viewer->options_.benchmark) {
            return;
        }
        if (button == GLFW_MOUSE_BUTTON_LEFT) {
            viewer->leftMousePressed_ = action == GLFW_PRESS;
        } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
            viewer->rightMousePressed_ = action == GLFW_PRESS;
        }
        glfwGetCursorPos(window, &viewer->lastX_, &viewer->lastY_);
    }

    static void cursorPositionCallback(GLFWwindow* window, double x, double y) {
        Viewer* viewer = fromWindow(window);
        if (!viewer) {
            return;
        }
        if (!viewer->options_.benchmark) {
            int windowWidth = 1;
            int windowHeight = 1;
            glfwGetWindowSize(window, &windowWidth, &windowHeight);
            const double normalizerX = std::max(1, windowWidth);
            const double normalizerY = std::max(1, windowHeight);
            if (viewer->leftMousePressed_) {
                viewer->phi_ += static_cast<float>((x - viewer->lastX_) / normalizerX);
                viewer->theta_ -= static_cast<float>((y - viewer->lastY_) / normalizerY);
                viewer->theta_ = std::clamp(viewer->theta_, 0.01f, kPi - 0.01f);
                viewer->updateCameraUniform();
            } else if (viewer->rightMousePressed_) {
                viewer->zoom_ += static_cast<float>((y - viewer->lastY_) / normalizerY);
                viewer->zoom_ = std::clamp(viewer->zoom_, 0.1f, 5.0f);
                viewer->updateCameraUniform();
            }
        }
        viewer->lastX_ = x;
        viewer->lastY_ = y;
    }

    static void framebufferSizeCallback(GLFWwindow* window, int width, int height) {
        Viewer* viewer = fromWindow(window);
        if (!viewer) {
            return;
        }
        viewer->framebufferWidth_ = width;
        viewer->framebufferHeight_ = height;
        glViewport(0, 0, width, height);
        if (width > 0 && height > 0) {
            viewer->updateCameraUniform();
        }
    }

    void initialize() {
        glfwSetErrorCallback(glfwErrorCallback);
        if (glfwInit() != GLFW_TRUE) {
            throw std::runtime_error("could not initialize GLFW");
        }
        glfwInitialized_ = true;

        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
        glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
        glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
        glfwWindowHint(GLFW_DOUBLEBUFFER, GLFW_TRUE);
        glfwWindowHint(GLFW_RESIZABLE, options_.benchmark ? GLFW_FALSE : GLFW_TRUE);
        window_ = glfwCreateWindow(options_.width, options_.height,
                                   "5650 CUDA Intro: Boids", nullptr, nullptr);
        if (!window_) {
            throw std::runtime_error("could not create an OpenGL 3.3 window");
        }

        glfwMakeContextCurrent(window_);
        glfwSwapInterval(0);
        glfwSetWindowUserPointer(window_, this);
        glfwSetKeyCallback(window_, keyCallback);
        glfwSetMouseButtonCallback(window_, mouseButtonCallback);
        glfwSetCursorPosCallback(window_, cursorPositionCallback);
        glfwSetFramebufferSizeCallback(window_, framebufferSizeCallback);

        glewExperimental = GL_TRUE;
        const GLenum glewStatus = glewInit();
        if (glewStatus != GLEW_OK) {
            throw std::runtime_error(
                std::string("could not initialize GLEW: ") +
                reinterpret_cast<const char*>(glewGetErrorString(glewStatus)));
        }
        // GLEW may probe an unavailable extension in a core profile.
        while (glGetError() != GL_NO_ERROR) {
        }

        glfwGetFramebufferSize(window_, &framebufferWidth_, &framebufferHeight_);
        benchmarkFramebufferWidth_ = framebufferWidth_;
        benchmarkFramebufferHeight_ = framebufferHeight_;
        glViewport(0, 0, framebufferWidth_, framebufferHeight_);

        selectInteropDevice();
        hardware_ = queryHardwareMetadata();
        std::ostringstream title;
        title << "5650 CUDA Intro: Boids [SM " << hardware_.computeCapability << ' '
              << hardware_.gpuName << ']';
        baseTitle_ = title.str();
        glfwSetWindowTitle(window_, baseTitle_.c_str());

        const GLubyte* renderer = glGetString(GL_RENDERER);
        const GLubyte* version = glGetString(GL_VERSION);
        std::cout << "OpenGL renderer: "
                  << (renderer ? reinterpret_cast<const char*>(renderer) : "unknown")
                  << "\nOpenGL version: "
                  << (version ? reinterpret_cast<const char*>(version) : "unknown") << '\n';

        program_ = createBoidProgram();
        projectionLocation_ = glGetUniformLocation(program_, "u_projMatrix");
        if (projectionLocation_ < 0) {
            throw std::runtime_error("linked boid shader is missing u_projMatrix");
        }
        createBuffers();

        glEnable(GL_DEPTH_TEST);
        glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
        updateCameraUniform();
        checkGl("initializing OpenGL viewer state");

        if (!options_.captureDir.empty()) {
            std::error_code error;
            std::filesystem::create_directories(options_.captureDir, error);
            if (error) {
                throw std::runtime_error("cannot create capture directory '" +
                                         options_.captureDir + "': " + error.message());
            }
            if (!std::filesystem::is_directory(options_.captureDir, error) || error) {
                throw std::runtime_error("capture path is not a directory: '" +
                                         options_.captureDir + "'");
            }
        }
    }

    void selectInteropDevice() {
        int cudaDeviceCount = 0;
        checkCuda(cudaGetDeviceCount(&cudaDeviceCount), "cudaGetDeviceCount");
        if (cudaDeviceCount <= 0) {
            throw std::runtime_error("no CUDA-capable device is available");
        }

        std::vector<int> devices(static_cast<std::size_t>(cudaDeviceCount));
        unsigned int interopDeviceCount = 0;
        checkCuda(cudaGLGetDevices(&interopDeviceCount, devices.data(),
                                   static_cast<unsigned int>(devices.size()),
                                   cudaGLDeviceListAll),
                  "cudaGLGetDevices for the active OpenGL context");
        if (interopDeviceCount == 0) {
            throw std::runtime_error(
                "the active OpenGL context has no CUDA interoperability device");
        }
        if (devices[0] < 0 || devices[0] >= cudaDeviceCount) {
            throw std::runtime_error("cudaGLGetDevices returned an invalid device index");
        }
        checkCuda(cudaSetDevice(devices[0]), "selecting the CUDA/OpenGL interoperability device");
    }

    void createBuffers() {
        const std::size_t allocatedBoids =
            std::max<std::size_t>(1, static_cast<std::size_t>(options_.boids));
        const std::size_t bytes = allocatedBoids * 4U * sizeof(float);
        if (bytes > static_cast<std::size_t>(std::numeric_limits<GLsizeiptr>::max())) {
            throw std::runtime_error("requested VBO size exceeds the OpenGL address range");
        }

        glGenVertexArrays(1, &vao_);
        glGenBuffers(1, &positionVbo_);
        glGenBuffers(1, &velocityVbo_);
        if (vao_ == 0 || positionVbo_ == 0 || velocityVbo_ == 0) {
            throw std::runtime_error("failed to allocate OpenGL boid objects");
        }

        glBindVertexArray(vao_);
        glBindBuffer(GL_ARRAY_BUFFER, positionVbo_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(kPositionLocation);
        glVertexAttribPointer(kPositionLocation, 4, GL_FLOAT, GL_FALSE, 0, nullptr);

        glBindBuffer(GL_ARRAY_BUFFER, velocityVbo_);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW);
        glEnableVertexAttribArray(kVelocityLocation);
        glVertexAttribPointer(kVelocityLocation, 4, GL_FLOAT, GL_FALSE, 0, nullptr);

        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindVertexArray(0);
        checkGl("allocating boid vertex buffers");

        checkCuda(cudaGraphicsGLRegisterBuffer(&positionResource_, positionVbo_,
                                               cudaGraphicsRegisterFlagsWriteDiscard),
                  "registering position VBO with CUDA");
        checkCuda(cudaGraphicsGLRegisterBuffer(&velocityResource_, velocityVbo_,
                                               cudaGraphicsRegisterFlagsWriteDiscard),
                  "registering velocity VBO with CUDA");
    }

    void updateCameraUniform() {
        if (program_ == 0 || framebufferWidth_ <= 0 || framebufferHeight_ <= 0) {
            return;
        }

        glm::vec3 camera;
        camera.x = zoom_ * std::sin(phi_) * std::sin(theta_);
        camera.z = zoom_ * std::cos(theta_);
        camera.y = zoom_ * std::cos(phi_) * std::sin(theta_);
        const glm::vec3 lookAt(0.0f);
        camera += lookAt;

        const float aspect = static_cast<float>(framebufferWidth_) /
                             static_cast<float>(framebufferHeight_);
        const glm::mat4 projection =
            glm::perspective(kPi / 4.0f, aspect, 0.10f, 10.0f) *
            glm::lookAt(camera, lookAt, glm::vec3(0.0f, 0.0f, 1.0f));

        glUseProgram(program_);
        glUniformMatrix4fv(projectionLocation_, 1, GL_FALSE, glm::value_ptr(projection));
        glUseProgram(0);
    }

    void resetSimulation(bool profile) {
        shutdownSimulation();
        simulationActive_ = true;
        try {
            Boids::initSimulation(options_.boids, makeSimulationConfig(options_, profile));
            checkCuda(cudaGetLastError(), "initializing viewer simulation");
            checkCuda(cudaDeviceSynchronize(), "synchronizing viewer initialization");
        } catch (...) {
            try {
                Boids::endSimulation();
            } catch (...) {
            }
            simulationActive_ = false;
            throw;
        }
    }

    void shutdownSimulation() {
        if (simulationActive_) {
            simulationActive_ = false;
            Boids::endSimulation();
        }
    }

    void stepSimulation() {
        if (options_.boids == 0) {
            return;
        }
        Boids::stepSimulation(options_.mode, options_.dt);
        checkCuda(cudaGetLastError(), "launching viewer simulation step");
    }

    void updateVertexBuffers() {
        if (options_.boids == 0) {
            return;
        }

        cudaGraphicsResource* resources[] = {positionResource_, velocityResource_};
        bool mapped = false;
        try {
            checkCuda(cudaGraphicsMapResources(2, resources, 0),
                      "mapping OpenGL boid buffers for CUDA");
            mapped = true;

            float* positions = nullptr;
            float* velocities = nullptr;
            std::size_t positionBytes = 0;
            std::size_t velocityBytes = 0;
            checkCuda(cudaGraphicsResourceGetMappedPointer(
                          reinterpret_cast<void**>(&positions), &positionBytes,
                          positionResource_),
                      "getting mapped position VBO pointer");
            checkCuda(cudaGraphicsResourceGetMappedPointer(
                          reinterpret_cast<void**>(&velocities), &velocityBytes,
                          velocityResource_),
                      "getting mapped velocity VBO pointer");

            const std::size_t requiredBytes =
                static_cast<std::size_t>(options_.boids) * 4U * sizeof(float);
            if (!positions || !velocities || positionBytes < requiredBytes ||
                velocityBytes < requiredBytes) {
                std::ostringstream message;
                message << "mapped VBO capacity is insufficient (need " << requiredBytes
                        << " bytes, got " << positionBytes << " and " << velocityBytes << ')';
                throw std::runtime_error(message.str());
            }

            Boids::copyBoidsToVBO(positions, velocities);
            checkCuda(cudaGetLastError(), "copying simulation data to OpenGL buffers");
            checkCuda(cudaGraphicsUnmapResources(2, resources, 0),
                      "unmapping OpenGL boid buffers from CUDA");
            mapped = false;
        } catch (...) {
            if (mapped) {
                cudaGraphicsUnmapResources(2, resources, 0);
            }
            throw;
        }
    }

    void draw() {
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glUseProgram(program_);
        glBindVertexArray(vao_);
        glPointSize(2.0f);
        glDrawArrays(GL_POINTS, 0, static_cast<GLsizei>(options_.boids));
        glPointSize(1.0f);
        glBindVertexArray(0);
        glUseProgram(0);
        checkGl("drawing boids");
    }

    bool shouldCapture(std::int64_t frame) const {
        if (options_.captureDir.empty() || frame < options_.captureStart) {
            return false;
        }
        return (frame - options_.captureStart) % options_.captureEvery == 0;
    }

    void captureFrame(std::int64_t frame) {
        if (framebufferWidth_ <= 0 || framebufferHeight_ <= 0) {
            throw std::runtime_error("cannot capture a zero-sized framebuffer");
        }
        const std::size_t rowBytes = static_cast<std::size_t>(framebufferWidth_) * 3U;
        std::vector<unsigned char> pixels(
            rowBytes * static_cast<std::size_t>(framebufferHeight_));
        glReadBuffer(GL_BACK);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, framebufferWidth_, framebufferHeight_, GL_RGB,
                     GL_UNSIGNED_BYTE, pixels.data());
        checkGl("reading capture framebuffer");

        std::ostringstream filename;
        filename << "frame_" << std::setw(6) << std::setfill('0') << frame << ".ppm";
        const std::filesystem::path path =
            std::filesystem::path(options_.captureDir) / filename.str();
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("cannot write capture frame '" + path.string() + "'");
        }
        output << "P6\n" << framebufferWidth_ << ' ' << framebufferHeight_ << "\n255\n";
        for (int row = framebufferHeight_ - 1; row >= 0; --row) {
            const char* data = reinterpret_cast<const char*>(
                pixels.data() + static_cast<std::size_t>(row) * rowBytes);
            output.write(data, static_cast<std::streamsize>(rowBytes));
        }
        if (!output) {
            throw std::runtime_error("failed while writing capture frame '" + path.string() +
                                     "'");
        }
    }

    void runApplicationFrame(std::optional<std::int64_t> captureIndex = std::nullopt) {
        stepSimulation();
        updateVertexBuffers();
        draw();
        if (captureIndex && shouldCapture(*captureIndex)) {
            // Read the completed back buffer before it is exchanged by swap.
            captureFrame(*captureIndex);
        }
        glfwSwapBuffers(window_);
    }

    void pollBenchmarkEvents() {
        glfwPollEvents();
        if (glfwWindowShouldClose(window_)) {
            throw std::runtime_error("viewer window was closed during rendered benchmark");
        }
        if (framebufferWidth_ <= 0 || framebufferHeight_ <= 0) {
            throw std::runtime_error("viewer framebuffer became zero-sized during benchmark");
        }
        if (framebufferWidth_ != benchmarkFramebufferWidth_ ||
            framebufferHeight_ != benchmarkFramebufferHeight_) {
            throw std::runtime_error(
                "viewer framebuffer dimensions changed during rendered benchmark");
        }
    }

    void runRenderedBenchmark() {
        std::cout << "CUDA " << hardware_.gpuName << " (compute "
                  << hardware_.computeCapability << ", runtime "
                  << hardware_.runtimeVersion << ")\n";

        for (int repetition = 1; repetition <= options_.repetitions; ++repetition) {
            resetSimulation(false);
            for (int step = 0; step < options_.warmup; ++step) {
                pollBenchmarkEvents();
                runApplicationFrame();
            }

            checkCuda(cudaDeviceSynchronize(), "synchronizing rendered benchmark warmup");
            glFinish();
            checkGl("finishing rendered benchmark warmup");
            const auto start = std::chrono::steady_clock::now();

            for (int step = 0; step < options_.steps; ++step) {
                pollBenchmarkEvents();
                runApplicationFrame();
            }

            checkCuda(cudaDeviceSynchronize(), "synchronizing rendered benchmark");
            glFinish();
            checkGl("finishing rendered benchmark");
            const auto stop = std::chrono::steady_clock::now();

            const double wallTotalMs =
                std::chrono::duration<double, std::milli>(stop - start).count();
            BenchmarkSample sample;
            sample.repetition = repetition;
            sample.velocityBlockCount = measuredVelocityBlockCount(options_);
            if (std::isfinite(wallTotalMs) && wallTotalMs > 0.0) {
                const double perStep = wallTotalMs / options_.steps;
                sample.wallMsPerStep = perStep;
                sample.applicationFps = 1000.0 / perStep;
            }

            // The interop copies and GL work are intentionally not enclosed in a
            // CUDA event and mislabeled as simulation time. Headline rendered rows
            // therefore leave the two simulation-only CUDA fields empty.
            shutdownSimulation();
            if (options_.profile) {
                sample.phases = runProfilePass(options_);
            }
            appendCsvRow(options_.csvPath, options_, sample, true,
                         framebufferWidth_, framebufferHeight_, hardware_);
            printSample(std::cout, options_, sample, options_.repetitions, true);
        }
    }

    void runInteractive() {
        resetSimulation(options_.profile);
        std::int64_t frame = 0;
        std::int64_t titleFrames = 0;
        auto titleStart = std::chrono::steady_clock::now();

        while (!glfwWindowShouldClose(window_) &&
               (!options_.stepsSpecified || frame < options_.steps)) {
            glfwPollEvents();
            runApplicationFrame(frame);
            ++frame;
            ++titleFrames;

            const auto now = std::chrono::steady_clock::now();
            const double seconds = std::chrono::duration<double>(now - titleStart).count();
            if (seconds >= 1.0) {
                std::ostringstream title;
                title << '[' << std::fixed << std::setprecision(1)
                      << static_cast<double>(titleFrames) / seconds << " fps] " << baseTitle_;
                glfwSetWindowTitle(window_, title.str().c_str());
                titleStart = now;
                titleFrames = 0;
            }
        }
        checkCuda(cudaDeviceSynchronize(), "synchronizing viewer shutdown");
        shutdownSimulation();
    }

    void cleanup() noexcept {
        try {
            shutdownSimulation();
        } catch (const std::exception& exception) {
            std::cerr << "cleanup warning: " << exception.what() << '\n';
        } catch (...) {
            std::cerr << "cleanup warning: unknown simulation cleanup error\n";
        }

        if (window_) {
            glfwMakeContextCurrent(window_);
            if (positionResource_) {
                const cudaError_t status = cudaGraphicsUnregisterResource(positionResource_);
                if (status != cudaSuccess) {
                    std::cerr << "cleanup warning: cannot unregister position VBO: "
                              << cudaGetErrorString(status) << '\n';
                }
                positionResource_ = nullptr;
            }
            if (velocityResource_) {
                const cudaError_t status = cudaGraphicsUnregisterResource(velocityResource_);
                if (status != cudaSuccess) {
                    std::cerr << "cleanup warning: cannot unregister velocity VBO: "
                              << cudaGetErrorString(status) << '\n';
                }
                velocityResource_ = nullptr;
            }

            if (program_ != 0) {
                glDeleteProgram(program_);
                program_ = 0;
            }
            if (positionVbo_ != 0) {
                glDeleteBuffers(1, &positionVbo_);
                positionVbo_ = 0;
            }
            if (velocityVbo_ != 0) {
                glDeleteBuffers(1, &velocityVbo_);
                velocityVbo_ = 0;
            }
            if (vao_ != 0) {
                glDeleteVertexArrays(1, &vao_);
                vao_ = 0;
            }

            glfwDestroyWindow(window_);
            window_ = nullptr;
        }
        if (glfwInitialized_) {
            glfwTerminate();
            glfwInitialized_ = false;
        }
    }

    Options options_;
    GLFWwindow* window_ = nullptr;
    bool glfwInitialized_ = false;
    bool simulationActive_ = false;
    GLuint vao_ = 0;
    GLuint positionVbo_ = 0;
    GLuint velocityVbo_ = 0;
    GLuint program_ = 0;
    GLint projectionLocation_ = -1;
    cudaGraphicsResource* positionResource_ = nullptr;
    cudaGraphicsResource* velocityResource_ = nullptr;
    HardwareMetadata hardware_;
    std::string baseTitle_;
    int framebufferWidth_ = 0;
    int framebufferHeight_ = 0;
    int benchmarkFramebufferWidth_ = 0;
    int benchmarkFramebufferHeight_ = 0;
    bool leftMousePressed_ = false;
    bool rightMousePressed_ = false;
    double lastX_ = 0.0;
    double lastY_ = 0.0;
    float theta_ = 1.22f;
    float phi_ = -0.70f;
    float zoom_ = 4.0f;
};

}  // namespace

int runViewer(const Options& options) {
    try {
        Viewer viewer(options);
        return viewer.run();
    } catch (const std::exception& exception) {
        std::cerr << "viewer error: " << exception.what() << '\n';
        return 1;
    }
}

}  // namespace boids_app

int main(int argc, char* argv[]) {
    std::vector<const char*> arguments;
    arguments.reserve(static_cast<std::size_t>(argc));
    for (int i = 0; i < argc; ++i) {
        arguments.push_back(argv[i]);
    }
    const boids_app::ParseResult parsed =
        boids_app::parseOptions(argc, arguments.data(), boids_app::ProgramKind::Viewer);
    const std::string executable = argc > 0 ? argv[0] : "cis5650_boids";
    if (parsed.helpRequested) {
        std::cout << boids_app::usage(executable, boids_app::ProgramKind::Viewer);
        return 0;
    }
    if (!parsed.ok) {
        std::cerr << "argument error: " << parsed.error << "\n\n"
                  << boids_app::usage(executable, boids_app::ProgramKind::Viewer);
        return 2;
    }
    return boids_app::runViewer(parsed.options);
}
