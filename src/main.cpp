/**
* @file      main.cpp
* @brief     Example Boids flocking simulation for CIS 5650
* @authors   Liam Boone, Kai Ninomiya, Kangning (Gary) Li
* @date      2013-2017
* @copyright University of Pennsylvania
*/

#include "main.hpp"
#include "kernel.h"
#include "visualBenchmark.hpp"

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <stdexcept>
#include <memory>
#include <sstream>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/gtc/matrix_transform.hpp>

// ================
// Configuration
// ================

// Viewer switches: VISUALIZE enables drawing; UNIFORM_GRID=0 selects Naive.
// With UNIFORM_GRID=1, COHERENT_GRID selects Coherent (1) or Scattered (0).
#define VISUALIZE 1
#define UNIFORM_GRID 1
#define COHERENT_GRID 1

// Particle count used by the viewer and its fixed-frame benchmark.
const int N_FOR_VIS = 5000;
const float DT = 0.2f;

#ifndef BOIDS_VIEWER_BUILD_CONFIG
#define BOIDS_VIEWER_BUILD_CONFIG "Unknown"
#endif

std::string deviceName;
GLFWwindow* window = nullptr;

namespace {
VisualBenchmark::Options benchmarkOptions;
cudaDeviceProp activeDevice{};
bool glfwInitialized = false;
bool glReady = false;
bool simulationInitialized = false;
bool positionsRegistered = false;
bool velocitiesRegistered = false;
bool positionsMapped = false;
bool velocitiesMapped = false;
bool watchWindowState = false;
bool windowInvalidated = false;
int measuredWindowWidth = 0;
int measuredWindowHeight = 0;
int measuredFramebufferWidth = 0;
int measuredFramebufferHeight = 0;
std::string glfwFailure;

void checkCuda(cudaError_t result, const char* operation) {
  if (result != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
  }
}

void checkGl(const char* operation) {
  const GLenum error = glGetError();
  if (error != GL_NO_ERROR) {
    std::ostringstream message;
    message << operation << ": OpenGL error 0x" << std::hex << error;
    throw std::runtime_error(message.str());
  }
}

const char* selectedAlgorithm() {
#if UNIFORM_GRID && COHERENT_GRID
  return "coherent";
#elif UNIFORM_GRID
  return "scattered";
#else
  return "naive";
#endif
}

void cleanupResources() noexcept;
void renderFrame(double fps);
void runVisualBenchmark(VisualBenchmark::CsvWriter& csv);
} // namespace

/**
* C main function.
*/
int main(int argc, char* argv[]) {
  projectName = "5650 CUDA Intro: Boids";

  std::cout.imbue(std::locale::classic());
  std::cerr.imbue(std::locale::classic());
  try {
    benchmarkOptions = VisualBenchmark::parseOptions(argc, argv);
    if (benchmarkOptions.help) {
      VisualBenchmark::printUsage();
      std::cout.flush();
      return std::cout ? 0 : 1;
    }
#if !VISUALIZE
    if (benchmarkOptions.enabled) {
      throw std::invalid_argument("Visual benchmark requires VISUALIZE=1; use the headless executable otherwise");
    }
#endif
    std::unique_ptr<VisualBenchmark::CsvWriter> csv;
    if (benchmarkOptions.enabled) {
      // Check the output destination before creating a window or initializing CUDA.
      csv = std::make_unique<VisualBenchmark::CsvWriter>(benchmarkOptions.csv);
    }
    if (!init(argc, argv)) {
      cleanupResources();
      return 1;
    }
    if (benchmarkOptions.enabled) {
      runVisualBenchmark(*csv);
      csv->close();
    } else {
      mainLoop();
    }
    cleanupResources();
    return 0;
  } catch (const std::exception& error) {
    cleanupResources();
    std::cerr << "Viewer error: " << error.what() << '\n';
    return 1;
  }
}

//-------------------------------
//---------RUNTIME STUFF---------
//-------------------------------

/**
* Initialization of CUDA and GLFW.
*/
bool init(int argc, char **argv) {
  // Query CUDA device 0 and include its capability and name in the window title.
  cudaDeviceProp deviceProp;
  int gpuDevice = 0;
  int device_count = 0;
  checkCuda(cudaGetDeviceCount(&device_count), "cudaGetDeviceCount");
  if (gpuDevice >= device_count) {
    std::cout
    << "Error: GPU device number is greater than the number of devices!"
    << " Perhaps a CUDA-capable GPU is not installed?"
    << std::endl;
    return false;
  }
  checkCuda(cudaGetDeviceProperties(&deviceProp, gpuDevice), "cudaGetDeviceProperties");
  activeDevice = deviceProp;
  const auto config = Boids::getBenchmarkConfig();
  if (config.blockSize <= 0 || config.blockSize > deviceProp.maxThreadsPerBlock
      || config.blockSize > deviceProp.maxThreadsDim[0]) {
    throw std::runtime_error("Compiled block size exceeds the GPU thread-block limit");
  }
  if (!Boids::validCoherentKernelConfig(config)) {
    throw std::runtime_error("Compiled Coherent kernel metadata is inconsistent");
  }
  if (N_FOR_VIS <= 0 || N_FOR_VIS > std::numeric_limits<int>::max() / 4
      || N_FOR_VIS > std::numeric_limits<int>::max() - (config.blockSize - 1)) {
    throw std::runtime_error("N_FOR_VIS is outside the viewer's safe integer indexing range");
  }
  int major = deviceProp.major;
  int minor = deviceProp.minor;

  std::ostringstream ss;
  ss << projectName << " [SM " << major << "." << minor << " " << deviceProp.name << "]";
  deviceName = ss.str();

  // Window setup stuff
  glfwSetErrorCallback(errorCallback);

  if (!glfwInit()) {
    std::cout
    << "Error: Could not initialize GLFW!"
    << " Perhaps OpenGL 3.3 isn't available?"
    << std::endl;
    return false;
  }

  glfwInitialized = true;
  if (benchmarkOptions.enabled) {
    glfwWindowHint(GLFW_RESIZABLE, GL_FALSE);
  }
  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

  window = glfwCreateWindow(width, height, deviceName.c_str(), NULL, NULL);
  if (!window) {
    return false;
  }
  glfwMakeContextCurrent(window);
  if (benchmarkOptions.enabled) {
    glfwSwapInterval(0);
    glfwSetWindowSizeCallback(window, [](GLFWwindow*, int w, int h) {
      if (watchWindowState && (w != measuredWindowWidth || h != measuredWindowHeight)) {
        windowInvalidated = true;
      }
    });
    glfwSetFramebufferSizeCallback(window, [](GLFWwindow*, int w, int h) {
      if (watchWindowState && (w != measuredFramebufferWidth || h != measuredFramebufferHeight)) {
        windowInvalidated = true;
      }
    });
    glfwSetWindowIconifyCallback(window, [](GLFWwindow*, int iconified) {
      if (watchWindowState && iconified) {
        windowInvalidated = true;
      }
    });
  }
  glfwSetKeyCallback(window, keyCallback);
  glfwSetCursorPosCallback(window, mousePositionCallback);
  glfwSetMouseButtonCallback(window, mouseButtonCallback);

  glewExperimental = GL_TRUE;
  if (glewInit() != GLEW_OK) {
    return false;
  }

  glReady = true;

  // Initialize drawing state
  initVAO();

  // Default to device ID 0. If you have more than one GPU and want to test a non-default one,
  // change the device ID.
  checkCuda(cudaGLSetGLDevice(0), "cudaGLSetGLDevice");

  checkCuda(cudaGLRegisterBufferObject(boidVBO_positions), "register position VBO");
  positionsRegistered = true;
  checkCuda(cudaGLRegisterBufferObject(boidVBO_velocities), "register velocity VBO");
  velocitiesRegistered = true;

  // Initialize the Boids simulation.
  simulationInitialized = true;
  Boids::initSimulation(N_FOR_VIS);
  checkCuda(cudaDeviceSynchronize(), "simulation initialization");

  updateCamera();

  initShaders(program);

  glEnable(GL_DEPTH_TEST);
  if (benchmarkOptions.enabled) {
    GLint linked = GL_FALSE;
    glGetProgramiv(program[PROG_BOID], GL_LINK_STATUS, &linked);
    if (linked != GL_TRUE) {
      throw std::runtime_error("Boids shader program did not link");
    }
    checkGl("viewer initialization");
    if (!glfwFailure.empty()) {
      throw std::runtime_error(glfwFailure);
    }
  }

  return true;
}

void initVAO() {

  std::unique_ptr<GLfloat[]> bodies{ new GLfloat[4 * (N_FOR_VIS)] };
  std::unique_ptr<GLuint[]> bindices{ new GLuint[N_FOR_VIS] };

  glm::vec4 ul(-1.0, -1.0, 1.0, 1.0);
  glm::vec4 lr(1.0, 1.0, 0.0, 0.0);

  for (int i = 0; i < N_FOR_VIS; i++) {
    bodies[4 * i + 0] = 0.0f;
    bodies[4 * i + 1] = 0.0f;
    bodies[4 * i + 2] = 0.0f;
    bodies[4 * i + 3] = 1.0f;
    bindices[i] = i;
  }


  glGenVertexArrays(1, &boidVAO); // Attach everything needed to draw a particle to this
  glGenBuffers(1, &boidVBO_positions);
  glGenBuffers(1, &boidVBO_velocities);
  glGenBuffers(1, &boidIBO);

  glBindVertexArray(boidVAO);

  // Bind the positions array to the boidVAO by way of the boidVBO_positions
  glBindBuffer(GL_ARRAY_BUFFER, boidVBO_positions); // bind the buffer
  glBufferData(GL_ARRAY_BUFFER, 4 * (N_FOR_VIS) * sizeof(GLfloat), bodies.get(), GL_DYNAMIC_DRAW); // transfer data

  glEnableVertexAttribArray(positionLocation);
  glVertexAttribPointer((GLuint)positionLocation, 4, GL_FLOAT, GL_FALSE, 0, 0);

  // Bind the velocities array to the boidVAO by way of the boidVBO_velocities
  glBindBuffer(GL_ARRAY_BUFFER, boidVBO_velocities);
  glBufferData(GL_ARRAY_BUFFER, 4 * (N_FOR_VIS) * sizeof(GLfloat), bodies.get(), GL_DYNAMIC_DRAW);
  glEnableVertexAttribArray(velocitiesLocation);
  glVertexAttribPointer((GLuint)velocitiesLocation, 4, GL_FLOAT, GL_FALSE, 0, 0);

  glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, boidIBO);
  glBufferData(GL_ELEMENT_ARRAY_BUFFER, (N_FOR_VIS) * sizeof(GLuint), bindices.get(), GL_STATIC_DRAW);

  glBindVertexArray(0);
}

void initShaders(GLuint * program) {
  GLint location;

  program[PROG_BOID] = glslUtility::createProgram(
    "shaders/boid.vert.glsl",
    "shaders/boid.geom.glsl",
    "shaders/boid.frag.glsl", attributeLocations, 2);
    glUseProgram(program[PROG_BOID]);

    if ((location = glGetUniformLocation(program[PROG_BOID], "u_projMatrix")) != -1) {
      glUniformMatrix4fv(location, 1, GL_FALSE, &projection[0][0]);
    }
    if ((location = glGetUniformLocation(program[PROG_BOID], "u_cameraPos")) != -1) {
      glUniform3fv(location, 1, &cameraPosition[0]);
    }
  }

  //====================================
  // Main loop
  //====================================
  void runCUDA() {
    // Map the OpenGL buffers for CUDA writes; OpenGL can use them again after unmapping.

    float *dptrVertPositions = NULL;
    float *dptrVertVelocities = NULL;

    checkCuda(cudaGLMapBufferObject((void**)&dptrVertPositions, boidVBO_positions), "map position VBO");
    positionsMapped = true;
    checkCuda(cudaGLMapBufferObject((void**)&dptrVertVelocities, boidVBO_velocities), "map velocity VBO");
    velocitiesMapped = true;

    // Advance the selected simulation by one time step.
    #if UNIFORM_GRID && COHERENT_GRID
    Boids::stepSimulationCoherentGrid(DT);
    #elif UNIFORM_GRID
    Boids::stepSimulationScatteredGrid(DT);
    #else
    Boids::stepSimulationNaive(DT);
    #endif

    #if VISUALIZE
    Boids::copyBoidsToVBO(dptrVertPositions, dptrVertVelocities);
    #endif
    // Return both buffers to OpenGL for rendering.
    checkCuda(cudaGLUnmapBufferObject(boidVBO_positions), "unmap position VBO");
    positionsMapped = false;
    checkCuda(cudaGLUnmapBufferObject(boidVBO_velocities), "unmap velocity VBO");
    velocitiesMapped = false;
  }

namespace {

// Shared by interactive rendering and the fixed-frame benchmark.
void renderFrame(double fps) {
  runCUDA();

  std::ostringstream title;
  title.imbue(std::locale::classic());
  if (benchmarkOptions.enabled) {
    title << "[benchmark] " << selectedAlgorithm() << " N=" << N_FOR_VIS;
  } else {
    title << '[' << std::fixed << std::setprecision(1) << fps << " fps]";
  }
  title << ' ' << deviceName;
  glfwSetWindowTitle(window, title.str().c_str());

  glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
#if VISUALIZE
  glUseProgram(program[PROG_BOID]);
  glBindVertexArray(boidVAO);
  glPointSize((GLfloat)pointSize);
  glDrawElements(GL_POINTS, N_FOR_VIS, GL_UNSIGNED_INT, 0);
  glPointSize(1.0f);
  glUseProgram(0);
  glBindVertexArray(0);
  glfwSwapBuffers(window);
#endif
}

void requireBenchmarkWindow() {
  if (!glfwFailure.empty()) {
    throw std::runtime_error(glfwFailure);
  }
  if (glfwWindowShouldClose(window)) {
    throw std::runtime_error("Benchmark interrupted: window closed before a complete sample was saved");
  }
  if (windowInvalidated || glfwGetWindowAttrib(window, GLFW_ICONIFIED)) {
    throw std::runtime_error("Benchmark invalidated: window/framebuffer resized or window minimized");
  }
}

void finishGpuWork() {
  checkCuda(cudaDeviceSynchronize(), "finish CUDA frame work");
  glFinish();
}

void runVisualBenchmark(VisualBenchmark::CsvWriter& csv) {
  using Clock = std::chrono::steady_clock;
  VisualBenchmark::RunInfo info;
  info.algorithm = selectedAlgorithm();
  info.simulation = Boids::getBenchmarkConfig();
  info.boids = N_FOR_VIS;
  info.dt = DT;
  info.gpuName = activeDevice.name;
  info.computeCapability = std::to_string(activeDevice.major) + "." + std::to_string(activeDevice.minor);
  info.buildConfig = BOIDS_VIEWER_BUILD_CONFIG;
  checkCuda(cudaGetDevice(&info.deviceIndex), "cudaGetDevice");
  checkCuda(cudaRuntimeGetVersion(&info.runtimeVersion), "cudaRuntimeGetVersion");
  checkCuda(cudaDriverGetVersion(&info.driverVersion), "cudaDriverGetVersion");
  const GLubyte* renderer = glGetString(GL_RENDERER);
  const GLubyte* version = glGetString(GL_VERSION);
  if (!renderer || !version) {
    throw std::runtime_error("Cannot query the active OpenGL renderer/version");
  }
  info.glRenderer = reinterpret_cast<const char*>(renderer);
  info.glVersion = reinterpret_cast<const char*>(version);
  info.pointSize = pointSize;
  info.cameraTheta = theta;
  info.cameraPhi = phi;
  info.cameraZoom = zoom;
  info.lookAtX = lookAt.x;
  info.lookAtY = lookAt.y;
  info.lookAtZ = lookAt.z;

  glfwPollEvents();
  glfwGetWindowSize(window, &info.windowWidth, &info.windowHeight);
  glfwGetFramebufferSize(window, &info.framebufferWidth, &info.framebufferHeight);
  if (info.framebufferWidth <= 0 || info.framebufferHeight <= 0) {
    throw std::runtime_error("Benchmark requires a nonempty framebuffer");
  }
  measuredWindowWidth = info.windowWidth;
  measuredWindowHeight = info.windowHeight;
  measuredFramebufferWidth = info.framebufferWidth;
  measuredFramebufferHeight = info.framebufferHeight;
  watchWindowState = true;
  requireBenchmarkWindow();
  glViewport(0, 0, info.framebufferWidth, info.framebufferHeight);
  checkGl("benchmark setup");

  if (info.buildConfig != "Release") {
    std::cerr << "Warning: build configuration is " << info.buildConfig
              << "; do not use this run for formal performance analysis.\n";
  }
  std::cout << "Visual benchmark: " << info.algorithm << ", N=" << info.boids
            << ", block=" << info.simulation.blockSize
            << ", compiled grid search=" << (info.simulation.gridLooping ? "dynamic" : "fixed")
            << ", fixed neighbor cells=" << info.simulation.neighborCells
            << ", cell width=" << info.simulation.cellWidth
            << ", compiled Coherent kernel=" << Boids::coherentKernelName(info.simulation.coherentKernel)
            << ", compiled shared tile=" << info.simulation.sharedTileSize
            << ", build=" << info.buildConfig << "\nGPU: " << info.gpuName
            << "\nWarmup frames: " << benchmarkOptions.warmup
            << ", measured frames: " << benchmarkOptions.frames
            << ", repeat: " << benchmarkOptions.repeatIndex
            << "\nSwap interval requested: 0 (check driver VSync/frame-cap settings).\n"
            << "Appending one complete sample to: " << benchmarkOptions.csv << std::endl;

  for (int completed = 0; completed < benchmarkOptions.warmup; ++completed) {
    glfwPollEvents();
    requireBenchmarkWindow();
    renderFrame(0.0);
  }
  finishGpuWork();
  checkGl("warmup frames");
  requireBenchmarkWindow();

  const auto start = Clock::now();
  for (int completed = 0; completed < benchmarkOptions.frames; ++completed) {
    glfwPollEvents();
    requireBenchmarkWindow();
    renderFrame(0.0);
  }
  // Only drain at batch boundaries; no new per-frame GPU synchronization.
  finishGpuWork();
  const auto stop = Clock::now();
  checkGl("measured frames");
  // Catch events from the last frame, too, before accepting a sample.
  glfwPollEvents();
  requireBenchmarkWindow();
  const double elapsedMs = std::chrono::duration<double, std::milli>(stop - start).count();
  const std::string row = VisualBenchmark::makeCsvRow(benchmarkOptions, info, elapsedMs);
  csv.append(row);
  std::cout << "Completed " << benchmarkOptions.warmup << " warmup + "
            << benchmarkOptions.frames << " measured frames: " << std::fixed
            << std::setprecision(6) << elapsedMs / benchmarkOptions.frames
            << " wall ms/frame, " << std::setprecision(2)
            << 1000.0 * benchmarkOptions.frames / elapsedMs << " fps\n";
  std::cout.flush();
  if (!std::cout) {
    throw std::runtime_error("Failed to write benchmark console output");
  }
}

void cleanupResources() noexcept {
  watchWindowState = false;
  // Release interop resources while the GL context still exists.
  if (glReady && window) {
    glFinish();
  }
  if (positionsMapped) {
    cudaGLUnmapBufferObject(boidVBO_positions);
    positionsMapped = false;
  }
  if (velocitiesMapped) {
    cudaGLUnmapBufferObject(boidVBO_velocities);
    velocitiesMapped = false;
  }
  if (positionsRegistered) {
    cudaGLUnregisterBufferObject(boidVBO_positions);
    positionsRegistered = false;
  }
  if (velocitiesRegistered) {
    cudaGLUnregisterBufferObject(boidVBO_velocities);
    velocitiesRegistered = false;
  }
  if (simulationInitialized) {
    Boids::endSimulation();
    simulationInitialized = false;
  }
  if (glReady && window) {
    glDeleteBuffers(1, &boidVBO_positions);
    glDeleteBuffers(1, &boidVBO_velocities);
    glDeleteBuffers(1, &boidIBO);
    glDeleteVertexArrays(1, &boidVAO);
    if (program[PROG_BOID]) {
      glUseProgram(0);
      GLuint shaders[3]{};
      GLsizei count = 0;
      glGetAttachedShaders(program[PROG_BOID], 3, &count, shaders);
      for (GLsizei i = 0; i < count; ++i) {
        glDetachShader(program[PROG_BOID], shaders[i]);
        glDeleteShader(shaders[i]);
      }
      glDeleteProgram(program[PROG_BOID]);
    }
  }
  if (window) {
    glfwDestroyWindow(window);
    window = nullptr;
  }
  if (glfwInitialized) {
    glfwTerminate();
    glfwInitialized = false;
  }
  glReady = false;
}
} // namespace

void mainLoop() {
  Boids::unitTest(); // Existing setup example, excluded from benchmark mode.
  double fps = 0.0;
  double timebase = glfwGetTime();
  int frame = 0;
  while (!glfwWindowShouldClose(window)) {
    glfwPollEvents();
    if (glfwWindowShouldClose(window)) {
      break;
    }
    renderFrame(fps);
    ++frame;
    const double time = glfwGetTime();
    if (time - timebase > 1.0) {
      fps = frame / (time - timebase);
      timebase = time;
      frame = 0;
    }
  }
}

  void errorCallback(int error, const char *description) {
    fprintf(stderr, "error %d: %s\n", error, description);
    if (benchmarkOptions.enabled) {
      glfwFailure = std::string("GLFW error: ") + description;
    }
  }

  void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, GL_TRUE);
    }
  }

  void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    if (benchmarkOptions.enabled) {
      return;
    }
    leftMousePressed = (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS);
    rightMousePressed = (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS);
  }

  void mousePositionCallback(GLFWwindow* window, double xpos, double ypos) {
    if (benchmarkOptions.enabled) {
      return;
    }
    if (leftMousePressed) {
      // compute new camera parameters
      phi += (xpos - lastX) / width;
      theta -= (ypos - lastY) / height;
      theta = std::fmax(0.01f, std::fmin(theta, 3.14f));
      updateCamera();
    }
    else if (rightMousePressed) {
      zoom += (ypos - lastY) / height;
      zoom = std::fmax(0.1f, std::fmin(zoom, 5.0f));
      updateCamera();
    }

	lastX = xpos;
	lastY = ypos;
  }

  void updateCamera() {
    cameraPosition.x = zoom * sin(phi) * sin(theta);
    cameraPosition.z = zoom * cos(theta);
    cameraPosition.y = zoom * cos(phi) * sin(theta);
    cameraPosition += lookAt;

    projection = glm::perspective(fovy, float(width) / float(height), zNear, zFar);
    glm::mat4 view = glm::lookAt(cameraPosition, lookAt, glm::vec3(0, 0, 1));
    projection = projection * view;

    // initShaders needs the camera values before the shader program exists.
    if (program[PROG_BOID] == 0) {
      return;
    }

    GLint location;

    glUseProgram(program[PROG_BOID]);
    if ((location = glGetUniformLocation(program[PROG_BOID], "u_projMatrix")) != -1) {
      glUniformMatrix4fv(location, 1, GL_FALSE, &projection[0][0]);
    }
  }
