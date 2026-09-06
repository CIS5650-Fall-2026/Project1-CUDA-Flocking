/**
* @file      main.cpp
* @brief     Example Boids flocking simulation for CIS 5650
* @authors   Liam Boone, Kai Ninomiya, Kangning (Gary) Li
* @date      2013-2017
* @copyright University of Pennsylvania
*/

#include "main.hpp"
#include "kernel.h"

#include <iostream>
#include <memory>
#include <sstream>
#include <chrono>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <stdexcept>
#include <vector>

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <glm/gtc/matrix_transform.hpp>

// ================
// Configuration
// ================

int N_FOR_VIS = 5000;
const float DT = 0.2f;
int simulationMode = 2, launchBlock = 128, frameLimit = 0, warmup = 100;
float cellMultiplier = 2.f, initialExtent = 100.f;
bool headless = false, testOnly = false;
std::string captureDirectory;
cudaGraphicsResource *positionResource = nullptr, *velocityResource = nullptr;
void cudaCheck(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}
void step() {
  if (simulationMode == 0) Boids::stepSimulationNaive(DT);
  else if (simulationMode == 1) Boids::stepSimulationScatteredGrid(DT);
  else if (simulationMode == 2) Boids::stepSimulationCoherentGrid(DT);
  else if (simulationMode == 3) Boids::stepSimulationLoopGrid(DT);
  else Boids::stepSimulationSharedGrid(DT);
}
void report(double ms, double gpuMs) {
  const char* names[] = {"naive", "scattered", "coherent", "loop", "shared"};
  std::cout << "mode,n,block,cell_multiplier,visualize,frames,wall_ms,gpu_ms,fps,extent\n"
            << names[simulationMode] << ',' << N_FOR_VIS << ',' << launchBlock << ','
            << cellMultiplier << ',' << !headless << ',' << frameLimit << ','
            << std::fixed << std::setprecision(6) << ms << ',' << gpuMs << ',' << 1000.0/ms << ',' << initialExtent << std::endl;
}
void benchmarkHeadless() {
  Boids::initSimulation(N_FOR_VIS);
  for(int i=0;i<warmup;++i) step();
  cudaCheck(cudaDeviceSynchronize());
  cudaEvent_t begin,end; cudaCheck(cudaEventCreate(&begin)); cudaCheck(cudaEventCreate(&end));
  auto start=std::chrono::steady_clock::now();
  cudaCheck(cudaEventRecord(begin));
  for(int i=0;i<frameLimit;++i) step();
  cudaCheck(cudaEventRecord(end)); cudaCheck(cudaEventSynchronize(end));
  double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  float gpu=0; cudaCheck(cudaEventElapsedTime(&gpu,begin,end));
  report(elapsed/frameLimit,gpu/frameLimit);
  cudaCheck(cudaEventDestroy(begin)); cudaCheck(cudaEventDestroy(end));
  Boids::endSimulation();
}
int main(int argc, char* argv[]) {
  try {
    for(int i=1;i<argc;++i) {
      std::string option=argv[i];
      if(option=="--headless")headless=true;
      else if(option=="--test")testOnly=true;
      else if(option=="--help") {
        std::cout << "--mode naive|scattered|coherent|loop|shared --boids N --block 32..1024 --cell 0.5..4 --extent 0..100\n"
                     "--headless --frames N --warmup N --capture DIR --test\n"; return 0;
      } else {
        if(++i>=argc)throw std::runtime_error("Missing value for "+option);
        std::string value=argv[i];
        if(option=="--mode") { if(value=="naive")simulationMode=0;else if(value=="scattered")simulationMode=1;else if(value=="coherent")simulationMode=2;else if(value=="loop")simulationMode=3;else if(value=="shared")simulationMode=4;else throw std::runtime_error("Invalid mode"); }
        else if(option=="--boids")N_FOR_VIS=std::stoi(value);
        else if(option=="--block")launchBlock=std::stoi(value);
        else if(option=="--cell")cellMultiplier=std::stof(value);
        else if(option=="--extent")initialExtent=std::stof(value);
        else if(option=="--frames")frameLimit=std::stoi(value);
        else if(option=="--warmup")warmup=std::stoi(value);
        else if(option=="--capture")captureDirectory=value;
        else throw std::runtime_error("Unknown option: "+option);
      }
    }
    if(N_FOR_VIS<1 || warmup<0 || frameLimit<0)throw std::runtime_error("Invalid count");
    if(headless && !captureDirectory.empty())throw std::runtime_error("Capture requires rendering");
    if(testOnly) {Boids::unitTest();return 0;}
    Boids::configure(launchBlock,cellMultiplier,initialExtent);
    if(headless) {if(!frameLimit)frameLimit=300;benchmarkHeadless();return 0;}
    projectName = "Chen Cheng: CUDA Boids";
    if (!captureDirectory.empty())std::filesystem::create_directories(captureDirectory);
    if (!init(argc,argv))return 1;
    mainLoop();
    Boids::endSimulation();
    return 0;
  } catch(const std::exception& e) {std::cerr << "Error: " << e.what() << std::endl;return 1;}
}

//-------------------------------
//---------RUNTIME STUFF---------
//-------------------------------

std::string deviceName;
GLFWwindow *window;

/**
* Initialization of CUDA and GLFW.
*/
bool init(int argc, char **argv) {
  // Set window title to "Student Name: [SM 2.0] GPU Name"
  cudaDeviceProp deviceProp;
  int gpuDevice = 0;
  int device_count = 0;
  cudaCheck(cudaGetDeviceCount(&device_count));
  if (gpuDevice >= device_count) {
    std::cout
    << "Error: GPU device number is greater than the number of devices!"
    << " Perhaps a CUDA-capable GPU is not installed?"
    << std::endl;
    return false;
  }
  cudaCheck(cudaGetDeviceProperties(&deviceProp, gpuDevice));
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

  glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
  glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
  glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE);
  glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);

  window = glfwCreateWindow(width, height, deviceName.c_str(), NULL, NULL);
  if (!window) {
    glfwTerminate();
    return false;
  }
  glfwMakeContextCurrent(window);
  glfwSwapInterval(0);
  glfwSetKeyCallback(window, keyCallback);
  glfwSetCursorPosCallback(window, mousePositionCallback);
  glfwSetMouseButtonCallback(window, mouseButtonCallback);

  glewExperimental = GL_TRUE;
  if (glewInit() != GLEW_OK) {
    return false;
  }

  // Initialize drawing state
  initVAO();

  unsigned int compatibleCount = 0;
  int compatibleDevices[8];
  cudaCheck(cudaGLGetDevices(&compatibleCount, compatibleDevices, 8, cudaGLDeviceListAll));
  if(!compatibleCount)throw std::runtime_error("OpenGL context has no CUDA-compatible device");
  cudaCheck(cudaSetDevice(compatibleDevices[0]));
  cudaCheck(cudaGraphicsGLRegisterBuffer(&positionResource,boidVBO_positions,cudaGraphicsMapFlagsWriteDiscard));
  cudaCheck(cudaGraphicsGLRegisterBuffer(&velocityResource,boidVBO_velocities,cudaGraphicsMapFlagsWriteDiscard));

  // Initialize N-body simulation
  Boids::initSimulation(N_FOR_VIS);

  initShaders(program);

  updateCamera();

  glEnable(GL_DEPTH_TEST);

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
    step();
    cudaGraphicsResource* resources[] = {positionResource,velocityResource};
    cudaCheck(cudaGraphicsMapResources(2,resources));
    float *p,*v; size_t bytes;
    cudaCheck(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&p),&bytes,positionResource));
    cudaCheck(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&v),&bytes,velocityResource));
    Boids::copyBoidsToVBO(p,v);
    cudaCheck(cudaGraphicsUnmapResources(2,resources));
  }
  void captureFrame(int frame) {
    int w,h;glfwGetFramebufferSize(window,&w,&h);
    std::vector<unsigned char> pixels(w*h*3);
    glPixelStorei(GL_PACK_ALIGNMENT,1);
    glReadBuffer(GL_BACK);glReadPixels(0,0,w,h,GL_RGB,GL_UNSIGNED_BYTE,pixels.data());
    std::ostringstream path;path<<captureDirectory<<"/frame-"<<std::setw(5)<<std::setfill('0')<<frame<<".ppm";
    std::ofstream out(path.str(),std::ios::binary);
    if(!out)throw std::runtime_error("Cannot write capture");
    out<<"P6\n"<<w<<' '<<h<<"\n255\n";
    for(int y=h-1;y>=0;--y)out.write(reinterpret_cast<const char*>(pixels.data()+y*w*3),w*3);
  }
  void drawFrame() {
    int w,h;glfwGetFramebufferSize(window,&w,&h);glViewport(0,0,w,h);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glUseProgram(program[PROG_BOID]);glBindVertexArray(boidVAO);
    glPointSize((GLfloat)pointSize);
    glDrawElements(GL_POINTS,N_FOR_VIS,GL_UNSIGNED_INT,0);
    glBindVertexArray(0);glUseProgram(0);
  }
  void mainLoop() {
    for(int i=0;i<warmup;++i) {runCUDA();drawFrame();glfwSwapBuffers(window);glfwPollEvents();}
    cudaCheck(cudaDeviceSynchronize());glFinish();
    auto start=std::chrono::steady_clock::now(),last=start;
    int frame=0,lastFrame=0;
    while(!glfwWindowShouldClose(window) && (!frameLimit || frame<frameLimit)) {
      glfwPollEvents();runCUDA();drawFrame();
      if(!captureDirectory.empty() && frame%5==0)captureFrame(frame);
      glfwSwapBuffers(window);++frame;
      auto now=std::chrono::steady_clock::now();
      double elapsed=std::chrono::duration<double>(now-last).count();
      if(elapsed>=1.0) {
        std::ostringstream title;title<<deviceName<<" | "<<N_FOR_VIS<<" boids | "<<int((frame-lastFrame)/elapsed)<<" fps";
        glfwSetWindowTitle(window,title.str().c_str());last=now;lastFrame=frame;
      }
    }
    cudaCheck(cudaDeviceSynchronize());glFinish();
    double elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    if(frame) {frameLimit=frame;report(elapsed/frame,-1.0);}
    cudaCheck(cudaGraphicsUnregisterResource(positionResource));
    cudaCheck(cudaGraphicsUnregisterResource(velocityResource));
    glDeleteBuffers(1,&boidVBO_positions);glDeleteBuffers(1,&boidVBO_velocities);glDeleteBuffers(1,&boidIBO);
    glDeleteVertexArrays(1,&boidVAO);glDeleteProgram(program[PROG_BOID]);
    glfwDestroyWindow(window);glfwTerminate();
  }

  void errorCallback(int error, const char *description) {
    fprintf(stderr, "error %d: %s\n", error, description);
  }

  void keyCallback(GLFWwindow* window, int key, int scancode, int action, int mods) {
    if (key == GLFW_KEY_ESCAPE && action == GLFW_PRESS) {
      glfwSetWindowShouldClose(window, GL_TRUE);
    }
  }

  void mouseButtonCallback(GLFWwindow* window, int button, int action, int mods) {
    leftMousePressed = (button == GLFW_MOUSE_BUTTON_LEFT && action == GLFW_PRESS);
    rightMousePressed = (button == GLFW_MOUSE_BUTTON_RIGHT && action == GLFW_PRESS);
  }

  void mousePositionCallback(GLFWwindow* window, double xpos, double ypos) {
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

    GLint location;

    glUseProgram(program[PROG_BOID]);
    if ((location = glGetUniformLocation(program[PROG_BOID], "u_projMatrix")) != -1) {
      glUniformMatrix4fv(location, 1, GL_FALSE, &projection[0][0]);
    }
  }
