/*
    Copyright 2017 Zheyong Fan and GPUMD development team
    This file is part of GPUMD.
    GPUMD is free software: you can redistribute it and/or modify
    it under the terms of the GNU Lesser General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.
    GPUMD is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU Lesser General Public License for more details.
    You should have received a copy of the GNU Lesser General Public License
    along with GPUMD.  If not, see <https://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
Major contributor:
  Qing'an Li: Initial implementation.
------------------------------------------------------------------------------*/

#ifdef USE_JSE
#include "jse.cuh"
#include "utilities/error.cuh"
#include <climits>
#include <cstdint>
#include <iostream>

#ifdef JVM_LIB_PATH
#include <windows.h>
static void* sJvmDllHandle = NULL;
#endif

static jboolean initJVM_(JNIEnv** rEnv)
{
#ifdef JVM_LIB_PATH
  if (sJvmDllHandle == NULL) {
    sJvmDllHandle = (void*)LoadLibrary(JVM_LIB_PATH);
    if (sJvmDllHandle == NULL) {
      fprintf(stderr, "Fail to open jvm lib in %s\n", JVM_LIB_PATH);
      return JNI_FALSE;
    }
  }
#endif
  JavaVM* tJVM = NULL;
  jsize tNVMs;
  JNI_GetCreatedJavaVMs(&tJVM, 1, &tNVMs);
  if (tJVM != NULL) {
    (tJVM)->AttachCurrentThreadAsDaemon((void**)rEnv, NULL);
    return JNI_TRUE;
  }
  JavaVMInitArgs tVMArgs;
  JavaVMOption tOptions[4];
  tOptions[0].optionString = (char*)JVM_CLASS_PATH;
  tOptions[1].optionString = (char*)"-Xmx1g";
  tOptions[2].optionString = (char*)"--enable-native-access=ALL-UNNAMED";
  tOptions[3].optionString = (char*)"-Djdk.lang.processReaperUseDefaultStackSize=true";
  tVMArgs.version = JNI_VERSION_1_6;
  tVMArgs.nOptions = 4;
  tVMArgs.options = tOptions;
  tVMArgs.ignoreUnrecognized = JNI_TRUE;

  jint tOut = JNI_CreateJavaVM(&tJVM, (void**)rEnv, &tVMArgs);
  return tOut == JNI_OK ? JNI_TRUE : JNI_FALSE;
}
static jboolean exceptionCheck_(JNIEnv* aEnv)
{
  if (aEnv->ExceptionCheck()) {
    aEnv->ExceptionDescribe();
    aEnv->ExceptionClear();
    return JNI_TRUE;
  }
  return JNI_FALSE;
}

static jclass GPUMDPOT_CLAZZ = NULL;
static jclass STRING_CLAZZ = NULL;

static jboolean cacheJClass_(JNIEnv* aEnv)
{
  if (GPUMDPOT_CLAZZ == NULL) {
    jclass clazz = aEnv->FindClass("jse/gpumd/GpumdPotential");
    if (aEnv->ExceptionCheck())
      return JNI_FALSE;
    GPUMDPOT_CLAZZ = (jclass)aEnv->NewGlobalRef(clazz);
    aEnv->DeleteLocalRef(clazz);
  }
  if (STRING_CLAZZ == NULL) {
    jclass clazz = aEnv->FindClass("java/lang/String");
    if (aEnv->ExceptionCheck())
      return JNI_FALSE;
    STRING_CLAZZ = (jclass)aEnv->NewGlobalRef(clazz);
    aEnv->DeleteLocalRef(clazz);
  }
  return JNI_TRUE;
}
static void uncacheJClass_(JNIEnv* aEnv)
{
  if (GPUMDPOT_CLAZZ != NULL) {
    aEnv->DeleteGlobalRef(GPUMDPOT_CLAZZ);
    GPUMDPOT_CLAZZ = NULL;
  }
  if (STRING_CLAZZ != NULL) {
    aEnv->DeleteGlobalRef(STRING_CLAZZ);
    STRING_CLAZZ = NULL;
  }
}

static jmethodID sOf = 0;
static jmethodID sClose = 0;
static jmethodID sRcutMax = 0;
static jmethodID sCompute = 0;

static jobject newJObject_(JNIEnv* aEnv, const std::vector<std::string>& tokens)
{
  jobject rOut = NULL;

  const jsize nargs = (jsize)tokens.size() - 1;
  jobjectArray tJArgs = aEnv->NewObjectArray(nargs, STRING_CLAZZ, NULL);
  for (int i = 0; i < nargs; ++i) {
    jstring tStr = aEnv->NewStringUTF(tokens[i + 1].c_str());
    aEnv->SetObjectArrayElement(tJArgs, i, tStr);
    aEnv->DeleteLocalRef(tStr);
  }
  jstring tJArg = aEnv->NewStringUTF(tokens[2].c_str());
  if (
    sOf || (sOf = aEnv->GetStaticMethodID(
              GPUMDPOT_CLAZZ,
              "of",
              "(Ljava/lang/String;[Ljava/lang/String;)Ljse/gpumd/GpumdPotential;"))) {
    rOut = aEnv->CallStaticObjectMethod(GPUMDPOT_CLAZZ, sOf, tJArg, tJArgs);
  }
  aEnv->DeleteLocalRef(tJArg);
  aEnv->DeleteLocalRef(tJArgs);

  return rOut;
}
static double rcutMax_(JNIEnv* aEnv, jobject aSelf)
{
  if (sRcutMax || (sRcutMax = aEnv->GetMethodID(GPUMDPOT_CLAZZ, "rcutMax", "()D"))) {
    return aEnv->CallDoubleMethod(aSelf, sRcutMax);
  }
  return 0.0;
}
static void close_(JNIEnv* aEnv, jobject aSelf)
{
  if (sClose || (sClose = aEnv->GetMethodID(GPUMDPOT_CLAZZ, "close", "()V"))) {
    aEnv->CallVoidMethod(aSelf, sClose);
  }
}
static void compute_(
  JNIEnv* aEnv,
  jobject aSelf,
  const int number_of_particles,
  const int boxPrism,
  const int pbcX,
  const int pbcY,
  const int pbcZ,
  const double ax,
  const double ay,
  const double az,
  const double bx,
  const double by,
  const double bz,
  const double cx,
  const double cy,
  const double cz,
  const double* g_posx,
  const double* g_posy,
  const double* g_posz,
  const int* g_type,
  double* g_fx,
  double* g_fy,
  double* g_fz,
  double* g_virial,
  double* g_potential)
{
  if (
    sCompute ||
    (sCompute = aEnv->GetMethodID(GPUMDPOT_CLAZZ, "compute_", "(IZZZZDDDDDDDDDJJJJJJJJJ)V"))) {
    return aEnv->CallVoidMethod(
      aSelf,
      sCompute,
      (jint)number_of_particles,
      boxPrism ? JNI_TRUE : JNI_FALSE,
      pbcX ? JNI_TRUE : JNI_FALSE,
      pbcY ? JNI_TRUE : JNI_FALSE,
      pbcZ ? JNI_TRUE : JNI_FALSE,
      ax,
      ay,
      az,
      bx,
      by,
      bz,
      cx,
      cy,
      cz,
      (jlong)(intptr_t)g_posx,
      (jlong)(intptr_t)g_posy,
      (jlong)(intptr_t)g_posz,
      (jlong)(intptr_t)g_type,
      (jlong)(intptr_t)g_fx,
      (jlong)(intptr_t)g_fy,
      (jlong)(intptr_t)g_fz,
      (jlong)(intptr_t)g_virial,
      (jlong)(intptr_t)g_potential);
  }
}

JsePot::JsePot(const std::vector<std::string>& tokens)
{
  if (mEnv_ == NULL) {
    jboolean tSuc = initJVM_(&mEnv_);
    if (!tSuc)
      PRINT_INPUT_ERROR("Fail to init jvm");
    if (mEnv_ == NULL)
      PRINT_INPUT_ERROR("Fail to get jni env");
  }
  jboolean tSuc = cacheJClass_(mEnv_);
  if (exceptionCheck_(mEnv_) || !tSuc)
    PRINT_INPUT_ERROR("Fail to cache java class GpumdPotential");
  jobject tObj = newJObject_(mEnv_, tokens);
  if (exceptionCheck_(mEnv_) || tObj == NULL)
    PRINT_INPUT_ERROR("Fail to create java object GpumdPotential");
  if (mCore_ != NULL)
    mEnv_->DeleteGlobalRef(mCore_);
  mCore_ = mEnv_->NewGlobalRef(tObj);
  mEnv_->DeleteLocalRef(tObj);

  rc = rcutMax_(mEnv_, mCore_);
  if (exceptionCheck_(mEnv_))
    PRINT_INPUT_ERROR("Fail to get rcutMax");
  if (!(std::isfinite(rc) && rc > 0.0)) {
    PRINT_INPUT_ERROR("Invalid cutoff returned by rcutMax()");
  }
  printf("    max cutoff = %g A.\n", rc);
}

JsePot::~JsePot(void)
{
  if (mCore_ != NULL && mEnv_ != NULL) {
    close_(mEnv_, mCore_);
    exceptionCheck_(mEnv_);

    mEnv_->DeleteGlobalRef(mCore_);
    mCore_ = NULL;
    uncacheJClass_(mEnv_);
  }
}

void JsePot::compute(const Force_Input& input)
{
  const int number_of_atoms = input.number_of_atoms;
  const double* position = input.position.data();
  double* force = input.force.data();
  Box& box = input.box;

  compute_(
    mEnv_,
    mCore_,
    number_of_atoms,
    box.is_orthogonal ? 0 : 1,
    box.pbc_x ? 1 : 0,
    box.pbc_y ? 1 : 0,
    box.pbc_z ? 1 : 0,
    box.cpu_h[0],
    box.cpu_h[3],
    box.cpu_h[6],
    box.cpu_h[1],
    box.cpu_h[4],
    box.cpu_h[7],
    box.cpu_h[2],
    box.cpu_h[5],
    box.cpu_h[8],
    position,
    position + number_of_atoms,
    position + number_of_atoms * 2,
    input.type.data(),
    force,
    force + number_of_atoms,
    force + 2 * number_of_atoms,
    input.virial.data(),
    input.potential.data());
  if (exceptionCheck_(mEnv_))
    PRINT_INPUT_ERROR("Fail when call computeGpumd");
}
#endif
