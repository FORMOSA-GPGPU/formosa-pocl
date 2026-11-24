/* clFlush must let queued commands reach the device without a blocking wait.
 * Each case queues a command behind a non-blocking write, calls clFlush, and
 * then only observes completion. */
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define NUM_INTS 256
#define TIMEOUT_SECONDS 30
#define CHAIN_LENGTH 1000
#define CHAIN_STACK_BYTES (64 * 1024)

static const char *kernel_source =
    "kernel void increment(global const int *src, global int *dst) {\n"
    "  dst[get_global_id(0)] = src[get_global_id(0)] + 1;\n"
    "}\n";

typedef struct {
  cl_context context;
  cl_command_queue queue;
  cl_kernel kernel;
  cl_mem src;
  cl_mem dst;
  int input[NUM_INTS];
} fixture_t;

static double now_seconds(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Observes the event without calling anything that waits on the device. */
static int poll_event_until_complete(cl_event event, const char *name) {
  const double deadline = now_seconds() + TIMEOUT_SECONDS;
  while (now_seconds() < deadline) {
    cl_int status = CL_QUEUED;
    const cl_int err = clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS,
                                      sizeof(status), &status, NULL);
    if (err != CL_SUCCESS || status < 0) {
      printf("[FAIL] %s: err %d, event status %d\n", name, err, status);
      return 1;
    }
    if (status == CL_COMPLETE) return 0;
    usleep(1000);
  }
  printf("[FAIL] %s: no progress after clFlush within %d s\n", name,
         TIMEOUT_SECONDS);
  return 1;
}

static void CL_CALLBACK mark_complete(cl_event event, cl_int status,
                                      void *user_data) {
  (void)event;
  atomic_store((atomic_int *)user_data, status == CL_COMPLETE ? 1 : -1);
}

/* Observes only the callback's flag, without any further OpenCL call. */
static int wait_for_callback(atomic_int *fired, const char *name) {
  const double deadline = now_seconds() + TIMEOUT_SECONDS;
  while (now_seconds() < deadline) {
    const int value = atomic_load(fired);
    if (value == 1) return 0;
    if (value < 0) {
      printf("[FAIL] %s: callback reported a failed command\n", name);
      return 1;
    }
    usleep(1000);
  }
  printf("[FAIL] %s: no callback after clFlush within %d s\n", name,
         TIMEOUT_SECONDS);
  return 1;
}

static int check_dst(const fixture_t *f, int delta, const char *name) {
  int output[NUM_INTS];
  const cl_int err = clEnqueueReadBuffer(f->queue, f->dst, CL_TRUE, 0,
                                         sizeof(output), output, 0, NULL, NULL);
  if (err != CL_SUCCESS) {
    printf("[FAIL] %s: read: %d\n", name, err);
    return 1;
  }
  for (int i = 0; i < NUM_INTS; ++i) {
    if (output[i] != f->input[i] + delta) {
      printf("[FAIL] %s: dst[%d] = %d, expected %d\n", name, i, output[i],
             f->input[i] + delta);
      return 1;
    }
  }
  return 0;
}

static cl_int enqueue_write(fixture_t *f, int seed) {
  for (int i = 0; i < NUM_INTS; ++i) f->input[i] = seed + i;
  return clEnqueueWriteBuffer(f->queue, f->src, CL_FALSE, 0, sizeof(f->input),
                              f->input, 0, NULL, NULL);
}

static cl_int enqueue_copy(fixture_t *f, cl_event *event) {
  return clEnqueueCopyBuffer(f->queue, f->src, f->dst, 0, 0, sizeof(f->input),
                             0, NULL, event);
}

static cl_int enqueue_kernel(fixture_t *f, cl_event *event) {
  const size_t global_size = NUM_INTS;
  return clEnqueueNDRangeKernel(f->queue, f->kernel, 1, NULL, &global_size,
                                NULL, 0, NULL, event);
}

static int test_write_then_copy(fixture_t *f) {
  cl_event event = NULL;
  if (enqueue_write(f, 1000) != CL_SUCCESS ||
      enqueue_copy(f, &event) != CL_SUCCESS ||
      clFlush(f->queue) != CL_SUCCESS) {
    printf("[FAIL] write then copy: enqueue\n");
    return 1;
  }
  int failed = poll_event_until_complete(event, "write then copy");
  if (!failed) failed = check_dst(f, 0, "write then copy");
  if (!failed) clReleaseEvent(event);
  return failed;
}

static int test_write_then_kernel(fixture_t *f) {
  cl_event event = NULL;
  if (enqueue_write(f, 2000) != CL_SUCCESS ||
      enqueue_kernel(f, &event) != CL_SUCCESS ||
      clFlush(f->queue) != CL_SUCCESS) {
    printf("[FAIL] write then kernel: enqueue\n");
    return 1;
  }
  int failed = poll_event_until_complete(event, "write then kernel");
  if (!failed) failed = check_dst(f, 1, "write then kernel");
  if (!failed) clReleaseEvent(event);
  return failed;
}

static int test_callback_only(fixture_t *f) {
  static atomic_int fired;
  atomic_store(&fired, 0);
  cl_event event = NULL;
  if (enqueue_write(f, 3000) != CL_SUCCESS ||
      enqueue_copy(f, &event) != CL_SUCCESS ||
      clSetEventCallback(event, CL_COMPLETE, mark_complete, &fired) !=
          CL_SUCCESS ||
      clFlush(f->queue) != CL_SUCCESS) {
    printf("[FAIL] callback only: enqueue\n");
    return 1;
  }
  int failed = wait_for_callback(&fired, "callback only");
  if (!failed) failed = check_dst(f, 0, "callback only");
  if (!failed) clReleaseEvent(event);
  return failed;
}

/* The commands are already flushed when the user event releases them. */
static int test_user_event(fixture_t *f) {
  cl_int err;
  cl_event user_event = clCreateUserEvent(f->context, &err);
  cl_event event = NULL;
  for (int i = 0; i < NUM_INTS; ++i) f->input[i] = 4000 + i;
  if (err != CL_SUCCESS ||
      clEnqueueWriteBuffer(f->queue, f->src, CL_FALSE, 0, sizeof(f->input),
                           f->input, 1, &user_event, NULL) != CL_SUCCESS ||
      enqueue_copy(f, &event) != CL_SUCCESS ||
      clFlush(f->queue) != CL_SUCCESS ||
      clSetUserEventStatus(user_event, CL_COMPLETE) != CL_SUCCESS) {
    printf("[FAIL] user event: enqueue\n");
    return 1;
  }
  int failed = poll_event_until_complete(event, "user event");
  if (!failed) failed = check_dst(f, 0, "user event");
  if (!failed) {
    clReleaseEvent(event);
    clReleaseEvent(user_event);
  }
  return failed;
}

static void *flush_queue(void *queue) {
  clFlush((cl_command_queue)queue);
  return NULL;
}

/* Retiring each copy releases the next one; flushing on a small stack crashes
 * if that recurses once per queued command. */
static int test_long_chain(fixture_t *f) {
  static int values[CHAIN_LENGTH];
  for (int i = 0; i < CHAIN_LENGTH; ++i) {
    values[i] = i;
    if (clEnqueueWriteBuffer(f->queue, f->dst, CL_FALSE, 0, sizeof(int),
                             &values[i], 0, NULL, NULL) != CL_SUCCESS) {
      printf("[FAIL] long chain: enqueue\n");
      return 1;
    }
  }

  pthread_attr_t attr;
  pthread_t thread;
  pthread_attr_init(&attr);
  pthread_attr_setstacksize(&attr, CHAIN_STACK_BYTES);
  if (pthread_create(&thread, &attr, flush_queue, f->queue) != 0) {
    printf("[FAIL] long chain: thread\n");
    return 1;
  }
  pthread_join(thread, NULL);
  pthread_attr_destroy(&attr);

  int last = -1;
  if (clEnqueueReadBuffer(f->queue, f->dst, CL_TRUE, 0, sizeof(last), &last, 0,
                          NULL, NULL) != CL_SUCCESS ||
      last != CHAIN_LENGTH - 1) {
    printf("[FAIL] long chain: dst[0] = %d, expected %d\n", last,
           CHAIN_LENGTH - 1);
    return 1;
  }
  return 0;
}

static int setup(fixture_t *f, cl_device_id device) {
  cl_int err;
  f->context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  if (err != CL_SUCCESS) return 1;
  f->queue = clCreateCommandQueue(f->context, device, 0, &err);
  if (err != CL_SUCCESS) return 1;
  f->src = clCreateBuffer(f->context, CL_MEM_READ_WRITE, sizeof(f->input), NULL,
                          &err);
  if (err != CL_SUCCESS) return 1;
  f->dst = clCreateBuffer(f->context, CL_MEM_READ_WRITE, sizeof(f->input), NULL,
                          &err);
  if (err != CL_SUCCESS) return 1;
  cl_program program =
      clCreateProgramWithSource(f->context, 1, &kernel_source, NULL, &err);
  if (err != CL_SUCCESS) return 1;
  if (clBuildProgram(program, 1, &device, "", NULL, NULL) != CL_SUCCESS)
    return 1;
  f->kernel = clCreateKernel(program, "increment", &err);
  if (err != CL_SUCCESS) return 1;
  err = clSetKernelArg(f->kernel, 0, sizeof(cl_mem), &f->src);
  err |= clSetKernelArg(f->kernel, 1, sizeof(cl_mem), &f->dst);
  clReleaseProgram(program);
  return err != CL_SUCCESS;
}

static atomic_int released;

static void *release_context(void *context) {
  clReleaseContext((cl_context)context);
  atomic_store(&released, 1);
  return NULL;
}

static void *release_queue(void *queue) {
  clReleaseCommandQueue((cl_command_queue)queue);
  atomic_store(&released, 1);
  return NULL;
}

/* Runs a release on its own thread, so a release that deadlocks fails the test
 * instead of hanging it. */
static int release_on_thread(void *(*release)(void *), void *object,
                             const char *name) {
  pthread_t thread;
  atomic_store(&released, 0);
  if (pthread_create(&thread, NULL, release, object) != 0) {
    printf("[FAIL] %s: thread\n", name);
    return 1;
  }
  const double deadline = now_seconds() + TIMEOUT_SECONDS;
  while (!atomic_load(&released) && now_seconds() < deadline) usleep(1000);
  if (!atomic_load(&released)) {
    printf("[FAIL] %s: release did not return within %d s\n", name,
           TIMEOUT_SECONDS);
    /* The stuck thread holds PoCL's locks, so exit handlers could hang. */
    fflush(stdout);
    _exit(1);
  }
  pthread_join(thread, NULL);
  return 0;
}

/* Releasing the last user reference flushes the queue.  The flush completes
 * the queue's pending copies, which locks the queue, so it must not run under
 * the queue lock; the commands then complete without a further wait. */
static int test_release_queue_with_pending_copy(fixture_t *f,
                                                cl_device_id device) {
  const char *name = "release queue with pending copy";
  cl_int err;
  cl_command_queue queue = clCreateCommandQueue(f->context, device, 0, &err);
  cl_event event = NULL;
  for (int i = 0; i < NUM_INTS; ++i) f->input[i] = 6000 + i;
  if (err != CL_SUCCESS ||
      clEnqueueWriteBuffer(queue, f->src, CL_FALSE, 0, sizeof(f->input),
                           f->input, 0, NULL, NULL) != CL_SUCCESS ||
      clEnqueueCopyBuffer(queue, f->src, f->dst, 0, 0, sizeof(f->input), 0,
                          NULL, &event) != CL_SUCCESS) {
    printf("[FAIL] %s: enqueue\n", name);
    return 1;
  }
  if (release_on_thread(release_queue, queue, name) != 0) return 1;
  int failed = poll_event_until_complete(event, name);
  if (!failed) failed = check_dst(f, 0, name);
  if (!failed) clReleaseEvent(event);
  return failed;
}

/* Releasing a context releases its hidden queues while PoCL holds its global
 * context lock.  That must not complete another context's commands: the kernel
 * below owns the last kernel and program references, so completing it releases
 * its context, which takes the same lock. */
static int test_release_other_context(cl_device_id device) {
  fixture_t f;
  memset(&f, 0, sizeof(f));
  cl_int err;
  cl_context other = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
  if (err != CL_SUCCESS || setup(&f, device) != 0) {
    printf("[FAIL] release other context: setup\n");
    return 1;
  }
  if (enqueue_write(&f, 5000) != CL_SUCCESS ||
      enqueue_kernel(&f, NULL) != CL_SUCCESS) {
    printf("[FAIL] release other context: enqueue\n");
    return 1;
  }
  clReleaseKernel(f.kernel);

  if (release_on_thread(release_context, other, "release other context") != 0)
    return 1;

  const int failed = check_dst(&f, 1, "release other context");
  clReleaseMemObject(f.dst);
  clReleaseMemObject(f.src);
  clReleaseCommandQueue(f.queue);
  clReleaseContext(f.context);
  return failed;
}

/* Returns whether the device exposes the Formosa extension. */
static int is_formosa_device(cl_device_id device) {
  char extensions[4096];
  if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, sizeof(extensions),
                      extensions, NULL) != CL_SUCCESS)
    return 0;
  return strstr(extensions, "cl_formosa_stack_remap") != NULL;
}

int main(void) {
  cl_platform_id platform;
  cl_device_id device;
  if (clGetPlatformIDs(1, &platform, NULL) != CL_SUCCESS) {
    printf("[FAIL] no OpenCL platform\n");
    return 1;
  }
  const cl_int device_err =
      clGetDeviceIDs(platform, CL_DEVICE_TYPE_ALL, 1, &device, NULL);
  if (device_err != CL_SUCCESS || !is_formosa_device(device)) {
    printf("[SKIP] no Formosa device available\n");
    return 0;
  }

  fixture_t fixture;
  memset(&fixture, 0, sizeof(fixture));
  if (setup(&fixture, device) != 0) {
    printf("[FAIL] setup\n");
    return 1;
  }

  /* A stalled command cannot be released, so a failure exits right away. */
  if (test_write_then_copy(&fixture) != 0) return 1;
  if (test_write_then_kernel(&fixture) != 0) return 1;
  if (test_callback_only(&fixture) != 0) return 1;
  if (test_user_event(&fixture) != 0) return 1;
  if (test_long_chain(&fixture) != 0) return 1;
  if (test_release_queue_with_pending_copy(&fixture, device) != 0) return 1;
  if (test_release_other_context(device) != 0) return 1;

  clReleaseKernel(fixture.kernel);
  clReleaseMemObject(fixture.dst);
  clReleaseMemObject(fixture.src);
  clReleaseCommandQueue(fixture.queue);
  clReleaseContext(fixture.context);
  printf("Test PASSED: commands progress after clFlush\n");
  return 0;
}
