// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#ifndef FLUTTER_ONNXRUNTIME_PLATFORM_THREAD_PUMP_H_
#define FLUTTER_ONNXRUNTIME_PLATFORM_THREAD_PUMP_H_

#include <windows.h>

#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

namespace flutter_onnxruntime {

// Runs tasks on one background thread and hands their completions back to the platform thread through a message-only
// window.
//
// The Windows embedder calls plugin method handlers on the platform thread, which also runs the app's Win32 message
// loop, so a long ONNX Runtime call there freezes the window. Android, iOS and macOS avoid this with Flutter's
// background task queue, which the Windows embedder doesn't offer.
class PlatformThreadPump {
public:
  PlatformThreadPump();
  ~PlatformThreadPump();

  PlatformThreadPump(const PlatformThreadPump &) = delete;
  PlatformThreadPump &operator=(const PlatformThreadPump &) = delete;

  // Create the message-only window and start the worker thread. Must be called on the platform thread.
  void start();

  // Whether the window and the worker are up. If start() couldn't create them, the plugin runs calls inline instead.
  bool isRunning() const { return window_.load() != nullptr; }

  // Discard the queued tasks, wait for the running one to finish, then destroy the window. Must be called on the
  // platform thread.
  void stop();

  // Queue a task on the worker thread. Tasks run one at a time, in the order they were posted. Dropped after stop().
  void postTask(std::function<void()> task);

  // Queue a completion to run on the platform thread. Safe to call from any thread.
  void postCompletion(std::function<void()> completion);

private:
  static LRESULT CALLBACK windowProc(HWND window, UINT message, WPARAM wparam, LPARAM lparam);

  void runWorker();
  void drainCompletions();

  std::atomic<HWND> window_{nullptr};
  std::atomic<UINT> completion_message_{0};

  std::thread worker_;
  std::mutex task_mutex_;
  std::condition_variable task_ready_;
  std::deque<std::function<void()>> tasks_;
  bool stopping_ = false;

  std::mutex completion_mutex_;
  std::deque<std::function<void()>> completions_;
  // Whether a wake-up message has been posted and not handled yet
  bool wakeup_pending_ = false;
};

} // namespace flutter_onnxruntime

#endif // FLUTTER_ONNXRUNTIME_PLATFORM_THREAD_PUMP_H_
