// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include "platform_thread_pump.h"

#include <utility>

namespace flutter_onnxruntime {

namespace {

constexpr wchar_t kPumpWindowClass[] = L"FlutterOnnxRuntimePlatformPump";
constexpr wchar_t kCompletionMessageName[] = L"FlutterOnnxRuntime.Completion";
// Only used if RegisterWindowMessageW fails. WM_APP through 0xBFFF is reserved for private messages, so it can't
// collide with the messages Windows defines or the ones RegisterWindowMessageW hands out.
constexpr UINT kFallbackCompletionMessage = WM_APP + 1;

// Get the module that contains proc, so the window class is registered against the plugin DLL rather than the app
HINSTANCE moduleHandleForProc(WNDPROC proc) {
  HMODULE module = nullptr;
  if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                         reinterpret_cast<LPCWSTR>(proc), &module)) {
    return module;
  }
  return GetModuleHandleW(nullptr);
}

} // namespace

PlatformThreadPump::PlatformThreadPump() = default;

PlatformThreadPump::~PlatformThreadPump() { stop(); }

void PlatformThreadPump::start() {
  if (window_.load() != nullptr) {
    return;
  }

  UINT message = RegisterWindowMessageW(kCompletionMessageName);
  completion_message_.store(message == 0 ? kFallbackCompletionMessage : message);

  WNDCLASSEXW window_class = {};
  window_class.cbSize = sizeof(window_class);
  window_class.lpfnWndProc = &PlatformThreadPump::windowProc;
  window_class.hInstance = moduleHandleForProc(&PlatformThreadPump::windowProc);
  window_class.lpszClassName = kPumpWindowClass;
  // A second engine in the same process finds the class already registered, which is fine
  RegisterClassExW(&window_class);

  HWND window =
      CreateWindowExW(0, kPumpWindowClass, L"", 0, 0, 0, 0, 0, HWND_MESSAGE, nullptr, window_class.hInstance, this);
  if (window == nullptr) {
    // isRunning() stays false, so the plugin runs calls inline
    return;
  }
  SetWindowLongPtrW(window, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(this));

  try {
    worker_ = std::thread(&PlatformThreadPump::runWorker, this);
  } catch (...) {
    // Same fallback as a failed window: without a worker, queued tasks would never run. This catches everything since
    // MSVC's std::thread throws std::bad_alloc as well as std::system_error.
    DestroyWindow(window);
    return;
  }
  // Published last, so isRunning() is only true once both the window and the worker exist
  window_.store(window);
}

void PlatformThreadPump::stop() {
  {
    std::lock_guard<std::mutex> lock(task_mutex_);
    if (stopping_) {
      return;
    }
    stopping_ = true;
    // Skip the queued tasks, but let the running one finish: it uses the managers, which are freed after this
    tasks_.clear();
  }
  task_ready_.notify_all();
  if (worker_.joinable()) {
    worker_.join();
  }

  HWND window = window_.exchange(nullptr);
  if (window != nullptr) {
    DestroyWindow(window);
  }
  // No message loop is left to run them
  std::lock_guard<std::mutex> lock(completion_mutex_);
  completions_.clear();
}

void PlatformThreadPump::postTask(std::function<void()> task) {
  {
    std::lock_guard<std::mutex> lock(task_mutex_);
    if (stopping_) {
      return;
    }
    tasks_.push_back(std::move(task));
  }
  task_ready_.notify_one();
}

void PlatformThreadPump::postCompletion(std::function<void()> completion) {
  HWND window = window_.load();
  UINT message = completion_message_.load();
  if (window == nullptr || message == 0) {
    return;
  }
  bool needs_wakeup = false;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completions_.push_back(std::move(completion));
    needs_wakeup = !wakeup_pending_;
    wakeup_pending_ = true;
  }
  // Wake the platform thread's message loop, which runs the queued completions in windowProc. One message drains all of
  // them, so post only when none is pending: a burst of calls then can't fill the thread's message queue, which is
  // capped at 10,000 posted messages and shared with the Flutter engine.
  if (needs_wakeup && !PostMessageW(window, message, 0, 0)) {
    // Something else filled the queue. Let the next completion post again; until then this one stays queued.
    std::lock_guard<std::mutex> lock(completion_mutex_);
    wakeup_pending_ = false;
  }
}

void PlatformThreadPump::runWorker() {
  for (;;) {
    std::function<void()> task;
    {
      std::unique_lock<std::mutex> lock(task_mutex_);
      task_ready_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
      if (tasks_.empty()) {
        // stop() clears the queue, so an empty queue here means the pump is stopping
        return;
      }
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    if (task) {
      try {
        task();
      } catch (...) {
        // An exception escaping the thread function would call std::terminate and close the app
      }
    }
  }
}

void PlatformThreadPump::drainCompletions() {
  std::deque<std::function<void()>> completions;
  {
    std::lock_guard<std::mutex> lock(completion_mutex_);
    completions.swap(completions_);
    wakeup_pending_ = false;
  }
  for (std::function<void()> &completion : completions) {
    if (!completion) {
      continue;
    }
    try {
      completion();
    } catch (...) {
      // A reply that throws must not unwind into the window procedure
    }
  }
}

// static
LRESULT CALLBACK PlatformThreadPump::windowProc(HWND window, UINT message, WPARAM wparam, LPARAM lparam) {
  auto *pump = reinterpret_cast<PlatformThreadPump *>(GetWindowLongPtrW(window, GWLP_USERDATA));
  if (pump != nullptr && message == pump->completion_message_.load()) {
    pump->drainCompletions();
    return 0;
  }
  return DefWindowProcW(window, message, wparam, lparam);
}

} // namespace flutter_onnxruntime
