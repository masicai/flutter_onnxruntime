// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include "serial_worker.h"

#include <utility>

SerialWorker::SerialWorker() {
  std::lock_guard<std::mutex> lock(mutex_);
  try {
    // The thread waits on mutex_ until running_ is set below
    thread_ = std::thread(&SerialWorker::run, this);
    running_ = true;
  } catch (...) {
    // The system can't create another thread. running_ stays false, so postTask() refuses every task.
  }
}

SerialWorker::~SerialWorker() { stop(); }

bool SerialWorker::postTask(Task task) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) {
      return false;
    }
    tasks_.push_back(std::move(task));
  }
  task_ready_.notify_one();
  return true;
}

void SerialWorker::stop() {
  std::deque<Task> cancelled;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = false;
    cancelled.swap(tasks_);
  }
  task_ready_.notify_all();
  if (thread_.joinable()) {
    thread_.join();
  }
  for (Task &task : cancelled) {
    try {
      task(true);
    } catch (...) {
      // Keep cancelling the rest
    }
  }
}

void SerialWorker::run() {
  for (;;) {
    Task task;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      task_ready_.wait(lock, [this] { return !running_ || !tasks_.empty(); });
      if (!running_) {
        // stop() took the queued tasks and cancels them once this thread has finished
        return;
      }
      task = std::move(tasks_.front());
      tasks_.pop_front();
    }
    try {
      task(false);
    } catch (...) {
      // An exception escaping the thread function would call std::terminate and close the app
    }
  }
}
