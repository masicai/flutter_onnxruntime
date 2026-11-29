// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#ifndef SERIAL_WORKER_H
#define SERIAL_WORKER_H

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>

// Runs tasks one at a time, in the order they were posted, on a single background thread.
class SerialWorker {
public:
  // Called with cancelled = false on the worker thread, or with cancelled = true on the thread that calls stop() if the
  // worker stopped before getting to it.
  using Task = std::function<void(bool cancelled)>;

  // Starts the thread. If it can't be created, postTask() refuses every task.
  SerialWorker();
  // Stops the worker, see stop()
  ~SerialWorker();

  SerialWorker(const SerialWorker &) = delete;
  SerialWorker &operator=(const SerialWorker &) = delete;

  // Queue a task. Returns false, without running or keeping it, if the thread couldn't be created or stop() was called.
  bool postTask(Task task);

  // Stop taking tasks, wait for the running one to finish, then cancel the queued ones. Must not be called from a task.
  void stop();

private:
  void run();

  std::thread thread_;
  std::mutex mutex_;
  std::condition_variable task_ready_;
  std::deque<Task> tasks_;
  // The thread was created and stop() hasn't been called
  bool running_ = false;
};

#endif // SERIAL_WORKER_H
