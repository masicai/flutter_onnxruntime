// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#include <gtest/gtest.h>

#include <chrono>
#include <future>
#include <stdexcept>
#include <thread>
#include <vector>

#include "src/serial_worker.h"

// The tests declare the worker after the state its tasks use, so that the worker is stopped first

TEST(SerialWorker, RunsTasksInOrderOnOneBackgroundThread) {
  constexpr int kTasks = 100;
  std::vector<int> order;
  std::vector<std::thread::id> threads;
  std::promise<void> done;
  SerialWorker worker;

  for (int i = 0; i < kTasks; i++) {
    ASSERT_TRUE(worker.postTask([&, i](bool cancelled) {
      EXPECT_FALSE(cancelled);
      // Only the worker thread touches the vectors until done is set
      order.push_back(i);
      threads.push_back(std::this_thread::get_id());
      if (i == kTasks - 1) {
        done.set_value();
      }
    }));
  }
  done.get_future().wait();

  ASSERT_EQ(order.size(), static_cast<size_t>(kTasks));
  for (int i = 0; i < kTasks; i++) {
    EXPECT_EQ(order[i], i);
    EXPECT_EQ(threads[i], threads[0]);
  }
  EXPECT_NE(threads[0], std::this_thread::get_id());
}

TEST(SerialWorker, StopWaitsForTheRunningTaskAndCancelsTheQueuedOnes) {
  const std::thread::id main_thread = std::this_thread::get_id();
  std::promise<void> started;
  std::promise<void> release;
  std::future<void> released = release.get_future();
  bool running_task_finished = false;
  int queued_ran = 0;
  int queued_cancelled = 0;
  SerialWorker worker;

  ASSERT_TRUE(worker.postTask([&](bool cancelled) {
    EXPECT_FALSE(cancelled);
    started.set_value();
    released.wait();
    running_task_finished = true;
  }));
  for (int i = 0; i < 2; i++) {
    ASSERT_TRUE(worker.postTask([&](bool cancelled) {
      if (cancelled) {
        // Cancelled tasks run on the thread that stops the worker
        EXPECT_EQ(std::this_thread::get_id(), main_thread);
        queued_cancelled++;
      } else {
        queued_ran++;
      }
    }));
  }
  started.get_future().wait();

  // Release the running task only once stop() has taken the queue, which is when postTask starts refusing tasks
  std::thread releaser([&] {
    while (worker.postTask([](bool) {})) {
      std::this_thread::yield();
    }
    release.set_value();
  });
  worker.stop();
  releaser.join();

  // stop() joined the worker thread, so its writes are visible here
  EXPECT_TRUE(running_task_finished);
  EXPECT_EQ(queued_ran, 0);
  EXPECT_EQ(queued_cancelled, 2);
}

TEST(SerialWorker, RefusesTasksAfterStop) {
  bool ran = false;
  SerialWorker worker;
  worker.stop();
  EXPECT_FALSE(worker.postTask([&](bool) { ran = true; }));
  EXPECT_FALSE(ran);
}

TEST(SerialWorker, KeepsRunningAfterATaskThrows) {
  std::promise<void> done;
  SerialWorker worker;

  ASSERT_TRUE(worker.postTask([](bool) { throw std::runtime_error("task failed"); }));
  ASSERT_TRUE(worker.postTask([&](bool cancelled) {
    if (!cancelled) {
      done.set_value();
    }
  }));
  EXPECT_EQ(done.get_future().wait_for(std::chrono::seconds(10)), std::future_status::ready);
}
