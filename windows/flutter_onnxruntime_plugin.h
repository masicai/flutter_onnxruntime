// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

#ifndef FLUTTER_PLUGIN_FLUTTER_ONNXRUNTIME_PLUGIN_H_
#define FLUTTER_PLUGIN_FLUTTER_ONNXRUNTIME_PLUGIN_H_

#include <flutter/method_channel.h>
#include <flutter/plugin_registrar_windows.h>

#include <memory>

namespace flutter_onnxruntime {

// Forward declarations
class FlutterOnnxruntimePluginImpl;
class PlatformThreadPump;

class FlutterOnnxruntimePlugin : public flutter::Plugin {
public:
  static void RegisterWithRegistrar(flutter::PluginRegistrarWindows *registrar);

  FlutterOnnxruntimePlugin();

  virtual ~FlutterOnnxruntimePlugin();

  // Disallow copy and assign.
  FlutterOnnxruntimePlugin(const FlutterOnnxruntimePlugin &) = delete;
  FlutterOnnxruntimePlugin &operator=(const FlutterOnnxruntimePlugin &) = delete;

private:
  // One of the method handlers below
  using PluginHandler =
      void (FlutterOnnxruntimePlugin::*)(const flutter::MethodCall<flutter::EncodableValue> &,
                                         std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>>);

  // Called when a method is called on this plugin's channel from Dart.
  void HandleMethodCall(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                        std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  // Run handler on the worker thread and send its reply on the platform thread, so that long ONNX Runtime calls don't
  // block the Win32 message loop
  void DispatchToWorker(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                        std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result, PluginHandler handler);

  // Session management method handlers
  void HandleCreateSession(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                           std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleGetAvailableProviders(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                                   std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleRunInference(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                          std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleCloseSession(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                          std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleGetMetadata(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                         std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleGetInputInfo(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                          std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleGetOutputInfo(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                           std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  // OrtValue method handlers
  void HandleCreateOrtValue(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                            std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleConvertOrtValue(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                             std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleGetOrtValueData(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                             std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  void HandleReleaseOrtValue(const flutter::MethodCall<flutter::EncodableValue> &method_call,
                             std::unique_ptr<flutter::MethodResult<flutter::EncodableValue>> result);

  // Private implementation
  std::unique_ptr<FlutterOnnxruntimePluginImpl> impl_;

  // Runs the method handlers off the platform thread
  std::unique_ptr<PlatformThreadPump> pump_;
};

} // namespace flutter_onnxruntime

#endif // FLUTTER_PLUGIN_FLUTTER_ONNXRUNTIME_PLUGIN_H_