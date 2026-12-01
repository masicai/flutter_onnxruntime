// Copyright (c) MASIC AI
// All rights reserved.
//
// This source code is licensed under the license found in the
// LICENSE file in the root directory of this source tree.

import 'dart:convert';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter_onnxruntime/flutter_onnxruntime.dart';

import 'flutter_onnxruntime_platform_interface.dart';

/// An implementation of [FlutterOnnxruntimePlatform] that uses method channels.
class MethodChannelFlutterOnnxruntime extends FlutterOnnxruntimePlatform {
  /// The method channel used to interact with the native platform.
  @visibleForTesting
  final methodChannel = const MethodChannel('flutter_onnxruntime');

  @override
  Future<String?> getPlatformVersion() async {
    return await methodChannel.invokeMethod<String>('getPlatformVersion');
  }

  /// Creates a new session for the given model path.
  ///
  /// [modelPath] is the path to the ONNX model file.
  /// [sessionOptions] is an optional map of session options.
  ///
  /// Returns a map of the session options.
  ///
  /// Using model path allows the native code to load the model directly,
  /// which is more memory efficient as it avoids copying the entire model
  /// through the method channel.
  @override
  Future<Map<String, dynamic>> createSession(String modelPath, {Map<String, dynamic>? sessionOptions}) async {
    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('createSession', {
      'modelPath': modelPath,
      'sessionOptions': sessionOptions ?? {},
    });
    return _convertMapToStringDynamic(result ?? {});
  }

  /// Get the available providers
  @override
  Future<List<String>> getAvailableProviders() async {
    final result = await methodChannel.invokeMethod<List<Object?>>('getAvailableProviders');
    return result?.map((item) => item.toString()).toList() ?? [];
  }

  /// Run inference on a session
  ///
  /// [sessionId] is the ID of the session to run inference on
  /// [inputs] is a map of input names to OrtValue objects
  /// [runOptions] is an optional map of run options
  @override
  Future<Map<String, dynamic>> runInference(
    String sessionId,
    Map<String, OrtValue> inputs, {
    Map<String, dynamic>? runOptions,
  }) async {
    // Convert OrtValue objects to valueId maps for platform channel
    final processedInputs = <String, dynamic>{};

    for (final entry in inputs.entries) {
      // Convert each OrtValue to its valueId for the platform channel
      processedInputs[entry.key] = {'valueId': entry.value.id};
    }

    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('runInference', {
      'sessionId': sessionId,
      'inputs': processedInputs,
      'runOptions': runOptions ?? {},
    });
    return _convertMapToStringDynamic(result ?? {});
  }

  @override
  Future<void> closeSession(String sessionId) async {
    await methodChannel.invokeMethod<void>('closeSession', {'sessionId': sessionId});
  }

  @override
  Future<Map<String, dynamic>> getMetadata(String sessionId) async {
    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('getMetadata', {'sessionId': sessionId});
    return _convertMapToStringDynamic(result ?? {});
  }

  @override
  Future<List<Map<String, dynamic>>> getInputInfo(String sessionId) async {
    final result = await methodChannel.invokeMethod<List<Object?>>('getInputInfo', {'sessionId': sessionId});
    return result?.map((item) => _convertMapToStringDynamic(item as Map<Object?, Object?>)).toList() ?? [];
  }

  @override
  Future<List<Map<String, dynamic>>> getOutputInfo(String sessionId) async {
    final result = await methodChannel.invokeMethod<List<Object?>>('getOutputInfo', {'sessionId': sessionId});
    return result?.map((item) => _convertMapToStringDynamic(item as Map<Object?, Object?>)).toList() ?? [];
  }

  // OrtValue operations

  static const _createFloat32BinaryChannel = 'flutter_onnxruntime/create_float32';
  static const _createFloat32BinaryThreshold = 4096;

  @override
  Future<Map<String, dynamic>> createOrtValue(String sourceType, dynamic data, List<int> shape) async {
    if (!kIsWeb &&
        defaultTargetPlatform == TargetPlatform.android &&
        sourceType == 'float32' &&
        data is Float32List &&
        data.length > _createFloat32BinaryThreshold) {
      final binaryResult = await _tryCreateFloat32Binary(data, shape);
      if (binaryResult != null) return binaryResult;
    }
    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('createOrtValue', {
      'sourceType': sourceType,
      'data': data,
      'shape': shape,
    });
    return _convertMapToStringDynamic(result ?? {});
  }

  Future<Map<String, dynamic>?> _tryCreateFloat32Binary(Float32List data, List<int> shape) async {
    final headerBytes = 4 + shape.length * 8;
    final request = Uint8List(headerBytes + data.lengthInBytes);
    final header = ByteData.sublistView(request, 0, headerBytes);
    header.setInt32(0, shape.length, Endian.little);
    for (var i = 0; i < shape.length; i++) {
      header.setInt64(4 + i * 8, shape[i], Endian.little);
    }
    if (Endian.host == Endian.little) {
      request.setRange(
        headerBytes,
        request.length,
        data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes),
      );
    } else {
      final payload = ByteData.sublistView(request, headerBytes);
      for (var i = 0; i < data.length; i++) {
        payload.setFloat32(i * 4, data[i], Endian.little);
      }
    }
    final raw = await methodChannel.binaryMessenger.send(
      _createFloat32BinaryChannel,
      ByteData.sublistView(request),
    );
    if (raw == null || raw.lengthInBytes == 0) return null;
    final valueId = utf8.decode(raw.buffer.asUint8List(raw.offsetInBytes, raw.lengthInBytes));
    return <String, dynamic>{'valueId': valueId, 'dataType': 'float32', 'shape': shape};
  }

  @override
  Future<Map<String, dynamic>> convertOrtValue(String valueId, String targetType) async {
    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('convertOrtValue', {
      'valueId': valueId,
      'targetType': targetType,
    });
    return _convertMapToStringDynamic(result ?? {});
  }

  static const _float32ChunkBinaryChannel = 'flutter_onnxruntime/float32_chunk';

  @override
  Future<Map<String, dynamic>> getOrtValueData(String valueId) async {
    final result = await methodChannel.invokeMethod<Map<Object?, Object?>>('getOrtValueData', {
      'valueId': valueId,
      if (!kIsWeb && defaultTargetPlatform == TargetPlatform.android) 'chunkedFloat32': true,
    });
    final data = _convertMapToStringDynamic(result ?? {});
    if (data.remove('float32Length') case final int length) {
      data['data'] = await _readFloat32Chunks(valueId, length);
    }
    return data;
  }

  Future<Float32List> _readFloat32Chunks(String valueId, int length) async {
    final values = Float32List(length);
    final idBytes = utf8.encode(valueId);
    final request = Uint8List(4 + idBytes.length)..setRange(4, 4 + idBytes.length, idBytes);
    final requestData = ByteData.sublistView(request);
    var useBinary = true;
    try {
      var offset = 0;
      while (offset < length) {
        Float32List? chunk;
        if (useBinary) {
          requestData.setInt32(0, offset, Endian.little);
          final raw = await methodChannel.binaryMessenger.send(_float32ChunkBinaryChannel, requestData);
          if (raw != null && raw.lengthInBytes > 0 && raw.lengthInBytes % 4 == 0) {
            chunk = _decodeFloat32Chunk(raw);
          } else {
            useBinary = false;
          }
        }
        chunk ??= await methodChannel.invokeMethod<Float32List>('readFloat32Chunk', {
          'valueId': valueId,
          'offset': offset,
        });
        if (chunk == null || chunk.isEmpty || chunk.length > length - offset) {
          throw StateError('Invalid ONNX float32 chunk at element $offset');
        }
        values.setRange(offset, offset + chunk.length, chunk);
        offset += chunk.length;
      }
      return values;
    } catch (_) {
      try {
        await methodChannel.invokeMethod<void>('discardFloat32Read', {'valueId': valueId});
      } catch (_) {
        // Keep the original read failure if the native channel is gone.
      }
      rethrow;
    }
  }

  static Float32List _decodeFloat32Chunk(ByteData raw) {
    final count = raw.lengthInBytes ~/ 4;
    if (Endian.host == Endian.little && raw.offsetInBytes % 4 == 0) {
      return Float32List.view(raw.buffer, raw.offsetInBytes, count);
    }
    final copy = Float32List(count);
    for (var i = 0; i < count; i++) {
      copy[i] = raw.getFloat32(i * 4, Endian.little);
    }
    return copy;
  }

  @override
  Future<void> releaseOrtValue(String valueId) async {
    await methodChannel.invokeMethod<void>('releaseOrtValue', {'valueId': valueId});
  }

  Map<String, dynamic> _convertMapToStringDynamic(Map<Object?, Object?> map) {
    return map.map((key, value) => MapEntry(key.toString(), value));
  }
}
