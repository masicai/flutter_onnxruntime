package com.masicai.flutteronnxruntime

import io.flutter.plugin.common.MethodCall
import io.flutter.plugin.common.MethodChannel
import org.mockito.Mockito
import kotlin.test.Test
import kotlin.test.assertEquals

/*
 * This demonstrates a simple unit test of the Kotlin portion of this plugin's implementation.
 *
 * Once you have built the plugin's example app, you can run these tests from the command
 * line by running `./gradlew testDebugUnitTest` in the `example/android/` directory, or
 * you can run them directly from IDEs that support JUnit such as Android Studio.
 */

internal class FlutterOnnxruntimePluginTest {
    @Test
    fun onMethodCall_getPlatformVersion_returnsExpectedValue() {
        val plugin = FlutterOnnxruntimePlugin()

        val call = MethodCall("getPlatformVersion", null)
        val mockResult: MethodChannel.Result = Mockito.mock(MethodChannel.Result::class.java)
        plugin.onMethodCall(call, mockResult)

        Mockito.verify(mockResult).success("Android " + android.os.Build.VERSION.RELEASE)
    }

    @Test
    fun xnnpackProviderOptions_forwardsPositiveIntraOpNumThreads() {
        assertEquals(emptyMap(), FlutterOnnxruntimePlugin.xnnpackProviderOptions(null))
        assertEquals(emptyMap(), FlutterOnnxruntimePlugin.xnnpackProviderOptions(0))
        assertEquals(emptyMap(), FlutterOnnxruntimePlugin.xnnpackProviderOptions(-2))
        assertEquals(
            mapOf("intra_op_num_threads" to "4"),
            FlutterOnnxruntimePlugin.xnnpackProviderOptions(4),
        )
    }
}
